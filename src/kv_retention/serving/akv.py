"""Conditions as requests to AKV, the serving system of Cache Engineering.

The server computes what AKV computes, see `patch_sglang` in serve.py. Its /generate endpoint
takes the token ids of a prompt together with a context program, which says when tokens are
dropped from the KV cache. The program is compiled by the code of AKV. The prompt is therefore
exactly the recorded one, and no chat template is rendered again.
"""

import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from functools import cache

import numpy as np

from kv_retention import paths
from kv_retention.cache.conditions import Condition
from kv_retention.models import NEUTRAL_SAMPLING

SOURCE = paths.THIRD_PARTY / "AKV" / "akv" / "system"
NEVER = 2**31 - 1


def visible_until(condition: Condition, newest: np.ndarray) -> np.ndarray:
    """Compute when every token is dropped.

    A token of the history that the step cannot see is dropped right before the newest tool
    response. A token that the retained history did not attend to either is dropped as soon
    as its message is processed, so that no visible token ever attends to it.

    Args:
        condition: The condition, with the original positions.
        newest: The mask of the newest tool response.

    Returns:
        For every token, the index of the first token that cannot attend to it any more, or
        `NEVER`.

    Raises:
        ValueError: If the condition has other positions.
    """
    if condition.positions is not None:
        raise ValueError(f"{condition.name}: other positions need a prompt of their own")
    size = len(condition.visible)
    until = np.full(size, NEVER, dtype=np.int64)
    if condition.dropped_at is not None:
        dropped = condition.dropped_at < size
        until[dropped] = condition.dropped_at[dropped]
    hidden = ~condition.visible & (until == NEVER)
    until[hidden & condition.computed_with] = np.flatnonzero(newest)[0]
    never_seen = hidden & ~condition.computed_with
    edges = np.flatnonzero(np.diff(np.concatenate([[0], never_seen.astype(np.int8), [0]])))
    for start, end in edges.reshape(-1, 2):
        until[start:end] = end
    return until


def drop_events(until: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Write the times from `visible_until` as events.

    Args:
        until: The index at which every token is dropped.

    Returns:
        The index before which each event happens, the offsets into the ranges of each event, and
        the ranges of tokens as start and end.
    """
    edges = np.flatnonzero(np.diff(until)) + 1
    starts = np.concatenate([[0], edges])
    ends = np.concatenate([edges, [len(until)]])
    dropped = until[starts] != NEVER
    starts, ends, times = starts[dropped], ends[dropped], until[starts][dropped]
    order = np.argsort(times, kind="stable")
    events, counts = np.unique(times, return_counts=True)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    return events, offsets, np.stack([starts[order], ends[order]], axis=1).reshape(-1)


@cache
def _planner():
    """Load the compiler of AKV, from the installed package or from the submodule.

    Returns:
        The modules `ir` and `planner` of AKV.

    Raises:
        ImportError: If AKV is not there.
    """
    try:
        from sglang.srt.context_system import ir, planner
    except ImportError:
        if not SOURCE.is_dir():
            raise ImportError("run git submodule update --init third_party/AKV") from None
        sys.path.append(str(SOURCE))
        from sglang.srt.context_system import ir, planner
    ir.prewarm_context_layout()
    return ir, planner


def compile_program(prompt_ids: np.ndarray, until: np.ndarray):
    """Compile AKV's program for a prompt whose tokens are dropped at the given indices.

    Args:
        prompt_ids: The token ids of the prompt.
        until: The index at which every token is dropped, see `visible_until`.

    Returns:
        The `ContextProgram` of AKV.
    """
    import torch

    ir, planner = _planner()

    def tensor(values) -> torch.Tensor:
        """Convert whole numbers to the type that AKV expects.

        Args:
            values: The numbers.

        Returns:
            A tensor of 32-bit integers.
        """
        # As a list: a tensor made from an empty array has stride 0, which AKV rejects.
        return torch.tensor(np.asarray(values).tolist(), dtype=torch.int32)

    no_reposition = tensor([])
    layout = ir.compile_context_layout(
        tensor(prompt_ids), *map(tensor, drop_events(until)), no_reposition, no_reposition
    )
    return planner.ContextProgram(layout, tensor(until))


def make_request(prompt_ids: np.ndarray, newest: np.ndarray, condition: Condition) -> dict:
    """Write the prompt of a condition as a request.

    Every condition goes through a context program, including Full, whose program is empty, so
    that all use the same code of the server. The identity check is the ordinary request without
    a program.

    Args:
        prompt_ids: The recorded token ids.
        newest: The mask of the newest tool response.
        condition: The condition.

    Returns:
        The body of the request, without the sampling settings.

    Raises:
        ValueError: If AKV cannot compute the condition.
    """
    if condition.rerun:
        if not condition.visible.all():
            raise ValueError("only Full can be repeated as an ordinary request")
        return {"input_ids": prompt_ids.tolist()}
    if condition.positions is not None:
        # The text without the other tokens, as after a harness has removed them. The
        # positions have to be those that this shorter prompt gets.
        kept = condition.visible
        contiguous = np.array_equal(condition.positions[kept], np.arange(kept.sum()))
        if not contiguous or (condition.computed_with & ~kept).any():
            raise ValueError(f"{condition.name}: not a prompt without some of its tokens")
        return {"input_ids": prompt_ids[kept].tolist()}
    program = compile_program(prompt_ids, visible_until(condition, newest))
    return {"input_ids": prompt_ids.tolist(), "context_program": program.to_json_wire()}


def sampling_params(sampling: dict, stop_ids: tuple[int, ...], max_tokens: int, n: int) -> dict:
    """Write the recorded settings under the names of SGLang.

    Args:
        sampling: The recorded settings.
        stop_ids: The tokens that end an output.
        max_tokens: The limit of one output.
        n: The number of independent outputs.

    Returns:
        The `sampling_params` of a request.

    Raises:
        ValueError: If a setting cannot be measured in AKV.
    """
    sampling = NEUTRAL_SAMPLING | sampling
    if sampling["repetition_penalty"] != 1:
        # It can depend on the prompt. If it counted dropped tokens, it would pass information
        # about them around the cache.
        raise ValueError("a repetition penalty cannot be measured in AKV")
    if sampling.get("stop"):
        raise ValueError("stop strings are not supported")
    same = ("temperature", "top_p", "min_p", "frequency_penalty", "presence_penalty")
    return {name: sampling[name] for name in same} | {
        "top_k": sampling["top_k"] if sampling["top_k"] > 0 else -1,
        "max_new_tokens": max_tokens,
        "stop_token_ids": list(stop_ids),
        "skip_special_tokens": False,
        "no_stop_trim": True,
        "n": n,
    }


class ServerError(RuntimeError):
    """The server failed, or its answer cannot be used."""

    pass


@dataclass
class Output:
    """One generated output."""

    ids: list[int]
    finished: bool  # it ended by itself and not at the token limit
    # Of every token, with the temperature and before top_k, top_p and min_p
    logprobs: list[float]


@dataclass(frozen=True)
class Timing:
    """How long the server took until the first token of a request."""

    seconds: float
    prompt_tokens: int
    cached_tokens: int  # tokens of the prompt that the server did not have to process


class Akv:
    """A client for a running server (kv-retention serve akv)."""

    def __init__(self, url: str = "http://localhost:30000", timeout: float = 6 * 3600) -> None:
        """Create a client. Nothing is sent yet.

        Args:
            url: The address of the server.
            timeout: Seconds that one request may take. A request with outputs at the limit
                takes hours on a busy server. A server that hangs stops itself much earlier.
        """
        self.url, self.timeout = url.rstrip("/"), timeout

    def model(self) -> str:
        """Return the name of the model that the server runs.

        Returns:
            The name on Hugging Face, or the directory it was loaded from.
        """
        return self._call("/model_info")["model_path"]

    def generate(self, request: dict, params: dict) -> list[Output]:
        """Draw `n` independent outputs.

        Args:
            request: The prompt from `make_request`.
            params: The settings from `sampling_params`, which hold `n`.

        Returns:
            The outputs.

        Raises:
            ServerError: If the server fails, or if its answer is not complete.
        """
        body = request | {"sampling_params": params, "return_logprob": True}
        answers = self._call("/generate", body)
        answers = answers if isinstance(answers, list) else [answers]
        if len(answers) != params["n"]:
            raise ServerError(f"{len(answers)} outputs instead of {params['n']}")
        return [self._output(answer, params["stop_token_ids"]) for answer in answers]

    def first_token(self, request: dict, params: dict) -> Timing:
        """Time a request that generates one token, which is the time to its first token.

        Args:
            request: The prompt from `make_request`.
            params: The settings from `sampling_params`. One output of one token is drawn.

        Returns:
            The seconds as this client saw them, and the tokens that the server counted.

        Raises:
            ServerError: If the server fails.
        """
        body = request | {"sampling_params": params | {"max_new_tokens": 1, "n": 1}}
        started = time.perf_counter()
        answer = self._call("/generate", body)
        seconds = time.perf_counter() - started
        meta = (answer[0] if isinstance(answer, list) else answer)["meta_info"]
        return Timing(seconds, int(meta["prompt_tokens"]), int(meta["cached_tokens"]))

    def flush(self, patience: float = 60) -> None:
        """Empty the cache of the server, so that the next request finds nothing.

        Args:
            patience: Seconds that the server may wait until no request runs.

        Raises:
            ServerError: If the server refuses, which it does while a request runs.
        """
        self._send(f"/flush_cache?timeout={patience:g}", b"")

    @staticmethod
    def _output(answer: dict, stop_ids: list[int]) -> Output:
        """Read one output from an answer.

        Args:
            answer: The answer of the server for one output.
            stop_ids: The tokens that end an output.

        Returns:
            The output, always with the token that ended it.

        Raises:
            ServerError: If the server gave up, or if the log probabilities do not fit.
        """
        reason = answer["meta_info"]["finish_reason"]
        if reason["type"] not in ("stop", "length"):
            raise ServerError(f"the server gave up: {reason}")
        ids = list(answer["output_ids"])
        # Each entry has the log probability, the token and its text.
        entries = answer["meta_info"].get("output_token_logprobs")
        if entries is None or [entry[1] for entry in entries[: len(ids)]] != ids:
            raise ServerError("the log probabilities do not belong to the output")
        logprobs = [float(entry[0]) for entry in entries]
        if reason["type"] == "stop" and (not ids or ids[-1] not in stop_ids):
            ids.append(int(reason["matched"]))  # versions that cut it off
        logprobs = [*logprobs, float("nan")][: len(ids)]
        return Output(ids, reason["type"] == "stop", logprobs)

    def _call(self, path: str, body: dict | None = None) -> dict:
        """Send a request to the server, and read its answer as JSON.

        Args:
            path: The path of the request.
            body: The content to send as JSON. A GET request is sent if None.

        Returns:
            The answer.

        Raises:
            ServerError: If the server cannot be reached, reports an error or answers no JSON.
        """
        answer = self._send(path, None if body is None else json.dumps(body).encode())
        try:
            return json.loads(answer)
        except ValueError as error:
            raise ServerError(f"the server failed: {error}") from error

    def _send(self, path: str, data: bytes | None) -> bytes:
        """Send a request to the server.

        Args:
            path: The path of the request.
            data: The content. A GET request is sent if None.

        Returns:
            The answer as it came.

        Raises:
            ServerError: If the server cannot be reached or reports an error.
        """
        headers = {"Content-Type": "application/json"}
        request = urllib.request.Request(self.url + path, data=data, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            message = error.read().decode(errors="replace")
            raise ServerError(f"HTTP {error.code}: {message}") from error
        except OSError as error:
            raise ServerError(f"the server failed: {error}") from error
