"""Recorded trajectories on disk. Reading them needs numpy only.

A trajectory is a directory with two files per model call and the task outcome:

    0000.npz       prompt_ids, output_ids, source, turn, harness
    0000.json.gz   request, response, sampling settings, timestamps, errors
    outcome.json   written by kv_retention.trajectories.outcomes
"""

import gzip
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from kv_retention.trajectories.partition import count_turns


def _empty() -> np.ndarray:
    """Create the default of the arrays with whole numbers.

    Returns:
        An array without entries.
    """
    return np.empty(0, dtype=np.int32)


@dataclass
class ModelCall:
    """One model call, with the token ids as the server saw them.

    `source`, `turn` and `harness` are empty if the partition failed, and all arrays are empty if
    the call itself failed. `error` holds the reason in both cases.
    """

    index: int
    started: float  # seconds since the epoch, as `ended`
    ended: float
    request: dict
    response: dict
    sampling: dict
    prompt_ids: np.ndarray = field(default_factory=_empty)
    output_ids: np.ndarray = field(default_factory=_empty)
    source: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.uint8))
    turn: np.ndarray = field(default_factory=_empty)
    harness: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=bool))
    error: str | None = None


ARRAYS = ("prompt_ids", "output_ids", "source", "turn", "harness")
FIELDS = ("index", "started", "ended", "request", "response", "sampling", "error")


def _write(path: Path, write) -> None:
    """Write a file under a temporary name first, so that it is never half written.

    Args:
        path: The file to write.
        write: Writes the content to the binary stream it is given.
    """
    # Processes that share a directory must not share the temporary file.
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as stream:
        write(stream)
    os.replace(temporary, path)


def write_json(path: Path, value) -> None:
    """Write a JSON file, which is never seen half written.

    Args:
        path: The file to write.
        value: Its content.
    """
    _write(path, lambda stream: stream.write(json.dumps(value, indent=2).encode()))


def save_outputs(step: Path, outputs: dict[str, list]) -> dict[str, str]:
    """Store all outputs of a measured step next to its JSON file.

    These are the token ids, `ids`, and their log probabilities, `logprobs`, of every draw of every
    condition. Conditions that share their outputs are stored once.

    Args:
        step: The JSON file of the step.
        outputs: The outputs of every condition.

    Returns:
        The name under which the outputs of each condition are stored.
    """
    names: dict[int, str] = {}
    stored = {condition: names.setdefault(id(x), condition) for condition, x in outputs.items()}
    arrays = {}
    for name in names.values():
        drawn = outputs[name]
        arrays[name] = np.array([i for x in drawn for i in x.ids], dtype=np.int32)
        arrays[f"{name}/logprobs"] = np.array([p for x in drawn for p in x.logprobs], np.float16)
        arrays[f"{name}/lengths"] = np.array([len(x.ids) for x in drawn], dtype=np.int32)
    _write(step.with_suffix(".npz"), lambda stream: np.savez_compressed(stream, **arrays))
    return stored


def load_outputs(step: Path, logprobs: bool = False) -> dict[str, list[np.ndarray]]:
    """Read every output of a measured step.

    Args:
        step: The JSON file of the step.
        logprobs: Whether to return the log probabilities instead of the token ids.

    Returns:
        One array per draw, for every condition.
    """
    kind = "/logprobs" if logprobs else ""
    stored = json.loads(step.read_text())["outputs"]
    with np.load(step.with_suffix(".npz")) as arrays:
        return {
            condition: np.split(arrays[name + kind], np.cumsum(arrays[f"{name}/lengths"])[:-1])
            for condition, name in stored.items()
        }


def start_results(out: Path, config: dict) -> None:
    """Create a directory of results, or continue one.

    Results of different settings or versions are not mixed in one directory.

    Args:
        out: The directory.
        config: The settings and versions, which are stored in config.json.

    Raises:
        ValueError: If the directory has results with other settings.
    """
    out.mkdir(parents=True, exist_ok=True)
    path = out / "config.json"
    if not path.exists():
        write_json(path, config)
    stored = json.loads(path.read_text())
    different = sorted(k for k in stored | config if stored.get(k) != config.get(k))
    if different:
        raise ValueError(f"{out} has results with other settings: {', '.join(different)}")


def save_call(directory: Path, call: ModelCall) -> None:
    """Store a model call.

    Args:
        directory: Directory of the trajectory.
        call: The call.
    """
    directory.mkdir(parents=True, exist_ok=True)
    arrays = {name: getattr(call, name) for name in ARRAYS}
    _write(directory / f"{call.index:04d}.npz", lambda s: np.savez_compressed(s, **arrays))
    # Written last: a call exists once its JSON file does.
    text = json.dumps({name: getattr(call, name) for name in FIELDS}, ensure_ascii=False)
    _write(directory / f"{call.index:04d}.json.gz", lambda s: s.write(gzip.compress(text.encode())))


def load_call(directory: Path, index: int) -> ModelCall:
    """Read a model call.

    Args:
        directory: Directory of the trajectory.
        index: The index of the call.

    Returns:
        The call.
    """
    fields = json.loads(gzip.decompress((directory / f"{index:04d}.json.gz").read_bytes()))
    with np.load(directory / f"{index:04d}.npz") as arrays:
        return ModelCall(**fields, **{name: arrays[name] for name in ARRAYS})


def call_indices(directory: Path) -> list[int]:
    """List the model calls of a trajectory.

    Args:
        directory: Directory of the trajectory, which does not have to exist.

    Returns:
        The indices of the calls, sorted.
    """
    return sorted(int(path.name.split(".")[0]) for path in directory.glob("[0-9]*.json.gz"))


@dataclass
class Trajectory:
    """All recorded model calls of one task, with its outcome."""

    task_id: str
    calls: list[ModelCall]
    outcome: dict | None = None

    @property
    def steps(self) -> list[ModelCall]:
        """The calls that make up the trajectory, one per turn.

        Harnesses discard some outputs and ask again: the context of the next call then
        has no more turns than that of the discarded one. Going back from the last call,
        a step is a call whose context has fewer turns than every later step.

        Returns:
            The steps in the order of the trajectory.
        """
        steps: list[ModelCall] = []
        for call in reversed(self.calls):
            if len(call.source) == 0:
                continue
            if not steps or count_turns(call.turn) < count_turns(steps[-1].turn):
                steps.append(call)
        return steps[::-1]


def load_trajectory(directory: Path | str) -> Trajectory:
    """Read a trajectory.

    Args:
        directory: Directory of the trajectory, named after the task.

    Returns:
        The trajectory. Its outcome is None if the task was not evaluated.
    """
    directory = Path(directory)
    outcome = directory / "outcome.json"
    return Trajectory(
        task_id=directory.name,
        calls=[load_call(directory, index) for index in call_indices(directory)],
        outcome=json.loads(outcome.read_text()) if outcome.exists() else None,
    )


def trajectory_directories(run: Path | str) -> list[Path]:
    """List the trajectories of a run.

    Args:
        run: Directory of the trajectories.

    Returns:
        The directories that have at least one model call, sorted.
    """
    return sorted(path for path in Path(run).iterdir() if path.is_dir() and call_indices(path))
