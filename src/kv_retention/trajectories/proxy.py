"""A recording proxy between an unmodified agent and a vLLM server.

    kv-retention proxy --model gpt-oss-20b --benchmark browsecomp --tasks queries.tsv --out DIR

The agent uses http://localhost:8100/v1 as its model server. Every model call is stored,
including those that fail and those whose output the agent discards.
"""

import argparse
import csv
import hashlib
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from kv_retention.benchmarks import benchmarks
from kv_retention.models import NEUTRAL_SAMPLING, ConfigError, Model, find_config
from kv_retention.trajectories import responses
from kv_retention.trajectories.partition import (
    PartitionError,
    count_message_turns,
    count_turns,
    harness_messages,
    partition,
)
from kv_retention.trajectories.recording import Recording, write_recording
from kv_retention.trajectories.store import ModelCall, call_indices, save_call

log = logging.getLogger(__name__)

SAMPLING_SETTINGS = (*NEUTRAL_SAMPLING, "max_tokens", "max_completion_tokens", "seed", "stop")

# The gpt-oss agent of BrowseComp-Plus repeats a request without limit while the output is
# reasoning only, which never ends once the context is full. After this many identical
# requests in a row the proxy refuses, and the agent counts that towards its step limit.
MAX_IDENTICAL_REQUESTS = 20


class RequestError(Exception):
    """An error that is passed on to the agent."""

    def __init__(self, status: int, message: str) -> None:
        """Create the error.

        Args:
            status: The HTTP status that the agent gets.
            message: What went wrong.
        """
        super().__init__(message)
        self.status = status


def load_tasks(path: Path) -> dict[str, str]:
    """Read the texts of the tasks.

    Args:
        path: The queries.tsv of BrowseComp-Plus, or JSON lines with the fields `id` and `text`.

    Returns:
        The texts by id.
    """
    with path.open(newline="", encoding="utf-8") as stream:
        if path.suffix == ".tsv":
            return {row[0].strip(): row[1].strip() for row in csv.reader(stream, delimiter="\t")}
        rows = [json.loads(line) for line in stream if line.strip()]
    return {str(row["id"]): row["text"].strip() for row in rows}


def _content_text(content) -> str:
    """Read the text of a message.

    Args:
        content: The `content` of the message: a text, a list of parts, or None.

    Returns:
        The text.
    """
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content)
    return content or ""


class Recorder:
    """Sends chat requests to the server and stores every call with its trajectory.

    Agents do not say which task a request belongs to. It is the task whose text occurs in
    the first user message.
    """

    def __init__(self, model: Model, server: str, out: Path, tasks: dict[str, str]) -> None:
        """Create a recorder.

        Args:
            model: The settings of the model.
            server: The address of vLLM, with /v1.
            out: Directory of the trajectories.
            tasks: The texts of the tasks by id.
        """
        self.model, self.server, self.out, self.tasks = model, server.rstrip("/"), out, tasks
        self._lock = threading.Lock()
        self._task_ids: dict[str, str] = {}
        self._next_index: dict[str, int] = {}
        self._last_messages: dict[str, list] = {}
        self._repeats: dict[str, int] = defaultdict(int)

    def chat(self, request: dict) -> dict:
        """Answer a chat request.

        The settings the server would fill in are made explicit, so that the stored request
        holds the sampling settings that were used.

        Args:
            request: The request of the agent.

        Returns:
            The response of the server, without the token ids.

        Raises:
            RequestError: If the server fails, or if the request cannot be recorded.
        """
        request = {k: v for k, v in request.items() if v is not None}
        if request.get("n", 1) != 1:
            raise RequestError(400, "the recorder supports n=1 only")
        request.pop("stream", None)
        request.pop("stream_options", None)
        request = self.model.default_sampling | request | {"return_token_ids": True}

        task_id, index = self._register(request["messages"])
        call = ModelCall(
            index=index,
            started=time.time(),
            ended=0.0,
            request=request,
            response={},
            sampling={k: request[k] for k in SAMPLING_SETTINGS if k in request},
        )
        try:
            response = self._send(request)
            call.ended = time.time()
            self._add_tokens(call, response)
            call.response = response
            log.info(
                "%s call %d: %.1f s, %d tokens in, %d out",
                *(task_id, index, call.ended - call.started),
                *(len(call.prompt_ids), len(call.output_ids)),
            )
            return response
        except RequestError as error:
            call.ended = call.ended or time.time()
            call.error = str(error)
            raise
        finally:
            if call.error:
                log.warning("%s call %d: %s", task_id, index, call.error)
            save_call(self.out / task_id, call)

    def _register(self, messages: list[dict]) -> tuple[str, int]:
        """Find the task of a request, and take the next index for the call.

        Args:
            messages: The messages of the request.

        Returns:
            The id of the task, and the index of the call.

        Raises:
            RequestError: If the same request was repeated too many times.
        """
        first = next((_content_text(m["content"]) for m in messages if m["role"] == "user"), "")
        with self._lock:
            if first not in self._task_ids:
                self._task_ids[first] = self._identify(first)
            task_id = self._task_ids[first]
            same = self._last_messages.get(task_id) == messages
            self._repeats[task_id] = self._repeats[task_id] + 1 if same else 0
            self._last_messages[task_id] = messages
            if self._repeats[task_id] >= MAX_IDENTICAL_REQUESTS:
                raise RequestError(400, "the same request was repeated too many times")
            if task_id not in self._next_index:
                existing = call_indices(self.out / task_id)
                self._next_index[task_id] = existing[-1] + 1 if existing else 0
            index = self._next_index[task_id]
            self._next_index[task_id] += 1
        return task_id, index

    def _identify(self, first_message: str) -> str:
        """Find the task whose text occurs in a message.

        Args:
            first_message: The first user message.

        Returns:
            The id as the name of a directory, and the longest text wins. Without a match it is a
            name that begins with `unmatched-`.
        """
        matches = [task_id for task_id, text in self.tasks.items() if text in first_message]
        if matches:
            return re.sub(r"[^\w.-]", "_", max(matches, key=lambda t: len(self.tasks[t])))
        return "unmatched-" + hashlib.sha256(first_message.encode()).hexdigest()[:12]

    def _send(self, request: dict) -> dict:
        """Send a chat request to the model server.

        Args:
            request: The body of the request.

        Returns:
            The response.

        Raises:
            RequestError: If the server cannot be reached or reports an error.
        """
        http_request = urllib.request.Request(
            f"{self.server}/chat/completions",
            data=json.dumps(request).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(http_request) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            raise RequestError(error.code, error.read().decode(errors="replace")) from error
        except (OSError, ValueError) as error:
            raise RequestError(502, f"the model server failed: {error}") from error

    def _add_tokens(self, call: ModelCall, response: dict) -> None:
        """Move the token ids from the response to the call, and partition the prompt.

        A prompt that cannot be partitioned is no error for the agent. The reason is stored in the
        call.

        Args:
            call: The call, which is changed.
            response: The response of the server, which loses its token ids.

        Raises:
            RequestError: If the server returned no token ids.
        """
        prompt_ids = response.pop("prompt_token_ids", None)
        output_ids = response["choices"][0].pop("token_ids", None)
        if not prompt_ids or output_ids is None:
            raise RequestError(502, "the server returned no token ids, use a newer vLLM")
        call.prompt_ids = np.array(prompt_ids, dtype=np.int32)
        call.output_ids = np.array(output_ids, dtype=np.int32)
        try:
            source, turn = partition(call.prompt_ids, self.model.chat_format)
            expected = count_message_turns(
                call.request["messages"], self.model.chat_format.empty_messages
            )
            if count_turns(turn) != expected:
                raise PartitionError(
                    f"{count_turns(turn)} turns in the token ids, {expected} in the messages"
                )
            call.source, call.turn = source, turn
            call.harness = harness_messages(call.prompt_ids, source, self.model.chat_format)
        except PartitionError as error:
            # The token ids are kept, so the partition can be repeated later.
            call.error = f"partition: {error}"


def _as_stream(response: dict) -> bytes:
    """Write a whole response as one server-sent chunk.

    Args:
        response: The response.

    Returns:
        The body of a streamed response.
    """
    choice = response["choices"][0]
    delta = {k: v for k, v in choice["message"].items() if v is not None}
    if delta.get("reasoning"):
        delta.setdefault("reasoning_content", delta["reasoning"])
    if delta.get("tool_calls"):
        delta["tool_calls"] = [{"index": i, **c} for i, c in enumerate(delta["tool_calls"])]
    chunk = {k: response.get(k) for k in ("id", "created", "model", "usage")} | {
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": choice.get("finish_reason")}],
    }
    return f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()


def make_server(recorder: Recorder, port: int, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    """Create the HTTP server that the agents connect to.

    Args:
        recorder: Answers and stores the requests.
        port: The port, or 0 for one that is free.
        host: The address to listen on.

    Returns:
        The server, which does not run yet.
    """

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            """Pass the list of models on, which agents ask for first."""
            if self.path != "/v1/models":
                return self._reply_error(404, f"unknown path: {self.path}")
            try:
                with urllib.request.urlopen(f"{recorder.server}/models") as response:
                    self._reply(200, response.read())
            except OSError as error:
                self._reply_error(502, f"the model server failed: {error}")

        def do_POST(self) -> None:
            """Answer a chat request or a Responses request. Errors go to the agent."""
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                request = json.loads(body)
                if self.path == "/v1/chat/completions":
                    response = recorder.chat(request)
                    if request.get("stream"):
                        return self._reply(200, _as_stream(response), "text/event-stream")
                elif self.path == "/v1/responses":
                    if request.get("stream"):
                        raise RequestError(400, "streamed Responses requests are not supported")
                    chat = recorder.chat(responses.to_chat_request(request))
                    response = responses.from_chat_response(chat, request)
                else:
                    raise RequestError(404, f"unknown path: {self.path}")
                self._reply(200, json.dumps(response).encode())
            except RequestError as error:
                self._reply_error(error.status, str(error))
            except (KeyError, TypeError, ValueError) as error:
                log.exception("invalid request")
                self._reply_error(400, f"invalid request: {error!r}")

        def _reply_error(self, status: int, message: str) -> None:
            """Send an error in the form of the OpenAI API.

            Args:
                status: The HTTP status.
                message: What went wrong.
            """
            error = {"message": message, "type": "recorder_error", "code": status}
            self._reply(status, json.dumps({"error": error}).encode())

        def _reply(self, status: int, body: bytes, kind: str = "application/json") -> None:
            """Send a response.

            Args:
                status: The HTTP status.
                body: The content.
                kind: Its content type.
            """
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            """Log a request at the level of debugging, and not to the terminal.

            Args:
                format: The message with placeholders.
                *args: The values of the placeholders.
            """
            log.debug(format, *args)

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 128

    return Server((host, port), Handler)


def main(arguments: list[str] | None = None) -> None:
    """Record until the process is stopped.

    Args:
        arguments: The options. Those of the process if None.
    """
    parser = argparse.ArgumentParser(
        prog="kv-retention proxy", description="Record the model calls of an agent."
    )
    parser.add_argument("--model", required=True, help="a name in configs/models, or a .yaml file")
    parser.add_argument("--benchmark", required=True, choices=benchmarks())
    parser.add_argument("--tasks", required=True, type=Path, help=".tsv or .jsonl")
    parser.add_argument("--out", required=True, type=Path, help="directory of the trajectories")
    parser.add_argument("--server", default="http://localhost:8000/v1", help="vLLM server")
    parser.add_argument("--port", type=int, default=8100)
    args = parser.parse_args(arguments)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    try:
        model = find_config(args.model)
    except ConfigError as error:
        parser.error(str(error))
    recording = Recording(args.benchmark, model.label, model.name, model.format)
    settings = model.settings()
    write_recording(args.out, recording)
    recorder = Recorder(settings, args.server, args.out, load_tasks(args.tasks))
    log.info("recording to %s, agents connect to http://localhost:%d/v1", args.out, args.port)
    make_server(recorder, args.port).serve_forever()
