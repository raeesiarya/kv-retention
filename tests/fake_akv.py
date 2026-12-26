"""A stand-in for AKV, which itself needs CUDA, and a small recorded run to measure with it."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from kv_retention.models import Model
from kv_retention.serving import akv
from kv_retention.serving.akv import Akv
from kv_retention.trajectories.store import ModelCall, save_call
from tests.context import VOCABULARY, N, O, P, S
from tests.formats import QWEN_FORMAT

SETTINGS = Model(QWEN_FORMAT, stop_ids=(0, 1))


def needs_akv():
    """Skip the test, or the whole file, if the compiler of AKV is not there."""
    pytest.importorskip("torch")
    pytest.importorskip("tvm_ffi")
    if not akv.SOURCE.is_dir():
        pytest.skip("needs the submodule third_party/AKV", allow_module_level=True)


class Tokenizer:
    """Decodes tokens without the files of a model."""

    def decode(self, ids):
        """Write one word per token.

        Args:
            ids: The token ids.

        Returns:
            The words.
        """
        return " ".join(f"w{i}" for i in ids)


def record(run):
    """Store two trajectories with three steps, from random tokens.

    Args:
        run: Directory of the trajectories.

    Returns:
        The same directory.
    """
    random = np.random.default_rng(1)
    for task in ("a", "b"):
        source = np.full(5, P)
        for index in range(3):
            prompt = np.concatenate([source, np.full(4, N)]).astype(np.uint8)
            size = len(prompt)
            arrays = {"prompt_ids": random.integers(0, VOCABULARY, size).astype(np.int32)}
            arrays |= {"source": prompt, "harness": np.zeros(size, dtype=bool)}
            arrays["turn"] = np.where(prompt == P, -1, index - 1).astype(np.int32)
            arrays["output_ids"] = np.array([5, 0], dtype=np.int32)
            sampling = {"temperature": 1.0, "top_k": 20, "max_tokens": 6}
            call = ModelCall(index, index, index + 0.5, {}, {}, sampling, **arrays)
            save_call(run / task, call)
            old = np.full(6, O) if index else np.empty(0)
            source = np.concatenate([source, old, np.full(3, S)])
    return run


def decoded(request):
    """Read the program of a request as the server does, with the checks of AKV.

    Args:
        request: The body of the request.

    Returns:
        The `ContextProgram` of AKV.
    """
    wire = json.loads(json.dumps(request["context_program"]))
    return akv._planner()[1].ContextProgram.from_wire(wire, request["input_ids"])


class FakeAkv:
    """Reads the programs as AKV does. The answer depends on the visible tokens only."""

    def __init__(self, name, answer) -> None:
        """Start the server in a thread.

        Args:
            name: The model that it claims to run.
            answer: Gives the answer to the visible tokens and the number of the draw.
        """
        self.requests, self.failures = [], 0
        self.flushes, self.cached = 0, False  # whether a request ran since the cache was emptied
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                """Name the model."""
                self.reply(200, {"model_path": name})

            def do_POST(self):
                """Answer a request, empty the cache, or fail if a failure was asked for."""
                body = self.rfile.read(int(self.headers["Content-Length"]))
                if self.path.startswith("/flush_cache"):
                    if fake.failures:
                        fake.failures -= 1
                        self.reply(400, "requests are running")
                        return
                    fake.flushes, fake.cached = fake.flushes + 1, False
                    self.reply(200, "Cache flushed.")
                    return
                request = json.loads(body)
                fake.requests.append(request)
                if fake.failures:
                    fake.failures -= 1
                    self.reply(500, {"error": "scripted failure"})
                    return
                ids = np.array(request["input_ids"])
                if "context_program" in request:
                    ids = ids[decoded(request).layout.keep_mask.numpy()]
                n = request["sampling_params"]["n"]
                answers = [answer(ids, i) for i in range(n)]
                prompt = len(request["input_ids"])
                for item in answers:
                    counted = {"prompt_tokens": prompt, "cached_tokens": prompt * fake.cached}
                    item["meta_info"] |= counted
                fake.cached = True
                self.reply(200, answers)

            def reply(self, status, body):
                """Send a response.

                Args:
                    status: The HTTP status.
                    body: The content, which is sent as JSON.
                """
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                """Print nothing.

                Args:
                    *args: The message and its values.
                """
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.client = Akv(f"http://127.0.0.1:{self.http.server_port}")
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


def finished(ids, matched):
    """Write the answer of the server for an output that ended by itself.

    Args:
        ids: The tokens of the output.
        matched: The token that ended it.

    Returns:
        The answer.
    """
    meta = {"finish_reason": {"type": "stop", "matched": matched}}
    meta["output_token_logprobs"] = [[-0.5 * i, token, None] for i, token in enumerate(ids)]
    return {"output_ids": ids, "meta_info": meta}
