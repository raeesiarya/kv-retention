"""A stand-in for vLLM that renders prompts with the real tokenizers, without a GPU."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from kv_retention.trajectories.proxy import Recorder, make_server
from tests.formats import settings_of

TASKS = {"1": "Who wrote it?", "12": "Who wrote it? And when?", "a__b-3": "Fix the bug."}


class FakeVLLM:
    """Answers chat requests with the scripted messages, in order.

    A script entry that is an integer is an HTTP error with that status.
    """

    def __init__(self, tokenizer) -> None:
        """Start the server in a thread.

        Args:
            tokenizer: The tokenizer that renders the prompts.
        """
        self.tokenizer = tokenizer
        self.script: list = []
        self.requests: list[dict] = []
        self.return_token_ids = True
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                """Answer a chat request."""
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                status, body = fake.answer(request)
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
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def render(self, request: dict) -> list[int]:
        """Render the prompt of a request with the chat template.

        Args:
            request: The body of the request.

        Returns:
            The token ids.
        """
        messages = [dict(m) for m in request["messages"]]
        for message in messages:
            if message.get("reasoning"):
                message["thinking"] = message.pop("reasoning")
        text = self.tokenizer.apply_chat_template(
            messages, tools=request.get("tools"), add_generation_prompt=True, tokenize=False
        )
        return self.tokenizer.encode(text, add_special_tokens=False)

    def answer(self, request: dict) -> tuple[int, dict]:
        """Take the next entry of the script.

        Args:
            request: The body of the request, which is kept.

        Returns:
            The HTTP status and the body of the response.
        """
        self.requests.append(request)
        entry = self.script.pop(0)
        if isinstance(entry, int):
            return entry, {"error": {"message": "scripted failure"}}
        message = {"role": "assistant", "content": None, "tool_calls": []} | entry
        output_ids = self.tokenizer.encode(json.dumps(entry), add_special_tokens=False)
        choice = {"index": 0, "message": message, "finish_reason": "stop"}
        response = {"id": "chatcmpl-0", "object": "chat.completion", "created": 1}
        response |= {"model": request["model"], "choices": [choice]}
        if self.return_token_ids and request.get("return_token_ids"):
            response["prompt_token_ids"] = self.render(request)
            choice["token_ids"] = output_ids
        return 200, response


class Setup:
    """A recorder in front of a stand-in for vLLM."""

    def __init__(self, model: str, tokenizer, out, fake=None, settings=None) -> None:
        """Start both servers.

        Args:
            model: The name of the model.
            tokenizer: Its tokenizer.
            out: Directory of the trajectories.
            fake: The server behind the recorder. A new stand-in if None.
            settings: The settings of the model. Those of its files if None.
        """
        self.model, self.tokenizer, self.out = model, tokenizer, out
        self.fake = fake or FakeVLLM(tokenizer)
        self.recorder = Recorder(settings or settings_of(model), self.fake.url, out, TASKS)
        self.http = make_server(self.recorder, 0)
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def client(self):
        """Create the client that an agent would use.

        Returns:
            A client of the OpenAI library that does not repeat requests.
        """
        openai = pytest.importorskip("openai")
        return openai.OpenAI(base_url=self.url, api_key="EMPTY", max_retries=0)

    def text(self, call, source) -> str:
        """Read the part of a prompt with one source.

        Args:
            call: The recorded call.
            source: The source.

        Returns:
            The text of its tokens.
        """
        return self.tokenizer.decode(call.prompt_ids[call.source == source])

    def close(self) -> None:
        """Stop both servers."""
        for server in (self.http, self.fake.http):
            server.shutdown()
            server.server_close()
