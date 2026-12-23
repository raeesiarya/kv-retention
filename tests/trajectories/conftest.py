"""A stand-in for vLLM that renders prompts with the real tokenizers, without a GPU."""

import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from kv_retention.models import Model, find_config, load_settings
from kv_retention.models.formats import ChatFormat, parse_harmony, parse_hermes
from kv_retention.trajectories.proxy import Recorder, make_server

QWEN = "Qwen/Qwen2.5-7B-Instruct-1M"
QWEN3 = "Qwen/Qwen3-30B-A3B-Thinking-2507"
TONGYI = "Alibaba-NLP/Tongyi-DeepResearch-30B-A3B"
GPT_OSS = "openai/gpt-oss-20b"
# The token ids that the formats have to find in the tokenizers. Written down by hand.
QWEN_FORMAT = ChatFormat(
    start=151644,  # <|im_start|>
    user=872,
    assistant=77091,
    instructions=(8948,),
    parse=parse_hermes,
    # "\n<tool_response" without its ">", which is one token with the line breaks after it
    tool_response=(198, 27, 14172, 9655),
)
QWEN3_FORMAT = ChatFormat(
    start=151644,
    user=872,
    assistant=77091,
    instructions=(8948,),
    parse=parse_hermes,
    tool_response=(198, 151665),
    prefix=5,
    empty_messages=True,
    thinks=True,
)
TONGYI_FORMAT = replace(QWEN3_FORMAT, prefix=3)  # without <think> and a line break
HARMONY_FORMAT = ChatFormat(
    start=200006,  # <|start|>
    user=1428,
    assistant=173781,
    instructions=(17360, 77944),
    parse=parse_harmony,
    prefix=2,
)
TASKS = {"1": "Who wrote it?", "12": "Who wrote it? And when?", "a__b-3": "Fix the bug."}


def settings_of(name: str) -> Model:
    if name == QWEN:  # the small models of the local tests have its format
        return load_settings(QWEN, "hermes")
    return find_config(name).settings()


@pytest.fixture(scope="session")
def tokenizers():
    transformers = pytest.importorskip("transformers")
    names = (QWEN, QWEN3, TONGYI, GPT_OSS)
    try:
        return {m: transformers.AutoTokenizer.from_pretrained(m) for m in names}
    except OSError as error:
        pytest.skip(f"tokenizers are not available: {error}")


class FakeVLLM:
    """Answers chat requests with the scripted messages, in order. A script entry that is
    an integer is an HTTP error with that status."""

    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        self.script: list = []
        self.requests: list[dict] = []
        self.return_token_ids = True
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                status, body = fake.answer(request)
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def render(self, request: dict) -> list[int]:
        messages = [dict(m) for m in request["messages"]]
        for message in messages:
            if message.get("reasoning"):
                message["thinking"] = message.pop("reasoning")
        text = self.tokenizer.apply_chat_template(
            messages, tools=request.get("tools"), add_generation_prompt=True, tokenize=False
        )
        return self.tokenizer.encode(text, add_special_tokens=False)

    def answer(self, request: dict) -> tuple[int, dict]:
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
    def __init__(self, model: str, tokenizer, out, fake=None, settings=None) -> None:
        self.model, self.tokenizer, self.out = model, tokenizer, out
        self.fake = fake or FakeVLLM(tokenizer)
        self.recorder = Recorder(settings or settings_of(model), self.fake.url, out, TASKS)
        self.http = make_server(self.recorder, 0)
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def client(self):
        openai = pytest.importorskip("openai")
        return openai.OpenAI(base_url=self.url, api_key="EMPTY", max_retries=0)

    def text(self, call, source) -> str:
        return self.tokenizer.decode(call.prompt_ids[call.source == source])

    def close(self) -> None:
        for server in (self.http, self.fake.http):
            server.shutdown()
            server.server_close()


@pytest.fixture
def setup(tokenizers, tmp_path):
    created = []

    def make(model: str) -> Setup:
        created.append(Setup(model, tokenizers[model], tmp_path / "run"))
        return created[-1]

    yield make
    for item in created:
        item.close()
