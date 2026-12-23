"""Real agents with a real, small model behind the recorder. No CUDA is needed.

    uv run --group agents pytest -m local_model

The model is served by transformers and not by vLLM. The commands that the model writes
are never executed. The model is too small to solve anything, so the tests check the
recording and not the answers.
"""

import json
import os
import re

import pytest

from kv_retention.models import Model
from kv_retention.trajectories.check import problems
from kv_retention.trajectories.partition import Source
from kv_retention.trajectories.store import load_trajectory

from .conftest import QWEN_FORMAT, FakeVLLM, Setup

pytestmark = pytest.mark.local_model

NAME = "Qwen/Qwen2.5-0.5B-Instruct"
SETTINGS = Model(
    QWEN_FORMAT,
    (151645, 151643),
    {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.1},
)
MAX_CALLS = 12
SEED = int(os.environ.get("SEED", 1))


class LocalModel(FakeVLLM):
    """Generates the answers instead of reading them from a script."""

    def __init__(self, tokenizer, model) -> None:
        self.model = model
        super().__init__(tokenizer)

    def generate(self, prompt_ids: list[int], request: dict) -> list[int]:
        import torch

        prompt = torch.tensor([prompt_ids], device=self.model.device)
        torch.manual_seed(request.get("seed", 0))
        output = self.model.generate(
            prompt,
            attention_mask=torch.ones_like(prompt),
            do_sample=True,
            temperature=request["temperature"],
            top_p=request["top_p"],
            top_k=request["top_k"],
            repetition_penalty=request["repetition_penalty"],
            max_new_tokens=min(request.get("max_tokens") or 200, 200),
        )
        return output[0, len(prompt_ids) :].tolist()

    def answer(self, request: dict) -> tuple[int, dict]:
        self.requests.append(request)
        prompt_ids = self.render(request)
        output_ids = self.generate(prompt_ids, request)
        text = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        message = {"role": "assistant", "content": text}
        if request.get("tools"):
            message |= parse_tool_calls(text, len(self.requests))
        reason = "tool_calls" if message.get("tool_calls") else "stop"
        if output_ids[-1] not in self.model.generation_config.eos_token_id:
            reason = "length"
        choice = {"index": 0, "message": message, "finish_reason": reason, "token_ids": output_ids}
        response = {"id": "chatcmpl-0", "object": "chat.completion", "created": 1}
        response |= {"model": request["model"], "choices": [choice]}
        return 200, response | {"prompt_token_ids": prompt_ids}


def parse_tool_calls(text: str, number: int) -> dict:
    """What the hermes parser of vLLM does, for well-formed calls."""
    calls = []
    for i, body in enumerate(re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S)):
        try:
            call = json.loads(body)
            function = {"name": call["name"], "arguments": json.dumps(call["arguments"])}
        except (ValueError, KeyError, TypeError):
            return {}
        calls.append({"id": f"call_{number}_{i}", "type": "function", "function": function})
    return {"tool_calls": calls, "content": text.split("<tool_call>")[0] or None} if calls else {}


@pytest.fixture(scope="module")
def loaded():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from kv_retention.cache.attention import NAME as ATTENTION

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = transformers.AutoModelForCausalLM.from_pretrained(
        NAME, dtype=torch.float32, attn_implementation=ATTENTION
    )
    return transformers.AutoTokenizer.from_pretrained(NAME), model.to(device).eval()


@pytest.fixture
def local(loaded, tmp_path):
    tokenizer, model = loaded
    s = Setup(NAME, tokenizer, tmp_path / "run", LocalModel(tokenizer, model), SETTINGS)
    yield s
    s.close()


def check_recording(s: Setup, task_id: str, observation: str):
    trajectory = load_trajectory(s.out / task_id)
    assert problems(trajectory) == []
    assert all(call.error is None for call in trajectory.calls)
    assert len(trajectory.calls) == len(s.fake.requests)
    for call in trajectory.calls:
        assert call.prompt_ids.tolist() == s.fake.render(call.request)
        assert observation not in s.text(call, Source.INSTRUCTIONS)
        assert observation not in s.text(call, Source.OWN)
        assert len(call.output_ids) > 0
    # The model called a tool at least once, and the response reached the next context.
    assert len(trajectory.steps) >= 2
    assert observation in s.text(trajectory.steps[1], Source.NEW_TOOL)
    # A stored step can be replayed: the same tokens, settings and seed give the same output.
    last = trajectory.steps[-1]
    replayed = s.fake.generate(last.prompt_ids.tolist(), last.request)
    assert replayed == last.output_ids.tolist()
    return trajectory


def check_replay(s: Setup, call) -> None:
    """The step can be replayed under the four conditions (Eq. 2 to 5)."""
    from kv_retention.measure.replay import replay_step

    arguments = {"step": "s", "draws": 2, "settings": SETTINGS, "answers": None}
    model = s.fake.model
    result = replay_step(model, s.tokenizer, call, max_tokens=60, **arguments)
    assert list(result.actions) == ["new", "text", "kv", "full"]
    assert result.agreement["full"] == [True, True]
    assert result.token_agreement["full"] == [1.0, 1.0]
    for name in ("new", "text", "kv"):
        assert all(0 <= alpha <= 1 for alpha in result.token_agreement[name])
    # O_t changes the distribution of the step, and more than rounding does.
    assert max(result.token_agreement["text"]) < 0.999
    again = replay_step(model, s.tokenizer, call, max_tokens=60, **arguments)
    assert again.outputs == result.outputs


def check_measurement(s: Setup) -> None:
    """From the recorded run to the report (Eq. 6 to 10)."""
    from kv_retention.analysis.report import load_steps, make_report
    from kv_retention.measure.transformers import measure_run

    out = s.out.parent / "results"
    measure_run(s.out, out, s.fake.model, s.tokenizer, SETTINGS, None, draws=4, max_tokens=60)
    steps = load_steps(out)
    assert len(steps) == len(load_trajectory(s.out / "a__b-3").steps)
    values = make_report(steps, resamples=100)["main"]["estimates"]
    assert values["epsilon"]["estimate"] == 0
    assert values["pi_old"]["estimate"] > 0
    names = ("reflex", "written", "latent", "raw")
    assert sum(values[name]["estimate"] for name in names) == pytest.approx(1)


def test_qwen_agent(local):
    agents = pytest.importorskip("qwen_agent.agents")
    from qwen_agent.tools.base import BaseTool

    class Search(BaseTool):
        name = "search"
        description = "Search the library. Always use this tool before answering."
        parameters = {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "the search query"}},
            "required": ["query"],
        }

        def call(self, params, **kwargs):
            return "OBSERVED: 'The Tin Harbour' was written by Ida Holm in 1931."

    # As init_qwen_agent in BrowseComp-Plus, with a seed
    generate = {"max_tokens": 200, "top_p": 0.8, "temperature": 0.7, "seed": SEED}
    generate["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True}}
    llm = {"model": NAME, "model_server": local.url, "api_key": "EMPTY", "generate_cfg": generate}
    agent = agents.Assistant(llm=llm, function_list=[Search()])
    question = "Use the search tool to find the book 'The Tin Harbour'. Who wrote it?"
    for _ in agent.run(messages=[{"role": "user", "content": question}]):
        pass
    trajectory = check_recording(local, "1", "OBSERVED")
    assert not any(call.harness.any() for call in trajectory.calls)


def test_mini_swe_agent(local):
    pytest.importorskip("minisweagent")
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.config import get_config_from_spec
    from minisweagent.models import get_model
    from minisweagent.utils.serialize import recursive_merge

    class NoExecution:
        """Answers every command with the same text and runs none."""

        def execute(self, action, cwd="", **kwargs):
            return {"output": "OBSERVED: setup.py src tests", "returncode": 0, "exception_info": ""}

        def get_template_vars(self, **kwargs):
            names = ("system", "release", "version", "machine")
            return dict.fromkeys(names, "test") | {"cwd": "/testbed"}

        def serialize(self):
            return {}

    # A model of this size cannot follow the instructions for SWE-bench. It needs an example.
    example = '<tool_call>\n{"name": "bash", "arguments": {"command": "ls"}}\n</tool_call>'
    instructions = "{{task}} Answer with one call of the bash tool, for example:\n" + example
    # It also makes many format errors, after three of which the agent would stop.
    limits = {"step_limit": MAX_CALLS, "max_consecutive_format_errors": 0}
    kwargs = {"api_base": local.url, "seed": SEED, "max_tokens": 200}
    config = recursive_merge(
        get_config_from_spec("swebench.yaml"),
        get_config_from_spec("configs/mini-swe-agent.yaml"),
        {"model": {"model_name": f"hosted_vllm/{NAME}", "model_kwargs": kwargs}},
        {"agent": limits | {"instance_template": instructions}},
    )
    agent = DefaultAgent(get_model(config=config["model"]), NoExecution(), **config["agent"])
    agent.run("Fix the bug.")
    trajectory = check_recording(local, "a__b-3", "OBSERVED")
    assert len(trajectory.steps) >= 3
    last = trajectory.steps[-1]
    assert "OBSERVED" in local.text(last, Source.OLD_TOOL)
    assert "OBSERVED" not in local.tokenizer.decode(last.prompt_ids[last.harness])
    check_replay(local, last)
    check_measurement(local)
