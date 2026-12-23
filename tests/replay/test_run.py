import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kv_retention.actions.parse import MALFORMED, Action  # noqa: E402
from kv_retention.cache.conditions import four_conditions, latest_tool_responses  # noqa: E402
from kv_retention.calibration.controls import control_conditions  # noqa: E402
from kv_retention.calibration.known import RIGHT, as_call, make_task  # noqa: E402
from kv_retention.measure.steps import chosen_steps, only_in_old, tool_label, tool_labels  # noqa: E402
from kv_retention.models import Model  # noqa: E402
from kv_retention.trajectories.partition import Source  # noqa: E402
from kv_retention.trajectories.store import ModelCall, save_call  # noqa: E402

from ..trajectories.conftest import (  # noqa: E402, F401
    GPT_OSS,
    QWEN3,
    QWEN_FORMAT,
    TONGYI,
    settings_of,
    tokenizers,
)
from ..trajectories.conftest import QWEN as QWEN_NAME  # noqa: E402
from .conftest import SOURCE, VOCABULARY, N, O, P, S  # noqa: E402
from .reference import condition_states  # noqa: E402

SETTINGS = Model(QWEN_FORMAT, stop_ids=(0, 1))


def controls(source=SOURCE, seed=0):
    return control_conditions(source, np.random.default_rng(seed))


def test_control_conditions():
    again, random, contiguous = controls()
    full, text = four_conditions(SOURCE)[3], four_conditions(SOURCE)[1]
    np.testing.assert_array_equal(again.visible, full.visible)
    assert again.rerun and again.key != full.key
    dropped = ~random.visible
    assert dropped.sum() == (SOURCE == O).sum()
    assert np.isin(SOURCE[dropped], [S, O]).all() and (SOURCE[dropped] == S).any()
    np.testing.assert_array_equal(random.computed_with, full.computed_with)
    np.testing.assert_array_equal(contiguous.visible, text.visible)
    assert contiguous.positions[contiguous.visible].tolist() == list(range(text.visible.sum()))


def test_contiguous_text_is_the_model_on_the_shorter_text(model, prompt_ids):
    kept = SOURCE != O
    with torch.inference_mode():
        ids = torch.as_tensor(prompt_ids[kept], dtype=torch.long)[None]
        expected = model(input_ids=ids).logits[0, -1].float()
    _, state = next(condition_states(model, prompt_ids, SOURCE == N, controls()[2:]))
    torch.testing.assert_close(state.logits, expected)


class Tokenizer:
    def decode(self, ids):
        return " ".join(f"w{i}" for i in ids)


def record(run):
    """Two trajectories with three steps, from random tokens."""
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


def test_chosen_steps():
    def task(name, length):
        """The first two steps have no old tool responses."""
        sources = [np.array([P, S, O, N] if i > 1 else [P, N]) for i in range(length)]
        return SimpleNamespace(task_id=name, steps=[SimpleNamespace(source=x) for x in sources])

    long = task("a", 40)
    assert chosen_steps(long, None, 0) == list(range(40))
    ten = chosen_steps(long, 10, 0)
    assert len(set(ten)) == 10 and ten == sorted(ten) and min(ten) > 1
    assert ten == chosen_steps(long, 10, 0)
    assert set(chosen_steps(long, 5, 0)) < set(ten)
    assert ten != chosen_steps(long, 10, 1) and ten != chosen_steps(task("b", 40), 10, 0)
    assert chosen_steps(task("a", 6), 10, 0) == [2, 3, 4, 5]
    assert chosen_steps(task("a", 2), 10, 0) == []


@pytest.mark.parametrize("name", [QWEN3, TONGYI, GPT_OSS])
def test_details_that_only_old_responses_have(tokenizers, name):  # noqa: F811
    tokenizer = tokenizers[name]

    def found(design, code=None, depth=1):
        task = make_task(design, np.random.default_rng(0), depth=depth)
        call = as_call(task, tokenizer, settings_of(name))
        arguments = json.dumps({"code": code or task.code})
        return only_in_old(call, Action("call", (("submit", arguments),)), tokenizer), task.code

    for design in ("raw", "latent"):
        words, code = found(design)
        assert words == [code]
    for design in ("reflex", "written"):
        assert found(design)[0] == []  # the step sees the code
    assert found("raw", "no-such-code")[0] == []
    task = make_task("raw", np.random.default_rng(0))
    call = as_call(task, tokenizer, settings_of(name))
    assert only_in_old(call, MALFORMED, tokenizer) == []


def test_tool_label():
    def bash(command):
        return Action("call", (("bash", json.dumps({"command": command})),))

    assert tool_label(bash("grep -rn x .")) == "bash:grep"
    assert tool_label(bash("cd /testbed && /usr/bin/python t.py")) == "bash:python"
    assert tool_label(bash("cd a; A=1 B=2 make")) == "bash:make"
    assert tool_label(bash("")) == "bash"
    assert tool_label(Action("call", (("search", '{"q": "x"}'),))) == "search"
    assert tool_label(MALFORMED) == "malformed"
    two = Action("call", (*bash("ls -l").content, *bash("cat x").content))
    assert tool_label(two) == "bash:ls" and tool_labels(two) == "bash:ls + bash:cat"


@pytest.mark.parametrize("name", [QWEN_NAME, QWEN3, TONGYI, GPT_OSS])
def test_known_tasks_have_the_code_where_the_design_says(tokenizers, name):  # noqa: F811
    tokenizer = tokenizers[name]
    expected = {"reflex": {N}, "written": {S, O}, "raw": {O}, "latent": {O}}
    for design in RIGHT:
        task = make_task(design, np.random.default_rng(0))
        call = as_call(task, tokenizer, settings_of(name))
        texts = {s: tokenizer.decode(call.prompt_ids[call.source == s]) for s in Source}
        assert {s for s in Source if task.code in texts[s]} == expected[design]
        assert "Call the tool submit with the code of" in texts[N]
        assert not call.harness.any()


@pytest.mark.parametrize("depth", [1, 2, 4])
def test_known_depth_is_the_place_of_the_table(tokenizers, depth):  # noqa: F811
    task = make_task("raw", np.random.default_rng(0), depth=depth)
    call = as_call(task, tokenizers[QWEN_NAME], settings_of(QWEN_NAME))
    code = tokenizers[QWEN_NAME].encode(task.code, add_special_tokens=False)
    for k in range(1, depth + 1):
        ids = call.prompt_ids[latest_tool_responses(call.source, call.turn, k)].tolist()
        found = any(ids[i : i + len(code)] == code for i in range(len(ids)))
        assert found == (k == depth)
