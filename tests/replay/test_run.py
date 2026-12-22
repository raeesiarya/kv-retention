import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kv_retention.actions.parse import MALFORMED, Action  # noqa: E402
from kv_retention.analysis.report import load_steps, make_report  # noqa: E402
from kv_retention.cache.conditions import four_conditions, latest_tool_responses  # noqa: E402
from kv_retention.cache.restricted import condition_states  # noqa: E402
from kv_retention.calibration.controls import control_conditions  # noqa: E402
from kv_retention.calibration.known import RIGHT, as_call, make_task  # noqa: E402
from kv_retention.measure import run as runner  # noqa: E402
from kv_retention.measure.run import measure_run, tool_label, tool_labels  # noqa: E402
from kv_retention.trajectories.models import HARMONY, MODELS, QWEN, QWEN3_THINKING, Model  # noqa: E402
from kv_retention.trajectories.partition import Source  # noqa: E402
from kv_retention.trajectories.store import ModelCall, save_call  # noqa: E402

from ..trajectories.conftest import GPT_OSS, QWEN3, tokenizers  # noqa: E402, F401
from ..trajectories.conftest import QWEN as QWEN_NAME  # noqa: E402
from .conftest import SOURCE, VOCABULARY, N, O, P, S  # noqa: E402

SETTINGS = Model(QWEN, stop_ids=(0, 1))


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


def record(run, model):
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


def results(out):
    files = {p.relative_to(out): json.loads(p.read_text()) for p in out.glob("*/*.json")}
    for step in files.values():
        del step["seconds"]
    return files


def test_an_interrupted_or_divided_run_gives_the_same_results(model, tmp_path, monkeypatch):
    run = record(tmp_path / "run", model)
    arguments = (model, Tokenizer(), SETTINGS)
    measure_run(run, tmp_path / "whole", *arguments, draws=3)
    whole = results(tmp_path / "whole")
    assert len(whole) == 6

    for shard in ((0, 2), (1, 2)):
        measure_run(run, tmp_path / "divided", *arguments, draws=3, shard=shard)
    assert results(tmp_path / "divided") == whole

    replay, calls = runner.replay_step, []

    def interrupted(*args, **kwargs):
        calls.append(kwargs["step"])
        if len(calls) == 3:
            raise KeyboardInterrupt
        return replay(*args, **kwargs)

    monkeypatch.setattr(runner, "replay_step", interrupted)
    with pytest.raises(KeyboardInterrupt):
        measure_run(run, tmp_path / "again", *arguments, draws=3)
    assert len(results(tmp_path / "again")) == 2
    measure_run(run, tmp_path / "again", *arguments, draws=3)
    assert len(calls) == 3 + 4  # finished steps are not computed again
    assert results(tmp_path / "again") == whole

    with pytest.raises(ValueError, match="draws"):
        measure_run(run, tmp_path / "again", *arguments, draws=4)

    report = make_report(load_steps(tmp_path / "whole"), resamples=100)
    assert report["all_steps"]["steps"] == 6
    values = report["main"]["estimates"]
    assert values["epsilon"]["estimate"] == 0
    shares = [values[name]["estimate"] for name in ("reflex", "written", "latent", "raw")]
    assert sum(shares) == pytest.approx(1)
    for kind in ("first", "lasting"):
        shares = [v["estimate"] for k, v in values.items() if k.startswith(f"depth_{kind}_")]
        assert len(shares) == 9 and sum(shares) == pytest.approx(1)
    assert values["phi_first"]["estimate"] <= values["phi_lasting"]["estimate"]
    assert {"loss_rolling_12", "gain_near_32", "gain_upper_50"} <= set(values)
    assert ("gain_full_layers" in values) == (model.config.sliding_window is not None)
    # At these steps there are no more than two old responses.
    assert values["E_depth_2"]["estimate"] == 1

    measure_run(run, tmp_path / "states", *arguments, draws=3, analyses=())
    for path, step in results(tmp_path / "states").items():
        assert len(step["conditions"]) == 7
        assert step["conditions"].items() <= whole[path]["conditions"].items()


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


@pytest.mark.parametrize(
    ("name", "chat_format"), [(QWEN_NAME, QWEN), (QWEN3, QWEN3_THINKING), (GPT_OSS, HARMONY)]
)
def test_known_tasks_have_the_code_where_the_design_says(tokenizers, name, chat_format):  # noqa: F811
    tokenizer = tokenizers[name]
    assert MODELS[name].chat_format == chat_format
    expected = {"reflex": {N}, "written": {S, O}, "raw": {O}, "latent": {O}}
    for design in RIGHT:
        task = make_task(design, np.random.default_rng(0))
        call = as_call(task, tokenizer, MODELS[name])
        texts = {s: tokenizer.decode(call.prompt_ids[call.source == s]) for s in Source}
        assert {s for s in Source if task.code in texts[s]} == expected[design]
        assert "Call the tool submit with the code of" in texts[N]
        assert not call.harness.any()


@pytest.mark.parametrize("depth", [1, 2, 4])
def test_known_depth_is_the_place_of_the_table(tokenizers, depth):  # noqa: F811
    task = make_task("raw", np.random.default_rng(0), depth=depth)
    call = as_call(task, tokenizers[QWEN_NAME], MODELS[QWEN_NAME])
    code = tokenizers[QWEN_NAME].encode(task.code, add_special_tokens=False)
    for k in range(1, depth + 1):
        ids = call.prompt_ids[latest_tool_responses(call.source, call.turn, k)].tolist()
        found = any(ids[i : i + len(code)] == code for i in range(len(ids)))
        assert found == (k == depth)
