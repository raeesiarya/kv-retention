"""The requests to AKV, compiled by the code of AKV, and the measurement with a server that
is a stand-in: AKV itself needs CUDA."""

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tvm_ffi")

from kv_retention.actions.parse import normalize_answer  # noqa: E402
from kv_retention.analysis.report import load_steps, make_report  # noqa: E402
from kv_retention.cache import conditions as c  # noqa: E402
from kv_retention.cache.conditions import (  # noqa: E402
    depth_conditions,
    four_conditions,
    rolling_conditions,
)
from kv_retention.calibration.known import check_known_answers  # noqa: E402
from kv_retention.measure.akv import measure_run, sample_step  # noqa: E402
from kv_retention.models import NEUTRAL_SAMPLING  # noqa: E402
from kv_retention.serving import akv  # noqa: E402
from kv_retention.serving.akv import (  # noqa: E402
    NEVER,
    Akv,
    ServerError,
    compile_program,
    drop_events,
    make_request,
    sampling_params,
    visible_until,
)
from kv_retention.trajectories.store import load_outputs, load_trajectory  # noqa: E402

from ..trajectories.conftest import GPT_OSS, QWEN3, TONGYI, settings_of, tokenizers  # noqa: E402, F401
from .conftest import SOURCE, TURN, N  # noqa: E402
from .reference import condition_states  # noqa: E402
from .test_depth import forward  # noqa: E402
from .test_run import SETTINGS, Tokenizer, controls, record  # noqa: E402

if not akv.SOURCE.is_dir():
    pytest.skip("needs the submodule third_party/AKV", allow_module_level=True)

NEWEST = SOURCE == N
INDEX = np.arange(len(SOURCE))


def decoded(request):
    """What the server reads from a request, with the checks of AKV."""
    wire = json.loads(json.dumps(request["context_program"]))
    return akv._planner()[1].ContextProgram.from_wire(wire, request["input_ids"])


def test_programs_give_the_caches_of_the_conditions(model, prompt_ids, monkeypatch):
    """A token attends to those before it that AKV has not dropped yet. The model under this
    mask gives the same next token as the caches of the reference."""
    monkeypatch.setattr(c, "ROLLING", (1, 2, 3))
    conditions = four_conditions(SOURCE) + depth_conditions(SOURCE, TURN)[:2]
    conditions += rolling_conditions(SOURCE, TURN) + [controls()[1]]
    for condition, state in condition_states(model, prompt_ids, NEWEST, conditions):
        program = decoded(make_request(prompt_ids, NEWEST, condition))
        assert program.layout.keep_mask.tolist() == condition.visible.tolist()
        assert program.layout.positions.tolist() == INDEX.tolist()
        until = program.visible_until.numpy()
        allowed = (INDEX[None, :] <= INDEX[:, None]) & (INDEX[:, None] < until[None, :])
        torch.testing.assert_close(state.logits, forward(model, prompt_ids, allowed)[1])


def test_the_program_drops_what_the_visibility_says(prompt_ids):
    """The events, which the server executes, and the visibility are the same information."""
    for condition in [*four_conditions(SOURCE), controls()[1], *rolling_conditions(SOURCE, TURN)]:
        until = visible_until(condition, NEWEST)
        layout = compile_program(prompt_ids, until).layout
        found = np.full(len(SOURCE), NEVER)
        offsets, ranges = layout.drop_range_offsets.tolist(), layout.drop_ranges.reshape(-1, 2)
        for i, event in enumerate(layout.drop_insert_offsets.tolist()):
            for start, end in ranges[offsets[i] : offsets[i + 1]].tolist():
                assert end <= event  # nothing is dropped before it is processed
                found[start:end] = event
        np.testing.assert_array_equal(found, until)


def test_events_by_hand():
    until = np.array([NEVER, 3, 3, NEVER, 7, 7, 3, 7])
    events, offsets, ranges = drop_events(until)
    assert events.tolist() == [3, 7] and offsets.tolist() == [0, 2, 4]
    assert ranges.tolist() == [1, 3, 6, 7, 4, 6, 7, 8]
    assert [x.tolist() for x in drop_events(np.full(3, NEVER))] == [[], [0], []]


def test_ordinary_requests(prompt_ids):
    again, _, contiguous = controls()
    assert make_request(prompt_ids, NEWEST, again) == {"input_ids": prompt_ids.tolist()}
    text = make_request(prompt_ids, NEWEST, contiguous)
    assert text == {"input_ids": prompt_ids[four_conditions(SOURCE)[1].visible].tolist()}


def test_sampling_params():
    params = sampling_params(NEUTRAL_SAMPLING | {"top_k": 0, "max_tokens": 5}, (1, 2), 9, 4)
    assert (params["top_k"], params["max_new_tokens"], params["n"]) == (-1, 9, 4)
    assert sampling_params(NEUTRAL_SAMPLING | {"top_k": 20}, (1,), 9, 4)["top_k"] == 20
    with pytest.raises(ValueError, match="repetition"):
        sampling_params(NEUTRAL_SAMPLING | {"repetition_penalty": 1.05}, (1,), 9, 4)


class FakeAkv:
    """Reads the programs as AKV does. The answer depends on the visible tokens only."""

    def __init__(self, name, answer) -> None:
        self.requests, self.failures = [], 0
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.reply(200, {"model_path": name})

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(request)
                if fake.failures:
                    fake.failures -= 1
                    return self.reply(500, {"error": "scripted failure"})
                ids = np.array(request["input_ids"])
                if "context_program" in request:
                    ids = ids[decoded(request).layout.keep_mask.numpy()]
                n = request["sampling_params"]["n"]
                self.reply(200, [answer(ids, i) for i in range(n)])

            def reply(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.client = Akv(f"http://127.0.0.1:{self.http.server_port}")
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


def finished(ids, matched):
    meta = {"finish_reason": {"type": "stop", "matched": matched}}
    meta["output_token_logprobs"] = [[-0.5 * i, token, None] for i, token in enumerate(ids)]
    return {"output_ids": ids, "meta_info": meta}


@pytest.fixture
def fake():
    created = []

    def make(name, answer):
        created.append(FakeAkv(name, answer))
        return created[-1]

    yield make
    for server in created:
        server.http.shutdown()
        server.http.server_close()


def test_outputs(fake):
    params = {"n": 1, "stop_token_ids": [0]}
    for reason, expected in (
        ({"type": "stop", "matched": 0}, ([5, 0], True)),
        ({"type": "length", "length": 2}, ([5], False)),
    ):
        meta = {"finish_reason": reason, "output_token_logprobs": [[-1.5, 5, None]]}
        answer = {"output_ids": [5], "meta_info": meta}
        (output,) = fake("m", lambda ids, i, a=answer: a).client.generate(
            {"input_ids": [1]}, params
        )
        assert (output.ids, output.finished) == expected
        # The cut off token has none.
        np.testing.assert_array_equal(output.logprobs, [-1.5, np.nan][: len(output.ids)])
    for entries in (None, [[-1.5, 6, None]]):
        wrong = {"output_ids": [5], "meta_info": meta | {"output_token_logprobs": entries}}
        with pytest.raises(ServerError, match="log probabilities"):
            fake("m", lambda ids, i, a=wrong: a).client.generate({"input_ids": [1]}, params)
    aborted = {"output_ids": [], "meta_info": {"finish_reason": {"type": "abort"}}}
    with pytest.raises(ServerError, match="gave up"):
        fake("m", lambda ids, i: aborted).client.generate({"input_ids": [1]}, params)


def test_measurement_of_a_run(fake, tmp_path):
    run = record(tmp_path / "run")
    # Two actions in turn, which depend on whether everything is visible.
    server = fake("m", lambda ids, i: finished([len(ids), i % 2, 0], 0))
    arguments = (run, tmp_path / "out", server.client, Tokenizer(), "m", SETTINGS, normalize_answer)
    server.failures = 1
    with pytest.raises(ServerError, match="scripted"):
        measure_run(*arguments, draws=4, workers=1)
    before = len(load_steps(tmp_path / "out"))
    measure_run(*arguments, draws=4)
    steps = load_steps(tmp_path / "out")
    assert before < len(steps) == 6
    path = tmp_path / "out" / "a" / "0002.json"
    step, outputs = json.loads(path.read_text()), load_outputs(path)
    assert set(outputs) == set(step["conditions"])
    for name, drawn in outputs.items():
        assert [len(x) for x in drawn] == step["conditions"][name]["lengths"] == [3] * 4
        assert [x.tolist()[1:] for x in drawn] == [[i % 2, 0] for i in range(4)]
    logprobs = load_outputs(path, logprobs=True)
    assert all(x.tolist() == [0, -0.5, -1] for drawn in logprobs.values() for x in drawn)
    assert all(request["return_logprob"] for request in server.requests)
    prompt = len(load_trajectory(run / "a").steps[2].prompt_ids)
    assert outputs["full"][0][0] == prompt > outputs["kv"][0][0]
    # With one old response, showing 4 or 11 of them is Full. This is generated and stored once.
    assert step["outputs"]["depth_4"] == step["outputs"]["depth_11"] == "full"
    with np.load(path.with_suffix(".npz")) as arrays:
        assert "depth_4" not in arrays
    sent = len(server.requests)
    measure_run(*arguments, draws=4)
    assert len(server.requests) == sent  # finished steps are not measured again
    with pytest.raises(ValueError, match="draws"):
        measure_run(*arguments, draws=8)
    with pytest.raises(ValueError, match="recorded with"):
        measure_run(*arguments[:4], "other", SETTINGS, None)

    report = make_report(steps, resamples=100)
    values = {k: v["estimate"] for k, v in report["main"]["estimates"].items()}
    # The stand-in shows the same number of tokens under Text and Kv, and another in Full.
    assert values["distance_full_again"] == values["part_cache"] == values["nu_distance"] == 0
    assert values["distance_kv"] > 0.3
    parts = [values[name] for name in ("part_text", "part_cache", "part_responses")]
    assert sum(parts) == pytest.approx(values["distance_new"])
    assert values["distance_depth_4"] == 0  # there are no more than two old responses
    assert values["loss_distance_rolling_12"] == 0


def test_some_steps_of_every_task(fake, tmp_path):
    run = record(tmp_path / "run")  # only the last of three steps has old tool responses
    server = fake("m", lambda ids, i: finished([len(ids), 0], 0))
    arguments = (run, tmp_path / "out", server.client, Tokenizer(), "m", SETTINGS, None)
    measure_run(*arguments, draws=2, steps_per_task=2)
    measured = {(step["task"], step["step"]) for step in load_steps(tmp_path / "out")}
    assert measured == {("a", 2), ("b", 2)}
    with pytest.raises(ValueError, match="steps_per_task"):
        measure_run(*arguments, draws=2, steps_per_task=1)


@pytest.mark.parametrize("name", [QWEN3, TONGYI, GPT_OSS])
def test_known_answers(fake, tokenizers, name):  # noqa: F811
    """A stand-in that submits the code if it can see it."""
    tokenizer, settings = tokenizers[name], settings_of(name)

    def answer(ids, i):
        text = tokenizer.decode(ids)
        item = re.search(r"code of this item: (\w+)", text)
        # gpt-oss shows tool responses as JSON, with the line breaks escaped.
        table = rf"(?:\n|\\n){item.group(1)}: (\d+)" if item else r"code of this order is (\d+)"
        found = re.search(table, text)
        code = found.group(1) if found else "unknown"
        call = json.dumps({"code": code})
        if name != GPT_OSS:
            body = f'{{"name": "submit", "arguments": {call}}}'
            opening = "<think>\n" if name == TONGYI else ""
            text = f"{opening}Hm.\n</think>\n\n<tool_call>\n{body}\n</tool_call><|im_end|>"
        else:
            text = f"<|channel|>commentary to=functions.submit <|constrain|>json<|message|>{call}"
            text += "<|call|>"
        ids = tokenizer.encode(text, add_special_tokens=False)
        return finished(ids, ids[-1])

    client = fake(name, answer).client

    def sample(call, conditions, label):
        sampled = sample_step(
            client, tokenizer, settings, call, conditions, 2, normalize_answer, 50
        )
        return {condition: actions for condition, (actions, _) in sampled.items()}

    results = check_known_answers(sample, tokenizer, settings, tasks=2)
    assert len(results) == 6
    for design, result in results.items():
        for condition, expected in result["expected"].items():
            assert result["right"][condition] == expected, (design, condition)
    assert results["latent"]["right"]["kv"] == 0


def test_from_a_recording_to_the_summary(fake, tokenizers, tmp_path, capsys):  # noqa: F811
    """The commands, one after the other, with everything read from the recording."""
    from kv_retention.cli import main
    from kv_retention.trajectories.recording import Recording, write_recording

    run = record(tmp_path / "trajectories" / "any-name")
    write_recording(run, Recording("browsecomp", "Qwen3-x", QWEN3, "hermes-thinking"))
    stop = settings_of(QWEN3).stop_ids[0]
    text = "Hm.\n</think>\n\nExact Answer: {}"

    def answer(ids, i):
        output = tokenizers[QWEN3].encode(text.format(len(ids)), add_special_tokens=False)
        return finished([*output, stop], stop)

    server, out = fake(QWEN3, answer), tmp_path / "results" / "any-name"
    main(["measure", str(run), str(out), "--server", server.client.url, "--draws", "4"])
    config = json.loads((out / "config.json").read_text())
    assert config["answers"] is True and config["analyses"] == ["depth", "rolling"]
    step = json.loads((out / "a" / "0001.json").read_text())
    assert step["conditions"]["full"]["actions"][0][0] == "answer"
    # The analysis is usually done on another machine than the measurement.
    moved = (tmp_path / "moved").resolve()
    moved.mkdir()
    for part in ("trajectories", "results"):
        (tmp_path / part).rename(moved / part)
    main(["report", str(moved / "results" / "any-name")])
    main(["summary", str(moved)])
    assert "| browsecomp | Qwen3-x | 2 |" in capsys.readouterr().out
