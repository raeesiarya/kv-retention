import csv
import json

import numpy as np
import pytest

from kv_retention.analysis.report import _bin, calibration, load_steps, make_report, write_table
from kv_retention.measure.estimators import (
    STATES,
    estimate,
    state_distribution,
    violates_nesting,
)


def make_step(task, new, text, kv, *, again=None, control=None, contiguous=None, **changes):
    draws = len(new)
    e = {"new": new, "text": text, "kv": kv, "full": [1] * draws}
    e["full_again"] = again or [1] * draws
    e["random_control"] = control or [0] * draws
    e["text_contiguous"] = contiguous or text
    conditions = {
        name: {
            "agreement": [bool(x) for x in values],
            "token_agreement": [0.5] * draws,
            "actions": [["call", ["bash", "{}"]]] * draws,
        }
        for name, values in e.items()
    }
    step = {"task": task, "step": 3, "tokens": {"P": 10, "S": 20, "O": 60, "N": 10}}
    step |= {"tool": "bash:ls", "answered_tool": None, "outcome": "solved"}
    step |= {"harness_in_newest": False, "harness_tokens_in_old": 20, "conditions": conditions}
    return step | changes


def test_states_by_hand():
    e = np.array([[1, 0, 0, 0, 1], [1, 1, 0, 0, 0], [1, 1, 1, 0, 1], [1, 1, 1, 1, 1]], dtype=bool)
    assert state_distribution(e).tolist() == [0.4, 0.2, 0.2, 0.2]
    # Only the last draw has a condition that agrees before one that does not.
    assert violates_nesting(e).tolist() == [False, False, False, False, True]


def test_estimates_by_hand():
    steps = [
        make_step("a", [1, 0], [1, 1], [1, 1], again=[1, 0], contiguous=[1, 0]),
        make_step("b", [0, 0], [0, 0], [1, 0], control=[1, 0]),
    ]
    steps[1]["tokens"]["O"] = 160
    values = {k: v["estimate"] for k, v in estimate(steps)["estimates"].items()}
    assert [values[name] for name in STATES] == [0.25, 0.25, 0.25, 0.25]
    assert (values["E_new"], values["E_text"], values["E_kv"]) == (0.25, 0.5, 0.75)
    assert values["gamma"] == pytest.approx(0.5)
    assert values["pi_old"] == pytest.approx(220 / 300)
    assert values["pi_old_without_harness"] == pytest.approx(180 / 300)
    assert values["epsilon"] == pytest.approx(0.25)
    assert values["delta"] == pytest.approx(0.5)
    assert values["eta"] == 0
    assert values["position_change"] == pytest.approx(-0.25)


def test_gamma_is_undefined_if_text_always_agrees():
    result = estimate([make_step(t, [1], [1], [1]) for t in "ab"])
    assert result["estimates"]["gamma"] == {"estimate": None, "interval": None}
    assert estimate([make_step("a", [1], [1], [1])])["estimates"]["reflex"]["interval"] is None
    assert estimate([])["steps"] == 0


def test_bootstrap_covers_the_truth_when_steps_are_dependent():
    """The interval over trajectories has its nominal coverage, although the steps of a
    trajectory have almost the same agreement."""
    random = np.random.default_rng(0)
    covered = 0
    for repetition in range(200):
        steps = []
        for task in range(40):
            p = random.beta(0.5, 0.5)  # mean 0.5
            for _ in range(random.integers(3, 8)):
                draws = (random.random(4) < p).astype(int).tolist()
                steps.append(make_step(str(task), draws, draws, draws))
        result = estimate(steps, resamples=400, seed=repetition)
        low, high = result["estimates"]["reflex"]["interval"]
        covered += low <= 0.5 <= high
    assert 0.88 <= covered / 200 <= 0.99


def test_report(tmp_path):
    run = tmp_path / "run"
    (run / "a").mkdir(parents=True)
    (run / "a" / "outcome.json").write_text('{"success": true, "status": "resolved"}')
    results = tmp_path / "results"
    steps = [make_step(t, [1, 0], [1, 0], [1, 0], tool=f"bash:{t}") for t in "ab"]
    steps.append(make_step("a", [1, 1], [1, 1], [1, 1], step=0))
    steps[2]["tokens"]["O"] = 0
    (results / "a").mkdir(parents=True)
    (results / "b").mkdir()
    (results / "config.json").write_text(json.dumps({"run": str(run)}))
    for i, step in enumerate(steps):
        (results / step["task"] / f"{i:04d}.json").write_text(json.dumps(step))
    loaded = load_steps(results)
    assert sorted(s["outcome"] for s in loaded) == ["solved", "solved", "unknown"]

    report = make_report(loaded, resamples=100)
    assert report["main"]["steps"] == 2 and report["all_steps"]["steps"] == 3
    assert report["main"]["estimates"]["raw"]["estimate"] == 0.5
    assert set(report["breakdowns"]["tool"]) == {"bash:a", "bash:b"}
    assert set(report["breakdowns"]["outcome"]) == {"solved", "unknown"}
    assert not report["usable"]  # the known states are missing
    json.dumps(report, allow_nan=False)
    write_table(report, tmp_path / "report.csv")
    with (tmp_path / "report.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    raw = [r for r in rows if r["group"] == "main" and r["quantity"] == "raw"]
    assert len(raw) == 1 and float(raw[0]["estimate"]) == 0.5


def test_calibration_verdicts():
    good = estimate([make_step(t, [0, 1], [1, 1], [1, 1]) for t in "abc"], 100)
    designs = {
        name: {"draws": 10, "solved": 9, "states": dict.fromkeys(STATES, 0.0) | {name: 0.95}}
        for name in ("reflex", "written", "raw")
    }
    checks = calibration(good, {"designs": designs})
    assert checks == dict.fromkeys(("identity", "random_control", "nesting", "known_states"), True)
    designs["raw"]["states"] = dict.fromkeys(STATES, 0.0) | {"latent": 1.0}
    assert calibration(good, {"designs": designs})["known_states"] is False
    bad = [make_step(t, [1, 1], [0, 0], [1, 1], again=[0, 1], control=[1, 1]) for t in "abc"]
    checks = calibration(estimate(bad, 100), None)
    assert checks == {
        "identity": False,
        "random_control": False,
        "nesting": False,
        "known_states": None,
    }
    assert calibration(estimate(bad[:1], 100), None)["identity"] is None


def test_bins():
    assert [_bin(x, (0, 5, 10)) for x in (0, 4, 5, 10, 99)] == ["0-4", "0-4", "5-9", "10+", "10+"]
