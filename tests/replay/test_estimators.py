import csv
import json

import numpy as np
import pytest

from kv_retention.analysis.report import _bin, load_steps, make_report, warnings, write_table
from kv_retention.measure.estimators import (
    STATES,
    depth_of_draws,
    estimate,
    matches,
    restore_error,
    state_distribution,
    violates_nesting,
)


def make_step(
    task, new, text, kv, *, again=None, control=None, contiguous=None, more=None, **changes
):
    draws = len(new)
    e = {"new": new, "text": text, "kv": kv, "full": [1] * draws}
    e["full_again"] = again or [1] * draws
    e["random_control"] = control or [0] * draws
    e["text_contiguous"] = contiguous or text
    e |= more or {}
    conditions = {
        name: {
            "agreement": [bool(x) for x in values],
            "token_agreement": [0.5] * draws,
            "actions": [["call", ["bash", "{}"]]] * draws,
            "tools": ["bash:ls"] * draws,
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
    assert "the known states were not measured" in report["warnings"]
    json.dumps(report, allow_nan=False)
    write_table(report, tmp_path / "report.csv")
    with (tmp_path / "report.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    raw = [r for r in rows if r["group"] == "main" and r["quantity"] == "raw"]
    assert len(raw) == 1 and float(raw[0]["estimate"]) == 0.5


def test_warnings():
    good = estimate([make_step(t, [0, 1], [1, 1], [1, 1]) for t in "abc"], 100)
    designs = {
        name: {"draws": 10, "solved": 9, "states": dict.fromkeys(STATES, 0.0) | {name: 0.95}}
        for name in ("reflex", "written", "raw")
    }
    assert warnings(good, {"designs": designs}) == []
    designs["raw"]["states"] = dict.fromkeys(STATES, 0.0) | {"latent": 1.0}
    designs["reflex"]["solved"] = 2
    found = warnings(good, {"designs": designs})
    assert len(found) == 2 and "known reflex" in found[0] and "known raw" in found[1]
    bad = [make_step(t, [1, 1], [0, 0], [1, 1], again=[0, 1], control=[1, 1]) for t in "abc"]
    found = warnings(estimate(bad, 100), None)
    assert [w.split()[-1] for w in found[:3]] == ["(epsilon)", "(eta)", "(delta)"]


def test_same_tool_with_other_arguments():
    step = make_step("a", [0, 0], [0, 1], [0, 1])
    step["conditions"]["new"]["tools"] = ["bash:ls", "bash:cat"]
    values = {k: v["estimate"] for k, v in estimate([step])["estimates"].items()}
    assert (values["reflex"], values["written"], values["raw"]) == (0, 0.5, 0.5)
    assert (values["tool_reflex"], values["tool_written"], values["tool_raw"]) == (0.5, 0.5, 0)


def with_actions(step, **actions):
    for name, drawn in actions.items():
        step["conditions"][name]["actions"] = [["answer", x] for x in drawn]
    return step


def test_distance_by_hand():
    assert matches(list("aab"), list("aab")) == pytest.approx(1 / 3)
    assert matches(list("aab"), list("bba")) == pytest.approx(5 / 6 - 1 / 6)

    step = make_step("a", [0, 0], [0, 0], [1, 1])
    step = with_actions(step, full="aa", kv="aa", text="bb", new="ab")
    values = {k: v["estimate"] for k, v in estimate([step])["estimates"].items()}
    assert values["self_full"] == 1
    assert (values["distance_kv"], values["overlap_kv"]) == (0, 1)
    assert (values["distance_text"], values["overlap_text"]) == (1, 0)
    # The estimate has no bias, but it is rough for two draws. The true distance is 0.25.
    assert (values["distance_new"], values["overlap_new"]) == (0, 1)
    assert values["tool_distance_text"] == 0
    assert "distance_kv" not in estimate([make_step("a", [1], [1], [1])])["estimates"]


def test_restore_error_by_hand():
    step = with_actions(make_step("a", *[[0, 0, 0]] * 3), text="abb", kv="aab")
    nu, distance = restore_error(step)
    assert nu == pytest.approx(1 / 3)
    # Each repeats an action in 1 of 3 pairs, and 2 of the 6 pairs between them are equal.
    assert distance == pytest.approx(1 / 3 - 2 / 6)
    values = estimate([step])["estimates"]
    assert values["nu"]["estimate"] == nu and values["tool_nu"]["estimate"] == 0
    assert values["nu_distance"]["estimate"] == pytest.approx(distance)


def test_distance_is_not_misled_by_chance_disagreement():
    """Kv has the distribution of Full with other noise, and Text has another one."""
    random = np.random.default_rng(0)
    steps = []
    for i in range(600):
        full, kv = (random.choice(list("abc"), 16, p=[0.5, 0.3, 0.2]) for _ in range(2))
        text = random.choice(list("abd"), 16, p=[0.2, 0.3, 0.5])
        e = [(x == full).astype(int).tolist() for x in (text, kv)]
        step = make_step(str(i), [0] * 16, *e)
        steps.append(with_actions(step, full=full, kv=kv, text=text))
    values = estimate(steps, resamples=300)["estimates"]
    assert values["E_kv"]["estimate"] == pytest.approx(0.38, abs=0.02)  # looks raw
    assert values["raw"]["estimate"] > 0.4
    assert values["distance_kv"]["estimate"] == pytest.approx(0, abs=0.01)
    assert values["overlap_kv"]["estimate"] == pytest.approx(1, abs=0.03)
    # Half of 0.3^2 + 0.2^2 + 0.5^2
    assert values["distance_text"]["estimate"] == pytest.approx(0.19, abs=0.02)


def test_depth_by_hand():
    # Draws: agrees from the start, from depth 2, by chance at 1 and then from 4, and never.
    e = np.array([[1, 0, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1] * 4], dtype=bool)
    first, lasting = depth_of_draws(e)
    assert first.tolist() == [0, 2, 1, 4] and lasting.tolist() == [0, 2, 3, 4]

    kv, one, two, four = e[:4].astype(int).tolist()
    more = {"depth_2": two, "depth_1": one, "depth_4": four}  # in any order
    restored = {"1": 10, "2": 30, "4": 50, "full": 60}
    step = make_step("a", [0] * 4, [0] * 4, kv, more=more, restored=restored)
    values = {k: v["estimate"] for k, v in estimate([step])["estimates"].items()}
    assert [values[f"E_{n}"] for n in ("kv", "depth_1", "depth_2", "depth_4")] == [
        0.25,
        0.5,
        0.5,
        0.75,
    ]
    assert values["phi_first"] == (0 + 30 + 10 + 60) / 4
    assert values["phi_lasting"] == (0 + 30 + 50 + 60) / 4
    assert values["depth_first_1"] == 0.25 and values["depth_lasting_1"] == 0
    assert values["depth_first_kv"] == values["E_kv"]


def test_rolling_and_mixed_by_hand():
    more = {"depth_1": [1, 1, 1, 0], "rolling_1": [0, 0, 0, 0], "rolling_2": [1, 0, 1, 0]}
    more |= {"near_32": [1, 1, 0, 0]}
    restored = {"1": 10, "full": 60}
    step = make_step("a", [0] * 4, [1, 0, 0, 0], [1, 1, 1, 0], more=more, restored=restored)
    values = {k: v["estimate"] for k, v in estimate([step])["estimates"].items()}
    assert values["loss_rolling_1"] == 0.75  # against Kv
    assert values["loss_rolling_2"] == 0.25  # against depth 1
    assert values["gain_near_32"] == 0.25 and values["recovered_near_32"] == 0.5
    # Nothing to recover if Kv is not better than Text
    step = make_step("a", [0], [1], [1], more={"near_32": [1]})
    assert estimate([step])["estimates"]["recovered_near_32"]["estimate"] is None


def test_bins():
    assert [_bin(x, (0, 5, 10)) for x in (0, 4, 5, 10, 99)] == ["0-4", "0-4", "5-9", "10+", "10+"]


def without_noise(step):
    """The same step as measured in AKV, where every condition has draws of its own."""
    for condition in step["conditions"].values():
        del condition["agreement"], condition["token_agreement"]
    return step


def test_parts_by_hand():
    step = without_noise(make_step("a", *[[0, 0]] * 3))
    step = with_actions(step, full="aa", kv="aa", text="bb", new="cc", full_again="aa")
    step = with_actions(step, random_control="dd", text_contiguous="aa")
    values = {k: v["estimate"] for k, v in estimate([step])["estimates"].items()}
    # The cache brings the action to that of Full, and the text alone does not.
    assert [values[f"part_{x}"] for x in ("text", "cache", "responses")] == [0, 1, 0]
    assert values["nu_distance"] == 1 and values["distance_full_again"] == 0
    assert (values["control_distance"], values["position_distance"]) == (1, -1)
    assert values["tool_part_cache"] == 0
    assert not {"raw", "nu", "E_kv", "eta", "phi_first"} & set(values)


def test_warnings_without_shared_noise():
    def result(**actions):
        steps = [without_noise(make_step(t, *[[0] * 4] * 3)) for t in "abc"]
        return estimate([with_actions(s, **actions) for s in steps], 100)

    same = {"full": "aaaa", "kv": "aaaa", "full_again": "aaaa"}
    right = {"new": 0.0, "text": 0.0, "kv": 0.0, "full": 0.9}
    expected = {"new": False, "text": False, "kv": False, "full": True}
    answers = {"raw": {"draws": 10, "right": right, "expected": expected}}
    good = result(**same, random_control="bbbb")
    assert warnings(good, {"answers": answers}) == []
    right["kv"] = 0.5
    (found,) = warnings(good, {"answers": answers})
    assert "known raw: kv" in found
    right["full"] = 0.1
    (found,) = warnings(good, {"answers": answers})
    assert "Full is right in only" in found
    bad = result(**same | {"full_again": "bbbb"}, random_control="aaaa")
    found = warnings(bad, {"answers": {}})
    assert [w.split()[-1] for w in found] == ["(distance_full_again)", "(control_distance)"]
    unique = result(full="abcd", kv="abcd", full_again="abcd", random_control="efgh")
    assert "(self_full)" in warnings(unique, {"answers": {}})[0]
