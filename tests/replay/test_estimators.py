import csv
import json

import numpy as np
import pytest

from kv_retention.analysis.report import _bin, load_steps, make_report, warnings, write_table
from kv_retention.measure.estimators import estimate, matches


def make_step(task, *, more=None, **drawn):
    """A step with the given draws per condition, such as full="aab". The others draw as Full,
    and the random control never does. All actions use the same tool."""
    full = drawn.get("full", "aa")
    names = ("new", "text", "kv", "full", "full_again", "text_contiguous")
    draws = dict.fromkeys(names, full) | {"random_control": "z" * len(full)}
    conditions = {
        name: {"actions": [["answer", str(x)] for x in values], "tools": ["bash:ls"] * len(values)}
        for name, values in (draws | drawn).items()
    }
    step = {"task": task, "step": 3, "tokens": {"P": 10, "S": 20, "O": 60, "N": 10}}
    step |= {"tool": "bash:ls", "answered_tool": None, "outcome": "solved"}
    step |= {
        "harness_in_newest": False,
        "harness_tokens_in_old": 20,
        "only_in_old": [],
        "conditions": conditions,
    }
    return step | (more or {})


def estimates(*steps, **options):
    return {k: v["estimate"] for k, v in estimate(list(steps), **options)["estimates"].items()}


def test_memory_by_hand():
    tokens = {"P": 10, "S": 20, "O": 160, "N": 10}
    values = estimates(make_step("a"), make_step("b", more={"tokens": tokens}))
    assert values["pi_old"] == pytest.approx(220 / 300)
    assert values["pi_old_without_harness"] == pytest.approx(180 / 300)


def test_what_is_undefined():
    # Full never repeats an action, and nor does Kv.
    result = estimate([make_step(t, full="ab", kv="cd") for t in "xy"])["estimates"]
    assert result["overlap_kv"] == {"estimate": None, "interval": None}
    assert estimate([make_step("a")])["estimates"]["distance_kv"]["interval"] is None
    assert estimate([])["steps"] == 0


def test_bootstrap_covers_the_truth_when_steps_are_dependent():
    """The interval over trajectories has its nominal coverage, although the steps of a
    trajectory have almost the same distance."""
    random = np.random.default_rng(0)
    covered = 0
    for repetition in range(200):
        steps = []
        for task in range(40):
            p = random.beta(0.5, 0.5)  # E[p^2] = 0.375
            for _ in range(random.integers(3, 8)):
                kv = np.where(random.random(4) < p, "b", "a")
                steps.append(make_step(str(task), full="aaaa", kv=kv))
        result = estimate(steps, resamples=400, seed=repetition)
        low, high = result["estimates"]["distance_kv"]["interval"]
        covered += low <= 0.375 <= high
    assert 0.88 <= covered / 200 <= 0.99


def test_report(tmp_path):
    run = tmp_path / "run"
    (run / "a").mkdir(parents=True)
    (run / "a" / "outcome.json").write_text('{"success": true, "status": "resolved"}')
    results = tmp_path / "results"
    steps = [make_step(t, kv="bb", more={"tool": f"bash:{t}"}) for t in "ab"]
    steps.append(make_step("a", more={"step": 0}))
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
    assert report["main"]["estimates"]["distance_kv"]["estimate"] == 1
    assert set(report["breakdowns"]["tool"]) == {"bash:a", "bash:b"}
    assert set(report["breakdowns"]["outcome"]) == {"solved", "unknown"}
    assert "the known tasks were not measured" in report["warnings"]
    json.dumps(report, allow_nan=False)
    write_table(report, tmp_path / "report.csv")
    with (tmp_path / "report.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    kv = [r for r in rows if r["group"] == "main" and r["quantity"] == "distance_kv"]
    assert len(kv) == 1 and float(kv[0]["estimate"]) == 1


def test_same_tool_with_other_arguments():
    step = make_step("a", kv="bb", text="cc")
    step["conditions"]["text"]["tools"] = ["bash:cat"] * 2
    values = estimates(step)
    assert (values["distance_kv"], values["tool_distance_kv"]) == (1, 0)
    assert (values["distance_text"], values["tool_distance_text"]) == (1, 1)


def test_distance_by_hand():
    assert matches(list("aab"), list("aab")) == pytest.approx(1 / 3)
    assert matches(list("aab"), list("bba")) == pytest.approx(5 / 6 - 1 / 6)

    values = estimates(make_step("a", full="aa", kv="aa", text="bb", new="ab"))
    assert values["self_full"] == 1
    assert (values["distance_kv"], values["overlap_kv"]) == (0, 1)
    assert (values["distance_text"], values["overlap_text"]) == (1, 0)
    # The estimate has no bias, but it is rough for two draws. The true distance is 0.25.
    assert (values["distance_new"], values["overlap_new"]) == (0, 1)


def test_restore_error_by_hand():
    values = estimates(make_step("a", full="aaa", text="abb", kv="aab"))
    # Each repeats an action in 1 of 3 pairs, and 2 of the 6 pairs between them are equal.
    assert values["nu_distance"] == pytest.approx(1 / 3 - 2 / 6)
    assert values["tool_nu_distance"] == 0


def test_distances_from_many_draws():
    """Kv has the distribution of Full, and Text has another one."""
    random = np.random.default_rng(0)
    steps = []
    for i in range(600):
        full, kv = (random.choice(list("abc"), 16, p=[0.5, 0.3, 0.2]) for _ in range(2))
        text = random.choice(list("abd"), 16, p=[0.2, 0.3, 0.5])
        steps.append(make_step(str(i), full=full, kv=kv, text=text))
    values = estimates(*steps, resamples=300)
    assert values["distance_kv"] == pytest.approx(0, abs=0.01)
    assert values["overlap_kv"] == pytest.approx(1, abs=0.03)
    # Half of 0.3^2 + 0.2^2 + 0.5^2
    assert values["distance_text"] == pytest.approx(0.19, abs=0.02)
    assert values["nu_distance"] == pytest.approx(0.19, abs=0.02)


def test_depth_and_rolling_by_hand():
    more = {"restored": {"1": 10, "11": 50, "full": 60}}
    draws = {"kv": "bb", "depth_1": "bb", "depth_11": "aa", "rolling_12": "bb", "rolling_1": "aa"}
    values = estimates(make_step("a", **draws, more=more))
    assert (values["distance_depth_1"], values["distance_depth_11"]) == (1, 0)
    assert (values["restored_1"], values["restored_11"]) == (10, 50)
    assert values["loss_distance_rolling_12"] == 1  # against depth 11
    assert values["loss_distance_rolling_1"] == -1  # against Kv


def test_bins():
    assert [_bin(x, (0, 5, 10)) for x in (0, 4, 5, 10, 99)] == ["0-4", "0-4", "5-9", "10+", "10+"]


def test_parts_by_hand():
    draws = {"full": "aa", "kv": "aa", "text": "bb", "new": "cc", "text_contiguous": "aa"}
    values = estimates(make_step("a", **draws))
    # The cache brings the action to that of Full, and the text alone does not.
    assert [values[f"part_{x}"] for x in ("text", "cache", "responses")] == [0, 1, 0]
    assert values["nu_distance"] == 1 and values["distance_full_again"] == 0
    assert (values["control_distance"], values["position_distance"]) == (1, -1)
    assert values["tool_part_cache"] == 0


def test_warnings():
    def result(**draws):
        return estimate([make_step(t, **draws) for t in "abc"], 100)

    right = {"new": 0.0, "text": 0.0, "kv": 0.0, "full": 0.9}
    expected = {"new": False, "text": False, "kv": False, "full": True}
    answers = {"raw": {"draws": 10, "right": right, "expected": expected}}
    good = result(full="aaaa")
    assert warnings(good, {"answers": answers}) == []
    right["kv"] = 0.5
    (found,) = warnings(good, {"answers": answers})
    assert "known raw: kv" in found
    right["full"] = 0.1
    (found,) = warnings(good, {"answers": answers})
    assert "Full is right in only" in found
    bad = result(full="aaaa", full_again="bbbb", random_control="aaaa")
    found = warnings(bad, {"answers": {}})
    assert [w.split()[-1] for w in found] == ["(distance_full_again)", "(control_distance)"]
    unique = result(full="abcd")
    assert "(self_full)" in warnings(unique, {"answers": {}})[0]
