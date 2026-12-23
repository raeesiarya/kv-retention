import csv
import json

from kv_retention.analysis.report import _bin, load_steps, make_report, warnings, write_table
from kv_retention.measure.estimators import estimate
from tests.measured import make_step


def test_report(tmp_path):
    """Read measured steps from files, and write the report and its table.

    Args:
        tmp_path: A directory for this test.
    """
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


def test_bins():
    """Name the bins at their edges, and the last one without an end."""
    assert [_bin(x, (0, 5, 10)) for x in (0, 4, 5, 10, 99)] == ["0-4", "0-4", "5-9", "10+", "10+"]


def test_warnings():
    """Warn about each known kind of deviation, and about nothing else."""

    def result(**draws):
        """Estimate three equal steps of different tasks.

        Args:
            **draws: The draws of the conditions, see `make_step`.

        Returns:
            The estimates.
        """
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
