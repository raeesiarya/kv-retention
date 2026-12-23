import csv
import json

import pytest

from kv_retention.analysis import summary
from kv_retention.trajectories.recording import Recording, write_recording


def value(estimate, spread=0.05):
    """Write an estimate as in a report.

    Args:
        estimate: The estimate.
        spread: Half the width of its interval.

    Returns:
        The estimate with its interval.
    """
    return {"estimate": estimate, "interval": [estimate - spread, estimate + spread]}


def make_run(root, models, benchmarks=("browsecomp", "swebench"), depths=(1, 2, 16)):
    """Write the reports of a run to a directory.

    Args:
        root: Directory of the run.
        models: The labels of the models.
        benchmarks: The names of the benchmarks.
        depths: The numbers of visible responses that were measured.

    Returns:
        Directory of the run.
    """
    for b, benchmark in enumerate(benchmarks):
        for m, model in enumerate(models):
            shift = 0.05 * m + 0.03 * b
            estimates = {
                "self_full": value(0.6),
                "distance_new": value(0.5 + shift),
                "part_text": value(0.3 + shift),
                "part_cache": value(-0.02),
                "part_responses": value(0.22),
                "distance_kv": value(0.22 + shift),
                "nu_distance": {"estimate": None, "interval": None},
            }
            estimates |= {f"distance_depth_{k}": value(0.2 / k + shift) for k in depths}
            main = {"steps": 100, "trajectories": 10, "estimates": estimates}
            run = root / "trajectories" / f"{benchmark}-{model}"
            write_recording(run, Recording(benchmark, model, f"x/{model}", "hermes"))
            out = root / "results" / run.name
            out.mkdir(parents=True)
            (out / "config.json").write_text(json.dumps({"run": f"../../trajectories/{run.name}"}))
            detail = {
                name: main | {"steps": steps, "estimates": {"nu_distance": value(nu)}}
                for name, steps, nu in (("elsewhere", 80, 0.01), ("only in old", 20, 0.15 + shift))
            }
            report = {"main": main, "warnings": ["look here"] if m else []}
            report["breakdowns"] = {"detail": detail}
            (out / "report.json").write_text(json.dumps(report))
    return root


def test_summary(tmp_path, capsys):
    """Write the tables and all figures of two models on two benchmarks.

    Args:
        tmp_path: A directory for this test.
        capsys: Captures what is printed.
    """
    run = make_run(tmp_path, ["gpt-oss-20b", "Qwen3-30B-A3B-Thinking-2507"])
    summary.main([str(run)])
    out = capsys.readouterr().out
    assert "| swebench | gpt-oss-20b | 100 | 0.600 [0.550, 0.650] |" in out
    assert "- browsecomp, Qwen3-30B-A3B-Thinking-2507: look here" in out
    assert "| swebench | gpt-oss-20b | only in old | 20 | 0.180 [0.130, 0.230] |" in out
    with (run / "summary/summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4 * 10
    assert {row["model"] for row in rows} == {"gpt-oss-20b", "Qwen3-30B-A3B-Thinking-2507"}
    for name in ("parts.pdf", "parts.png", "depth.pdf", "depth.png", "restore.pdf"):
        assert (run / "summary" / name).stat().st_size > 1000


def test_what_was_not_measured_is_left_out(tmp_path, capsys):
    """Write no figure of the depth if it was not measured.

    Args:
        tmp_path: A directory for this test.
        capsys: Captures what is printed.
    """
    run = make_run(tmp_path, ["m"], ["swebench"], depths=())
    summary.main([str(run)])
    assert (run / "summary/parts.png").exists() and not (run / "summary/depth.png").exists()


def test_more_models_than_colors(tmp_path, capsys):
    """Write no figures for too many models, and stop without any report.

    Args:
        tmp_path: A directory for this test.
        capsys: Captures what is printed.
    """
    run = make_run(tmp_path, [f"m{i}" for i in range(9)], ["swebench"])
    summary.main([str(run)])
    assert "No figures" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no reports yet"):
        summary.main([str(tmp_path / "other")])
