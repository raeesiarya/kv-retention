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


def add_latency(root, name, cached=0):
    """Write three timed steps of a benchmark and model, with prompts of 10 to 30 thousand tokens.

    Args:
        root: Directory of the run, from `make_run`.
        name: The benchmark and the model, as in the name of their directory.
        cached: The tokens that one request found in the cache.
    """
    out = root / "latency" / name
    cache = {"full": 100_000, "sliding": 100_000, "window": 100}
    config = {"run": f"../../trajectories/{name}", "cache_bytes": cache}
    (out / "t").mkdir(parents=True)
    (out / "config.json").write_text(json.dumps(config))
    for index, old in enumerate((4000, 14000, 24000)):
        tokens = {"P": 1000, "S": 4000, "O": old, "N": 1000}
        full = sum(tokens.values())
        exact = {"prompt_tokens": full, "seconds": [full / 2000, full / 1000, 99]}
        prefill = {"prompt_tokens": 6000, "seconds": [2.0, 1.0, 3.0], "cached_tokens": [0, 0, 0]}
        exact["cached_tokens"] = [0, cached if index else 0, 0]
        step = {"task": "t", "step": index, "tokens": tokens}
        step["cases"] = {"exact": exact, "prefill": prefill}
        (out / "t" / f"{index:04d}.json").write_text(json.dumps(step))


def test_summary_of_the_timed_restores(tmp_path, capsys):
    """Add the times, the tokens read and the size of the cache for what was timed.

    Args:
        tmp_path: A directory for this test.
        capsys: Captures what is printed.
    """
    run = make_run(tmp_path, ["gpt-oss-20b", "other"])
    summary.main([str(run)])
    assert "Restoring a cache" not in capsys.readouterr().out
    assert not (run / "summary/latency.csv").exists()
    add_latency(run, "swebench-gpt-oss-20b")
    add_latency(run, "browsecomp-other", cached=5000)
    summary.main([str(run)])
    out = capsys.readouterr().out
    # Medians: 20000 and 6000 tokens, 20 and 2 seconds, and 2.01 and 0.61 GB of cache.
    row = "| swebench | gpt-oss-20b | 3 | 20000 | 6000 | 20.00 | 2.00 | 2.01 | 0.61 |"
    assert row in out and "The cache was not empty" in out
    assert "- browsecomp, other: 2 timed requests" in out
    assert "- swebench, gpt-oss-20b: 2 timed" not in out
    with (run / "summary/latency.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 * 3 * 2
    assert rows[0] | {"case": "exact", "O": "4000", "seconds": "10.0"} == rows[0]
    assert (run / "summary/latency.pdf").stat().st_size > 1000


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
