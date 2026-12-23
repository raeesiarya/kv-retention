import json

import pytest

from kv_retention import times


@pytest.fixture
def run(tmp_path):
    """Create a run of 5 tasks whose server and measurement both failed once.

    Args:
        tmp_path: A directory for this test.

    Returns:
        The directory of the run.
    """
    (tmp_path / "logs").mkdir()
    (tmp_path / "config.json").write_text(json.dumps({"tasks": 5}))
    for name, seconds, done in (
        ("start-akv-m", 60, False),
        ("start-akv-m", 600, True),
        ("measure-swebench-m", 1200, False),
        ("measure-swebench-m", 2400, True),
    ):
        times.add_time(tmp_path / "logs", name, 1000, 1000 + seconds, done)
    return tmp_path


def test_estimate(run):
    """Multiply only what depends on the tasks, and leave the failed start out.

    Args:
        run: Directory of a run.
    """
    entries = times.load_times(run)
    assert times.total_times(entries) == {"start-akv-m": 660, "measure-swebench-m": 3600}
    estimated = times.estimate_times(entries, 5)
    assert estimated == {"start-akv-m": 600, "measure-swebench-m": 18000}


def test_command(run, capsys):
    """Print the costs, and an estimate for more tasks.

    Args:
        run: Directory of a run.
        capsys: Captures what is printed.
    """
    times.main([str(run), "--price", "2", "--tasks", "25"])
    lines = capsys.readouterr().out.splitlines()
    totals = [line.split() for line in lines if line.startswith("  total")]
    assert totals == [["total", "1h", "11m", "$", "2.37"], ["total", "5h", "10m", "$", "10.33"]]
    times.main([str(run)])
    assert "$" not in capsys.readouterr().out


def test_a_run_without_times(run, tmp_path):
    """Refuse a run that has no times, and an estimate without a number of tasks.

    Args:
        run: Directory of a run.
        tmp_path: A directory for this test.
    """
    with pytest.raises(SystemExit):
        times.main([str(tmp_path / "unknown")])
    (run / "config.json").write_text(json.dumps({"tasks": 0}))
    with pytest.raises(SystemExit):
        times.main([str(run), "--tasks", "25"])
