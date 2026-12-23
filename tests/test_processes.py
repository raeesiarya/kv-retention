import subprocess
import sys
import time

import pytest

from kv_retention import processes


def test_programs_at_the_same_time(tmp_path):
    """Run programs in parallel, and stop all of them if one fails.

    Args:
        tmp_path: A directory for this test.
    """
    runner = processes.Runner(tmp_path, poll=0.05)
    sleep = [sys.executable, "-c", "import time; time.sleep(1)"]
    started = time.time()
    runner.run_all({f"p{i}": sleep for i in range(4)})
    assert time.time() - started < 3
    slow = [sys.executable, "-c", "import time; time.sleep(60)"]
    with pytest.raises(processes.RunError, match=r"bad failed(.|\n)*wrong"):
        runner.run_all({"slow": slow, "bad": [sys.executable, "-c", "raise SystemExit('wrong')"]})
    assert time.time() - started < 30


def test_stop_reaches_the_children(tmp_path):
    """The servers start processes of their own, which hold the memory of the GPU.

    Args:
        tmp_path: A directory for this test.
    """
    child = tmp_path / "child"
    command = ["bash", "-c", f"sleep 100 & echo $! > {child}; wait"]
    process = processes._start(command, tmp_path / "log", tmp_path)
    while not (child.exists() and child.read_text().strip()):
        time.sleep(0.01)
    processes._stop(process)
    time.sleep(0.2)
    state = subprocess.run(
        ["ps", "-o", "stat=", "-p", child.read_text().strip()], capture_output=True, text=True
    ).stdout.strip()
    assert state == "" or state.startswith("Z")
