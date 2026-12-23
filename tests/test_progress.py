import re

from kv_retention.progress import Status, bar, duration, last_line, read_log


def test_duration():
    """Write the two largest units."""
    assert [duration(s) for s in (4.4, 200, 3900)] == ["4s", "3m 20s", "1h 05m"]


def test_a_log_with_a_bar(tmp_path):
    """Keep only the last state of a bar, and skip what an earlier start wrote.

    Args:
        tmp_path: A directory for this test.
    """
    log = tmp_path / "log"
    assert last_line(log) == ""
    old = b"\x1b[32mold\x1b[0m\r\n"
    log.write_bytes(old)
    assert last_line(log, len(old)) == ""
    log.write_bytes(old + b"\r 10%|#  \r 50%|## \nend\n\n")
    assert read_log(log) == "old\n 50%|## \nend\n\n"
    assert last_line(log, len(old)) == "end"
    log.write_bytes(old + b"\r 10%|#  \r 50%|## \r")
    assert last_line(log) == "50%|##"


def test_status(tmp_path, capsys):
    """Show the last line of the log, or a bar once the tasks can be counted.

    Args:
        tmp_path: A directory for this test.
        capsys: Captures what is printed.
    """
    log = tmp_path / "log"
    log.write_text("from an earlier start\n")
    status = Status("start-akv", log)
    log.write_text("from an earlier start\nloading weights\n")
    status.update()
    status.close()
    shown = capsys.readouterr().err
    assert re.search(r"start-akv 00:00, loading weights", shown) and "earlier" not in shown
    counts = iter([(None, "0 model calls"), (2, "9 model calls"), (3, "12 model calls")])
    status = Status("record", log, 4, lambda: next(counts))
    status.interval = 0
    for _ in range(3):
        status.update()
    # The two tasks from an earlier start are not part of the speed.
    assert status.bar.initial == 2
    status.close()
    shown = capsys.readouterr().err
    assert "record 00:00, 0 model calls" in shown
    assert re.search(r"record:  75%\|.*\| 3/4 \[.*, 12 model calls\]", shown)


def test_bar(capsys):
    """Go through an iterable, and show how much is done.

    Args:
        capsys: Captures what is printed.
    """
    assert list(bar(range(3), desc="reading")) == [0, 1, 2]
    assert "3/3" in capsys.readouterr().err
