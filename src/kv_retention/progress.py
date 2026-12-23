"""Progress bars, and the line that shows what a running program does."""

import re
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path

from tqdm import tqdm

# The colors and cursor movements of a terminal
ESCAPES = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
PLAIN = "{desc} {elapsed}{postfix}"
WITH_BAR = "{l_bar}{bar}{r_bar}"

# Returns how many tasks are done, or None if that is unknown, and a text about them
Count = Callable[[], tuple[int | None, str]]


def bar(iterable=None, **options) -> tqdm:
    """Create a progress bar that also works in a log file.

    Args:
        iterable: What to go through. None if the bar is updated by hand.
        **options: More options of tqdm, such as `desc`, `total` and `unit`.

    Returns:
        The bar, which can be used like the iterable.
    """
    terminal = sys.stderr.isatty()
    defaults = {"mininterval": 0.2 if terminal else 2, "miniters": 1, "dynamic_ncols": terminal}
    return tqdm(iterable, **defaults | options)


def duration(seconds: float) -> str:
    """Write a duration for people.

    Args:
        seconds: The duration.

    Returns:
        Its two largest units, such as "1h 05m" or "3m 20s".
    """
    minutes, rest = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m {rest:02d}s" if minutes else f"{rest}s"


def read_log(log: Path) -> str:
    """Read a log file as a terminal would show it.

    A progress bar writes over its own line, and only its last state is kept.

    Args:
        log: The file.

    Returns:
        The text.
    """
    # Not read_text, which turns the carriage returns of the bars into line breaks.
    text = ESCAPES.sub("", log.read_bytes().decode(errors="replace"))
    return "\n".join(line.rstrip("\r").rsplit("\r", 1)[-1] for line in text.split("\n"))


def last_line(log: Path, start: int = 0) -> str:
    """Read what a program wrote last, which can be a progress bar of its own.

    Args:
        log: Its log file, which does not have to exist.
        start: The number of bytes to skip, which are from an earlier start.

    Returns:
        The last line that is not empty. Empty if there is none.
    """
    if not log.exists():
        return ""
    with log.open("rb") as stream:
        stream.seek(max(start, log.stat().st_size - 4096))
        text = ESCAPES.sub("", stream.read().decode(errors="replace"))
    lines = [line.strip() for line in re.split(r"[\r\n]", text)]
    return next((line for line in reversed(lines) if line), "")


class Status:
    """One line about running programs, which is written over until they are done.

    It is a bar with the time that is left if the finished tasks can be counted. Otherwise it is
    the time so far and the last line of the log, which has the bar of the program itself.
    """

    def __init__(
        self, name: str, log: Path, total: int | None = None, count: Count | None = None
    ) -> None:
        """Show the line. This has to happen before the program starts.

        Args:
            name: What runs.
            log: The log file whose last line is shown.
            total: The number of tasks, if it is known.
            count: Counts the finished tasks.
        """
        self.name, self.log, self.count = name, log, count
        self.start = log.stat().st_size if log.exists() else 0
        self.terminal = sys.stderr.isatty()
        # In a file, every state stays, so there are fewer of them.
        self.interval = 1 if self.terminal else 5
        self.shown = 0.0
        self.counted = False
        self.bar = tqdm(
            total=total,
            desc=name,
            unit="task",
            leave=False,
            bar_format=PLAIN,
            dynamic_ncols=self.terminal,
        )

    def update(self) -> None:
        """Show the current state, unless the line is recent."""
        if time.monotonic() - self.shown < self.interval:
            return
        self.shown = time.monotonic()
        done, text = self.count() if self.count else (None, last_line(self.log, self.start))
        if done is None:
            self.bar.bar_format = PLAIN
        else:
            if not self.counted:
                # Tasks from an earlier start say nothing about the speed of this one.
                self.counted, self.bar.initial = True, done
            self.bar.bar_format, self.bar.n = WITH_BAR, done
        room = shutil.get_terminal_size((100, 24)).columns - len(self.name) - 12
        self.bar.set_postfix_str(text[: max(room, 0)], refresh=False)
        self.bar.refresh()

    def close(self) -> None:
        """Remove the line."""
        self.bar.close()
