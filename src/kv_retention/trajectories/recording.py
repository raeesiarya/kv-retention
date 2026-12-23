"""What a directory of trajectories was recorded with, in its file recording.json.

The measurement reads it, so nothing depends on the name of the directory.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from kv_retention.benchmarks import benchmarks
from kv_retention.models import Model, load_settings
from kv_retention.trajectories.store import write_json

NAME = "recording.json"


@dataclass(frozen=True)
class Recording:
    """The benchmark and the model of a directory of trajectories."""

    benchmark: str
    label: str  # of the model
    model: str  # its name on Hugging Face
    format: str

    def settings(self) -> Model:
        """Return the settings of the model.

        Returns:
            The settings, from the files of the model.
        """
        return load_settings(self.model, self.format)

    @property
    def answers(self):
        """How the benchmark normalizes an answer, see `Benchmark.answers`.

        Returns:
            The function, or None if the agent has to call a tool in every output.
        """
        return benchmarks()[self.benchmark].answers


def write_recording(run: Path, recording: Recording) -> None:
    """Write recording.json. More trajectories of the same kind can be added later.

    Args:
        run: Directory of the trajectories.
        recording: The benchmark and the model.

    Raises:
        ValueError: If the directory was recorded with something else.
    """
    run.mkdir(parents=True, exist_ok=True)
    if (run / NAME).exists() and read_recording(run) != recording:
        raise ValueError(f"{run} was recorded with {read_recording(run)}")
    write_json(run / NAME, asdict(recording))


def read_recording(run: Path) -> Recording:
    """Read recording.json.

    Args:
        run: Directory of the trajectories.

    Returns:
        The benchmark and the model.

    Raises:
        FileNotFoundError: If the directory has no such file.
    """
    path = run / NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing, so the benchmark and model are not known")
    return Recording(**json.loads(path.read_text(encoding="utf-8")))
