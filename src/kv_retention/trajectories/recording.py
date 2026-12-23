"""What a directory of trajectories was recorded with, in its file recording.json. The
measurement reads it, so nothing depends on the name of the directory."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from kv_retention.benchmarks import benchmarks
from kv_retention.models import Model, load_settings
from kv_retention.trajectories.store import write_json

NAME = "recording.json"


@dataclass(frozen=True)
class Recording:
    benchmark: str
    label: str  # of the model
    model: str  # its name on Hugging Face
    format: str

    def settings(self) -> Model:
        return load_settings(self.model, self.format)

    @property
    def answers(self):
        return benchmarks()[self.benchmark].answers


def write_recording(run: Path, recording: Recording) -> None:
    run.mkdir(parents=True, exist_ok=True)
    if (run / NAME).exists() and read_recording(run) != recording:
        raise ValueError(f"{run} was recorded with {read_recording(run)}")
    write_json(run / NAME, asdict(recording))


def read_recording(run: Path) -> Recording:
    path = run / NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing, so the benchmark and model are not known")
    return Recording(**json.loads(path.read_text(encoding="utf-8")))
