"""Where things are. The project runs from a clone of the repository."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIGS = ROOT / "configs" / "models"
THIRD_PARTY = ROOT / "third_party"
DATA = ROOT / "data"  # downloads and installations
RESULTS = ROOT / "results"  # everything that the runs write
