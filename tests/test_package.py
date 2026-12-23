import importlib

import pytest

SUBPACKAGES = [
    "models",
    "benchmarks",
    "trajectories",
    "cache",
    "generation",
    "actions",
    "measure",
    "calibration",
    "serving",
    "analysis",
]


def test_package_imports():
    assert importlib.import_module("kv_retention").__version__


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name):
    importlib.import_module(f"kv_retention.{name}")
