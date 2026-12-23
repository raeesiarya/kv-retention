import importlib

import pytest

SUBPACKAGES = [
    "models",
    "benchmarks",
    "trajectories",
    "cache",
    "actions",
    "measure",
    "calibration",
    "serving",
    "analysis",
]


def test_package_imports():
    """Import the package, which has a version."""
    assert importlib.import_module("kv_retention").__version__


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name):
    """Import every directory of the package.

    Args:
        name: The name of the directory.
    """
    importlib.import_module(f"kv_retention.{name}")
