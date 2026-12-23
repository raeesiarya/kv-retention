"""The benchmarks. A file in this directory with a subclass of Benchmark adds one."""

import importlib
import pkgutil
from functools import cache

from kv_retention.benchmarks.base import Benchmark


@cache
def benchmarks() -> dict[str, Benchmark]:
    """All benchmarks of this directory, by name."""
    for module in pkgutil.iter_modules(__path__):
        importlib.import_module(f"{__name__}.{module.name}")
    found = [b() for b in Benchmark.__subclasses__() if b.__module__.startswith(__name__)]
    return {b.name: b for b in sorted(found, key=lambda b: b.name)}
