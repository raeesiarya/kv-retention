"""The models, benchmarks and chat formats that can be used."""

import argparse

from kv_retention.benchmarks import benchmarks
from kv_retention.models import model_configs
from kv_retention.models.formats import FORMATS


def main(arguments: list[str] | None = None) -> None:
    argparse.ArgumentParser(prog="kv-retention list", description=__doc__).parse_args(arguments)
    print("Models (configs/models)")
    for label, config in model_configs().items():
        print(f"  {label:30} {config.name:36} {config.format}")
    print("\nBenchmarks (src/kv_retention/benchmarks)")
    for name, benchmark in benchmarks().items():
        print(f"  {name:30} {benchmark.description}")
    print("\nChat formats (src/kv_retention/models/formats.py)")
    print(f"  {', '.join(FORMATS)}")
