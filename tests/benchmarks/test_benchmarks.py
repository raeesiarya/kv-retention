"""Every benchmark. A new one with a mistake fails here."""

from kv_retention import doctor
from kv_retention.benchmarks import benchmarks


def test_every_benchmark():
    """Check the name and the requirements of every benchmark."""
    assert set(benchmarks()) >= {"swebench", "browsecomp"}
    for name, benchmark in benchmarks().items():
        assert benchmark.name == name and name.isidentifier()
        for requirement in (*benchmark.requirements, *benchmark.evaluation_requirements):
            assert requirement in doctor.CHECKS or requirement.startswith("submodule:")
    assert benchmarks()["swebench"].answers is None
    assert benchmarks()["browsecomp"].answers("Exact Answer: The X.") == "x"
