import pytest

from kv_retention import cli, doctor


def test_doctor(monkeypatch, capsys):
    """Report what is missing for the chosen steps, and nothing else.

    Args:
        monkeypatch: Replaces attributes for this test.
        capsys: Captures what is printed.
    """
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["doctor", "--steps", "record", "--benchmarks", "swebench"])
    out = capsys.readouterr().out
    assert stopped.value.code == 1
    assert "MISSING  Docker" in out and "MISSING  NVIDIA GPU" in out
    assert "Java" not in out and "cargo" not in out
    assert doctor.requirements(["report"], []) == ["uv"]
    assert doctor.requirements(["latency"], []) == doctor.requirements(["measure"], [])
    assert doctor.java_version("javac 21.0.2") == 21
    assert doctor.java_version("javac 1.8.0_351") == 8


@pytest.mark.parametrize(("release", "missing"), [("13.0", False), ("12.8", True), (None, True)])
def test_cuda_toolkit(monkeypatch, tmp_path, release, missing):
    """Accept a toolkit of CUDA 13 only.

    Args:
        monkeypatch: Replaces attributes for this test.
        tmp_path: A directory for this test.
        release: The version that nvcc prints, or None without nvcc.
        missing: Whether the check reports a problem.
    """
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    if release:
        (tmp_path / "bin").mkdir()
        nvcc = tmp_path / "bin" / "nvcc"
        nvcc.write_text(f"#!/bin/sh\necho 'Cuda compilation tools, release {release}, V1'\n")
        nvcc.chmod(0o755)
    assert bool(doctor.CHECKS["cuda"]().problem) is missing
