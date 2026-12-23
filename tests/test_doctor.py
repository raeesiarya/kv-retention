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
    assert doctor.java_version('openjdk version "21.0.2" 2024-01-16') == 21
    assert doctor.java_version('java version "1.8.0_351"') == 8
