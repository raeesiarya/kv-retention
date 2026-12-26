import os
import shutil
import subprocess

import pytest

from kv_retention.models import find_config
from kv_retention.serving import serve
from kv_retention.serving.serve import akv_command, vllm_command
from tests.formats import GPT_OSS


def test_server_commands(tmp_path):
    """Put the options of the model and of the user into the commands.

    Args:
        tmp_path: A directory for this test.
    """
    model = find_config("gpt-oss-20b")
    command = vllm_command(model, 1234, 4096, "9.9", ["--seed", "1"])
    assert command[:6] == ["uvx", "--from", "vllm==9.9", "vllm", "serve", GPT_OSS]
    assert "--port 1234 --max-model-len 4096" in " ".join(command)
    assert "--reasoning-parser openai_gptoss --seed 1" in " ".join(command)
    command = akv_command(model, 1234, 4096, tmp_path, ["--tp-size", "2"])
    assert f"--model-path {GPT_OSS} --port 1234 --context-length 4096" in " ".join(command)
    assert command[-3:] == ["--disable-drop-aware-eviction", "--tp-size", "2"]


def test_akv_finds_the_programs_of_its_environment(tmp_path, monkeypatch):
    """Start AKV so that it finds ninja, which is only installed in its environment.

    Args:
        tmp_path: A directory for this test.
        monkeypatch: Replaces attributes for this test.
    """
    ninja = tmp_path.resolve() / "akv-environment" / "bin" / "ninja"
    ninja.parent.mkdir(parents=True)
    ninja.write_text("#!/bin/sh\n")
    ninja.chmod(0o755)
    started = []
    monkeypatch.setattr(serve, "install_akv", lambda environment: None)
    monkeypatch.setattr(os, "execvpe", lambda *arguments: started.append(arguments))
    serve.main(["akv", "gpt-oss-20b", "--data-dir", str(tmp_path)])
    ((program, _, variables),) = started
    assert program == str(ninja.with_name("python"))
    assert shutil.which("ninja", path=variables["PATH"]) == str(ninja)
    assert variables["PATH"].endswith(os.environ["PATH"])
    serve.main(["vllm", "gpt-oss-20b"])
    assert started[1][2] == dict(os.environ)


def test_akv_does_not_stop_on_its_count_of_pages(tmp_path, monkeypatch):
    """Tell SGLang to warn about its count of cache pages, unless the user said otherwise.

    Args:
        tmp_path: A directory for this test.
        monkeypatch: Replaces attributes for this test.
    """
    name = "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE"
    started = []
    monkeypatch.setattr(serve, "install_akv", lambda environment: None)
    monkeypatch.setattr(os, "execvpe", lambda *arguments: started.append(arguments[2]))
    monkeypatch.delenv(name, raising=False)
    serve.main(["akv", "gpt-oss-20b", "--data-dir", str(tmp_path)])
    monkeypatch.setenv(name, "true")
    serve.main(["akv", "gpt-oss-20b", "--data-dir", str(tmp_path)])
    assert [variables[name] for variables in started] == ["false", "true"]


def test_install_only(tmp_path, monkeypatch, capsys):
    """Install a server without starting it, and ask for a model otherwise.

    Args:
        tmp_path: A directory for this test.
        monkeypatch: Replaces attributes for this test.
        capsys: Captures what is printed.
    """
    installed, ran = [], []
    monkeypatch.setattr(serve, "install_akv", installed.append)
    monkeypatch.setattr(subprocess, "run", lambda command, **options: ran.append(command))
    monkeypatch.setattr(os, "execvpe", lambda *arguments: pytest.fail("a server was started"))
    serve.main(["akv", "--install", "--data-dir", str(tmp_path)])
    assert installed == [tmp_path.resolve() / "akv-environment"]
    serve.main(["vllm", "--install", "--vllm-version", "9.9"])
    assert ran == [["uvx", "--from", "vllm==9.9", "vllm", "--help"]]
    with pytest.raises(SystemExit):
        serve.main(["akv"])
    assert "a model is needed" in capsys.readouterr().err


def test_the_speed_patch_is_applied_once(tmp_path):
    """Apply the patch to the lines that it expects, again without effect, and remove it.

    Args:
        tmp_path: A directory for this test.
    """
    patch = serve.SPEED_PATCH.read_text()
    name = patch.split("+++ b/")[1].splitlines()[0]
    # Every hunk without the added lines is what the patch expects.
    hunks = [hunk.split("\n", 1)[1] for hunk in patch.split("\n@@ ")[1:]]
    lines = [line for hunk in hunks for line in hunk.splitlines()]
    before = "".join(f"{line[1:]}\n" for line in lines if not line.startswith("+"))
    after = "".join(f"{line[1:]}\n" for line in lines if not line.startswith("-"))
    file = tmp_path / name
    file.parent.mkdir(parents=True)
    file.write_text(before)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for _ in range(2):
        serve.patch_sglang(tmp_path)
        assert file.read_text() == after != before
    for _ in range(2):
        serve.patch_sglang(tmp_path, undo=True)
        assert file.read_text() == before
    file.write_text("something else\n")
    with pytest.raises(RuntimeError, match="does not fit"):
        serve.patch_sglang(tmp_path)
