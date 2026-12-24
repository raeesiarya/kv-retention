import os
import shutil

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
    assert command[-2:] == ["--tp-size", "2"]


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
