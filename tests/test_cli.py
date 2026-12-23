"""The command `kv-retention`, without a GPU."""

import importlib
import json
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

from kv_retention import cli, doctor
from kv_retention.models import find_config
from kv_retention.processes import own_command
from kv_retention.serving.serve import akv_command, vllm_command
from kv_retention.trajectories.recording import Recording, read_recording, write_recording
from kv_retention.trajectories.store import load_trajectory

from .trajectories.conftest import GPT_OSS, FakeVLLM, tokenizers  # noqa: F401


@pytest.mark.parametrize("name", cli.COMMANDS)
def test_every_command_has_help(name, capsys):
    if name == "replay":
        pytest.importorskip("torch")
    assert callable(importlib.import_module(f"kv_retention.{cli.COMMANDS[name][0]}").main)
    with pytest.raises(SystemExit) as stopped:
        cli.main([name, "--help"])
    assert stopped.value.code == 0
    assert f"usage: kv-retention {name}" in capsys.readouterr().out


def test_usage_and_unknown_commands(capsys):
    cli.main([])
    assert "doctor" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="unknown command: x"):
        cli.main(["x"])
    cli.main(["list"])
    assert "openai/gpt-oss-20b" in capsys.readouterr().out


def test_most_commands_need_no_torch():
    """Reports and figures are made on machines without a GPU."""
    modules = [f"kv_retention.{m}" for name, (m, _) in cli.COMMANDS.items() if name != "replay"]
    code = f"import sys, {', '.join(modules)}; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_server_commands(tmp_path):
    model = find_config("gpt-oss-20b")
    command = vllm_command(model, 1234, 4096, "9.9", ["--seed", "1"])
    assert command[:6] == ["uvx", "--from", "vllm==9.9", "vllm", "serve", GPT_OSS]
    assert "--port 1234 --max-model-len 4096" in " ".join(command)
    assert "--reasoning-parser openai_gptoss --seed 1" in " ".join(command)
    command = akv_command(model, 1234, 4096, tmp_path, ["--tp-size", "2"])
    assert f"--model-path {GPT_OSS} --port 1234 --context-length 4096" in " ".join(command)
    assert command[-2:] == ["--tp-size", "2"]


def test_doctor(monkeypatch, capsys):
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


def test_recording_is_not_mixed(tmp_path):
    recording = Recording("swebench", "m", "a/m", "hermes")
    write_recording(tmp_path, recording)
    write_recording(tmp_path, recording)
    assert read_recording(tmp_path) == recording
    with pytest.raises(ValueError, match="was recorded with"):
        write_recording(tmp_path, Recording("browsecomp", "m", "a/m", "hermes"))
    with pytest.raises(FileNotFoundError, match="recording.json is missing"):
        read_recording(tmp_path / "other")


def test_the_proxy_as_a_program(tokenizers, tmp_path):  # noqa: F811
    fake = FakeVLLM(tokenizers[GPT_OSS])
    fake.script = [{"content": "Hello."}]
    (tmp_path / "tasks.jsonl").write_text(json.dumps({"id": "t-1", "text": "Fix it."}))
    with socket.socket() as connection:
        connection.bind(("127.0.0.1", 0))
        port = connection.getsockname()[1]
    out = tmp_path / "run"
    options = ["--model", "gpt-oss-20b", "--benchmark", "swebench", "--out", out, "--port", port]
    options += ["--tasks", tmp_path / "tasks.jsonl", "--server", fake.url]
    process = subprocess.Popen(own_command("proxy", *options))
    try:
        body = {"model": GPT_OSS, "messages": [{"role": "user", "content": "Fix it."}]}
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode()
        )
        for attempt in range(300):
            try:
                urllib.request.urlopen(request).read()
                break
            except urllib.error.URLError:
                assert process.poll() is None and attempt < 299
                time.sleep(0.1)
    finally:
        process.terminate()
        process.wait()
        fake.http.shutdown()
        fake.http.server_close()
    assert read_recording(out) == Recording("swebench", "gpt-oss-20b", GPT_OSS, "harmony")
    (call,) = load_trajectory(out / "t-1").calls
    assert call.error is None and len(call.source) == len(call.prompt_ids)
