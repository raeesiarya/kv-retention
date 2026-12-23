from kv_retention.models import find_config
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
