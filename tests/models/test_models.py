"""Every file in configs/models. A new one with a mistake fails here."""

import os

import pytest

from kv_retention import models
from kv_retention.models import (
    ConfigError,
    find_config,
    load_settings,
    model_configs,
    read_config,
)
from kv_retention.models.formats import FormatError
from tests.formats import (
    GPT_OSS,
    HARMONY_FORMAT,
    QWEN,
    QWEN3,
    QWEN3_FORMAT,
    QWEN_FORMAT,
    TONGYI,
    TONGYI_FORMAT,
    settings_of,
)


def settings(name: str):
    """Read the settings of a model, or skip the test if they cannot be downloaded.

    On the server of the continuous integration this is an error.

    Args:
        name: The name or label of the model.

    Returns:
        The settings.
    """
    try:
        return settings_of(name)
    except OSError as error:
        if os.environ.get("CI"):
            raise
        pytest.skip(f"{name} is not available: {error}")


@pytest.mark.parametrize("label", model_configs())
def test_every_model_has_the_format_of_its_file(label):
    """Read every model of the repository.

    Args:
        label: The label of the model.
    """
    model = settings(label)
    assert model.stop_ids and model.default_sampling["temperature"] > 0
    assert find_config(label) == find_config(model_configs()[label].name.lower())


@pytest.mark.parametrize(
    ("name", "chat_format", "stop_ids", "sampling"),
    [
        (
            QWEN,
            QWEN_FORMAT,
            (151645, 151643),
            {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05},
        ),
        (
            QWEN3,
            QWEN3_FORMAT,
            (151645, 151643),
            {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
        ),
        (
            TONGYI,
            TONGYI_FORMAT,
            (151645,),
            {"temperature": 0.85, "top_p": 0.95, "presence_penalty": 1.1},
        ),
        (GPT_OSS, HARMONY_FORMAT, (200002, 199999, 200012), {}),
    ],
)
def test_what_is_read_from_the_model(name, chat_format, stop_ids, sampling):
    """Compare what is read with values written down by hand.

    Args:
        name: The name of the model.
        chat_format: Its chat format.
        stop_ids: The tokens that end an output.
        sampling: Its sampling settings.
    """
    model = settings(name)
    assert model.chat_format == chat_format
    assert model.stop_ids == stop_ids
    assert model.generation_config == sampling


def test_a_wrong_format_is_noticed():
    """Refuse formats that the tokenizer or the template does not have."""
    settings(QWEN3)
    for chat_format in ("hermes", "harmony"):
        with pytest.raises(FormatError):
            load_settings(QWEN3, chat_format)


def test_a_missing_generation_config(tmp_path, monkeypatch):
    """Read config.json instead, but only if the model has no other file.

    Args:
        tmp_path: A directory for this test.
        monkeypatch: Replaces attributes for this test.
    """
    errors = pytest.importorskip("huggingface_hub.errors")
    (tmp_path / "config.json").write_text('{"eos_token_id": 7, "temperature": 3}')
    assert models._generation_config(str(tmp_path)) == {"eos_token_id": 7}
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": [7, 8]}')
    assert models._generation_config(str(tmp_path)) == {"eos_token_id": [7, 8]}

    # Without a connection it is not known whether the model has one.
    def offline(*_):
        """Fail as a download without a connection.

        Args:
            *_: The model and the file.

        Raises:
            LocalEntryNotFoundError: Always.
        """
        raise errors.LocalEntryNotFoundError("offline")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", offline)
    with pytest.raises(errors.LocalEntryNotFoundError):
        models._generation_config("a/b")


def test_a_file_outside_of_the_repository(tmp_path):
    """Use a model file from any directory.

    Args:
        tmp_path: A directory for this test.
    """
    path = tmp_path / "mine.yaml"
    path.write_text("name: a/b\nformat: hermes\nvllm_options: [--max-num-seqs, 4]\n")
    config = find_config(str(path))
    assert (config.label, config.vllm_options) == ("mine", ("--max-num-seqs", "4"))
    assert config.argument == str(path)
    assert find_config("gpt-oss-20b").argument == "gpt-oss-20b"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("format: hermes", "name is missing"),
        ("name: a/b\nformat: other", "format is none of hermes"),
        ("name: a/b\nformat: hermes\nvllm: []", "unknown keys: vllm"),
        ("name: a/b\nformat: hermes\nvllm_options: --x", "not a list"),
        ("name: a/b\nformat: hermes\nsampling: {temp: 1}", "sampling has other keys"),
        ("- a", "not a mapping"),
    ],
)
def test_mistakes_in_a_file(tmp_path, text, message):
    """Say what is wrong with a model file.

    Args:
        tmp_path: A directory for this test.
        text: The content of the file.
        message: A part of the error.
    """
    (tmp_path / "m.yaml").write_text(text)
    with pytest.raises(ConfigError, match=message):
        read_config(tmp_path / "m.yaml")
    with pytest.raises(ConfigError, match="configs/models"):
        find_config("unknown")
