"""Every file in configs/models and every benchmark. A new one with a mistake fails here."""

import os

import pytest

from kv_retention import doctor, models
from kv_retention.benchmarks import benchmarks
from kv_retention.models import (
    ConfigError,
    find_config,
    load_settings,
    model_configs,
    read_config,
)
from kv_retention.models.formats import FORMATS, FormatError

from .trajectories.conftest import (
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
    try:
        return settings_of(name)
    except OSError as error:
        if os.environ.get("CI"):
            raise
        pytest.skip(f"{name} is not available: {error}")


@pytest.mark.parametrize("label", model_configs())
def test_every_model_has_the_format_of_its_file(label):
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
    model = settings(name)
    assert model.chat_format == chat_format
    assert model.stop_ids == stop_ids
    assert model.generation_config == sampling


def test_a_wrong_format_is_noticed():
    settings(QWEN3)
    for format in ("hermes", "harmony"):
        with pytest.raises(FormatError):
            load_settings(QWEN3, format)


def test_a_missing_generation_config(tmp_path, monkeypatch):
    errors = pytest.importorskip("huggingface_hub.errors")
    (tmp_path / "config.json").write_text('{"eos_token_id": 7, "temperature": 3}')
    assert models._generation_config(str(tmp_path)) == {"eos_token_id": 7}
    (tmp_path / "generation_config.json").write_text('{"eos_token_id": [7, 8]}')
    assert models._generation_config(str(tmp_path)) == {"eos_token_id": [7, 8]}

    # Without a connection it is not known whether the model has one.
    def offline(*_):
        raise errors.LocalEntryNotFoundError("offline")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", offline)
    with pytest.raises(errors.LocalEntryNotFoundError):
        models._generation_config("a/b")


def test_a_file_outside_of_the_repository(tmp_path):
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
    (tmp_path / "m.yaml").write_text(text)
    with pytest.raises(ConfigError, match=message):
        read_config(tmp_path / "m.yaml")
    with pytest.raises(ConfigError, match="configs/models"):
        find_config("unknown")


def test_every_benchmark():
    assert set(benchmarks()) >= {"swebench", "browsecomp"}
    for name, benchmark in benchmarks().items():
        assert benchmark.name == name and name.isidentifier() and benchmark.description
        for requirement in (*benchmark.requirements, *benchmark.evaluation_requirements):
            assert doctor.is_known(requirement)
    assert benchmarks()["swebench"].answers is None
    assert benchmarks()["browsecomp"].answers("Exact Answer: The X.") == "x"


def test_formats_have_names():
    assert all(name == name.lower() for name in FORMATS)
