"""The models. One file in configs/models adds one.

The file holds only what cannot be looked up: the name, the chat format and the options of
the servers. The token ids, the tokens that end an output and the sampling settings are read
from the files of the model on Hugging Face. `sampling` is for models that have no
generation_config.json, or a wrong one.
"""

import json
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path

import yaml

from kv_retention import paths
from kv_retention.models.formats import FORMATS, ChatFormat

# vLLM's values for settings that neither the request nor generation_config.json sets.
NEUTRAL_SAMPLING = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
}


class ConfigError(ValueError):
    """A model file is wrong, or there is none for a name."""


@dataclass(frozen=True)
class ModelConfig:
    """A file in configs/models. `label` is the name of the file, used for directories."""

    label: str
    path: Path
    name: str  # on Hugging Face, or a directory with the model
    format: str
    vllm_options: tuple[str, ...] = ()
    akv_options: tuple[str, ...] = ()
    sampling: dict = field(default_factory=dict)  # comes before generation_config.json

    def settings(self) -> "Model":
        """Read the files of the model, and apply the `sampling` of this file.

        Returns:
            The settings of the model.
        """
        model = load_settings(self.name, self.format)
        return replace(model, generation_config=model.generation_config | self.sampling)

    @property
    def argument(self) -> str:
        """How the commands of this package are told about this model.

        Returns:
            The label of a model in configs/models, and otherwise the path of its file.
        """
        ours = self.path.parent == paths.MODEL_CONFIGS
        return self.label if ours else str(self.path)


@dataclass(frozen=True)
class Model:
    """What recording and measuring need to know about a model."""

    chat_format: ChatFormat
    # The tokens that end an output, `eos_token_id` in generation_config.json.
    stop_ids: tuple[int, ...]
    # The sampling part of generation_config.json.
    generation_config: dict = field(default_factory=dict)

    @property
    def default_sampling(self) -> dict:
        """The sampling settings that vLLM uses for a request without any.

        Returns:
            A value for every key of `NEUTRAL_SAMPLING`.
        """
        return NEUTRAL_SAMPLING | self.generation_config


def read_config(path: Path) -> ModelConfig:
    """Read and check a model file.

    Args:
        path: The .yaml file.

    Returns:
        The model.

    Raises:
        ConfigError: If the file has a mistake.
    """
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(content, dict):
        raise ConfigError(f"{path}: not a mapping")
    allowed = {"name", "format", "vllm_options", "akv_options", "sampling"}
    if unknown := sorted(set(content) - allowed):
        raise ConfigError(f"{path}: unknown keys: {', '.join(map(str, unknown))}")
    for key in ("name", "format"):
        if not isinstance(content.get(key), str):
            raise ConfigError(f"{path}: {key} is missing")
    if content["format"] not in FORMATS:
        raise ConfigError(f"{path}: format is none of {', '.join(FORMATS)}")
    options = {}
    for key in ("vllm_options", "akv_options"):
        value = content.get(key, [])
        if not isinstance(value, list):
            raise ConfigError(f"{path}: {key} is not a list")
        options[key] = tuple(map(str, value))
    sampling = content.get("sampling", {})
    if not isinstance(sampling, dict) or set(sampling) - set(NEUTRAL_SAMPLING):
        raise ConfigError(f"{path}: sampling has other keys than {', '.join(NEUTRAL_SAMPLING)}")
    return ModelConfig(
        path.stem,
        path.resolve(),
        content["name"],
        content["format"],
        sampling=sampling,
        **options,
    )


def model_configs() -> dict[str, ModelConfig]:
    """Return all models of the repository, by label.

    Returns:
        The models in configs/models, sorted by label.
    """
    return {path.stem: read_config(path) for path in sorted(paths.MODEL_CONFIGS.glob("*.yaml"))}


def find_config(model: str) -> ModelConfig:
    """Find a model.

    Args:
        model: Its label, its name on Hugging Face, or a .yaml file anywhere.

    Returns:
        The model.

    Raises:
        ConfigError: If there is no such model, or if its file has a mistake.
    """
    if model.endswith((".yaml", ".yml")):
        if not Path(model).is_file():
            raise ConfigError(f"no such file: {model}")
        return read_config(Path(model))
    configs = model_configs()
    for config in configs.values():
        if model.lower() in (config.label.lower(), config.name.lower()):
            return config
    raise ConfigError(
        f"unknown model: {model}. There are {', '.join(configs)}. "
        "A new one is a file in configs/models."
    )


def read_model_file(name: str, file: str) -> dict:
    """Read a JSON file of a model, which is downloaded if necessary.

    Args:
        name: The name on Hugging Face, or a directory with the model.
        file: The name of the file.

    Returns:
        Its content.
    """
    path = Path(name) / file
    if not Path(name).is_dir():
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(name, file))
    return json.loads(path.read_text(encoding="utf-8"))


def _generation_config(name: str) -> dict:
    """Read the generation_config.json of a model.

    Without this file only the token that ends an output is known, from config.json.

    Args:
        name: The name on Hugging Face, or a directory with the model.

    Returns:
        The content of the file, or only `eos_token_id` if the model has no such file.
    """
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    try:
        return read_model_file(name, "generation_config.json")
    except LocalEntryNotFoundError:
        raise  # there is no connection, so the model may well have the file
    except (EntryNotFoundError, FileNotFoundError):
        return {"eos_token_id": read_model_file(name, "config.json").get("eos_token_id")}


@cache
def load_tokenizer(name: str):
    """Load the tokenizer of a model, once per process.

    Args:
        name: The name on Hugging Face, or a directory with the model.

    Returns:
        The tokenizer.
    """
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


@cache
def load_settings(name: str, chat_format: str) -> Model:
    """Read the files of a model, which are downloaded the first time.

    Args:
        name: The name on Hugging Face, or a directory with the model.
        chat_format: A key of `FORMATS`.

    Returns:
        The settings of the model.

    Raises:
        ConfigError: If the files do not say which token ends an output.
        FormatError: If the tokenizer does not have this format.
    """
    content = _generation_config(name)
    stop = content.get("eos_token_id")
    if stop is None:
        raise ConfigError(f"the files of {name} have no eos_token_id")
    return Model(
        chat_format=FORMATS[chat_format].read(load_tokenizer(name)),
        stop_ids=tuple(stop) if isinstance(stop, list) else (stop,),
        generation_config={
            key: content[key] for key in NEUTRAL_SAMPLING if content.get(key) is not None
        },
    )
