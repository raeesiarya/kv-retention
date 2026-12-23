"""The chat formats that the tests use, with the token ids written down by hand."""

from dataclasses import replace

from kv_retention.models import Model, find_config, load_settings
from kv_retention.models.formats import ChatFormat, parse_harmony, parse_hermes

QWEN = "Qwen/Qwen2.5-7B-Instruct-1M"
QWEN3 = "Qwen/Qwen3-30B-A3B-Thinking-2507"
TONGYI = "Alibaba-NLP/Tongyi-DeepResearch-30B-A3B"
GPT_OSS = "openai/gpt-oss-20b"
# The token ids that the formats have to find in the tokenizers. Written down by hand.
QWEN_FORMAT = ChatFormat(
    start=151644,  # <|im_start|>
    user=872,
    assistant=77091,
    instructions=(8948,),
    parse=parse_hermes,
    # "\n<tool_response" without its ">", which is one token with the line breaks after it
    tool_response=(198, 27, 14172, 9655),
)
QWEN3_FORMAT = ChatFormat(
    start=151644,
    user=872,
    assistant=77091,
    instructions=(8948,),
    parse=parse_hermes,
    tool_response=(198, 151665),
    prefix=5,
    empty_messages=True,
    thinks=True,
)
TONGYI_FORMAT = replace(QWEN3_FORMAT, prefix=3)  # without <think> and a line break
HARMONY_FORMAT = ChatFormat(
    start=200006,  # <|start|>
    user=1428,
    assistant=173781,
    instructions=(17360, 77944),
    parse=parse_harmony,
    prefix=2,
)


def settings_of(name: str) -> Model:
    """Read the settings of a model.

    Args:
        name: Its name on Hugging Face, or its label.

    Returns:
        The settings.
    """
    if name == QWEN:  # the small models of the local tests have its format
        return load_settings(QWEN, "hermes")
    return find_config(name).settings()
