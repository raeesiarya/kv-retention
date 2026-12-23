import types

import pytest

from kv_retention.serving.memory import kv_bytes_per_token


def test_size_of_the_cache():
    common = {"num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 64}
    types_ = ["sliding_attention", "full_attention"] * 12
    gpt_oss = types.SimpleNamespace(**common, hidden_size=2880, layer_types=types_)
    assert kv_bytes_per_token(gpt_oss) == 12 * 2 * 8 * 64 * 2
    qwen = types.SimpleNamespace(
        num_attention_heads=28, num_key_value_heads=4, hidden_size=3584, num_hidden_layers=28
    )
    assert kv_bytes_per_token(qwen) == 28 * 2 * 4 * 128 * 2
    with pytest.raises(ValueError, match="linear"):
        kv_bytes_per_token(types.SimpleNamespace(**common, hidden_size=1, layer_types=["linear"]))
