"""A context with random tokens, and small models with random weights to read it."""

import numpy as np
import pytest

from kv_retention.calibration.controls import control_conditions
from kv_retention.trajectories.partition import Source

P, S, O, N = Source  # noqa: E741
# Longer than the attention window of the small gpt-oss model, which is 6.
SOURCE = np.repeat([P, S, O, S, O, S, N], [5, 3, 7, 2, 9, 4, 6]).astype(np.uint8)
TURN = np.repeat([-1, 0, 0, 1, 1, 2, 2], [5, 3, 7, 2, 9, 4, 6]).astype(np.int32)
NEWEST = SOURCE == N
INDEX = np.arange(len(SOURCE))
VOCABULARY = 50


def tiny_model(kind: str, implementation: str | None = None):
    """Create a small model with random weights in double precision.

    Args:
        kind: "qwen" or "gpt-oss".
        implementation: The attention to use. That of the reference if None.

    Returns:
        The model.
    """
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tests.reference import NAME

    torch.manual_seed(0)
    common = {"vocab_size": VOCABULARY, "hidden_size": 32, "intermediate_size": 48}
    common |= {"num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2}
    common |= {"attn_implementation": implementation or NAME, "max_position_embeddings": 4096}
    options = {}
    if kind == "qwen":
        config = transformers.Qwen2Config(**common)
    else:
        experts = {"num_local_experts": 3, "num_experts_per_tok": 2}
        options["experts_implementation"] = "eager"  # the default has no double precision
        config = transformers.GptOssConfig(**common, **experts, head_dim=8, sliding_window=6)
    model = transformers.AutoModelForCausalLM.from_config(config, **options).eval().double()
    if kind == "gpt-oss":
        assert set(model.config.layer_types) == {"sliding_attention", "full_attention"}
        with torch.no_grad():  # sinks that matter, and differ between the heads
            for i, layer in enumerate(model.model.layers):
                layer.self_attn.sinks.copy_(torch.arange(4) / 2 + i / 4)
    return model


def controls(source=SOURCE, seed=0):
    """Build the control conditions.

    Args:
        source: The `Source` of every token.
        seed: The seed of the random control.

    Returns:
        The conditions for identity, the random control and positions.
    """
    return control_conditions(source, np.random.default_rng(seed))
