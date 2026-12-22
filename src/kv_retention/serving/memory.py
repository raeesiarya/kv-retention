"""The size of a KV cache."""


def kv_bytes_per_token(config, bytes_per_value: int = 2) -> int:
    """σ: the bytes of KV that one old token occupies, from the configuration of a model.

    A layer with an attention window never reads an entry again once it has left the window,
    so only the layers with full attention count. The newest tokens are inside the window
    and take more, but these are few next to a context.
    """
    heads = config.num_attention_heads
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // heads
    kv_heads = getattr(config, "num_key_value_heads", None) or heads
    types = getattr(config, "layer_types", None) or ["full_attention"] * config.num_hidden_layers
    unknown = set(types) - {"full_attention", "sliding_attention"}
    if unknown:
        raise ValueError(f"no KV cache is known for these layers: {', '.join(sorted(unknown))}")
    return 2 * types.count("full_attention") * kv_heads * head_dim * bytes_per_value
