"""The caches of the conditions, computed with `transformers`.

This is a reference for the programs that AKV gets, which itself needs CUDA.

The cache of a token in U is the one a forward pass over the tokens of U alone gives, if these
keep their original positions. The other tokens do not have to be processed and masked.

gpt-oss attends to a window of the latest tokens in every second layer. The window is measured
in original positions here, as in AKV, so that dropping a token does not bring older tokens
into the window. `transformers` measures it in cache indices, and the masks are therefore
built here.

gpt-oss also adds a learned sink to every attention head: one more entry in the softmax, with
a logit per head and no value. The SDPA function of `transformers` would leave it out without
an error. Here the sink is one more key. It has a logit that does not depend on the query,
because queries and keys get an additional dimension: 1 in every query, 0 in every key and the
logit in the key of the sink.
"""

from collections.abc import Iterator

import numpy as np
import torch
from torch.nn.functional import pad, scaled_dot_product_attention
from transformers import AttentionInterface, DynamicCache
from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

from kv_retention.cache.conditions import Condition
from tests.context import INDEX

NAME = "kv_retention"
CHUNK = 1024  # tokens per forward pass


def attention(module, query, key, value, attention_mask, scaling=None, s_aux=None, **kwargs):
    """Compute the attention of a layer, with the sinks of gpt-oss as one more key.

    Args:
        module: The layer.
        query: The queries.
        key: The keys, with those of the cache.
        value: The values, with those of the cache.
        attention_mask: True where a token attends to a key. None for the usual causal mask.
        scaling: The factor of the logits.
        s_aux: The logit of the sink of every head, or None for models without sinks.
        **kwargs: Other arguments of `transformers`.

    Returns:
        The output of the layer, and None instead of the weights.

    Raises:
        ValueError: If there are cached tokens and no mask.
    """
    if s_aux is None:
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, scaling=scaling, **kwargs
        )
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    rows, columns = query.shape[-2], key.shape[-2]
    if attention_mask is None and rows > 1:
        if rows != columns:
            raise ValueError("a mask is required if there are cached tokens")
        attention_mask = torch.ones(rows, rows, dtype=torch.bool, device=query.device).tril()
        attention_mask = attention_mask[None, None]
    if attention_mask is not None:
        attention_mask = pad(attention_mask, (0, 1), value=True)

    query = pad(query, (0, 1), value=1.0)
    key = pad(key, (0, 1, 0, 1))  # one more dimension, and one more key: the sink
    key[..., -1, -1] = s_aux.to(key.dtype)[None, :] / scaling
    value = pad(value, (0, 0, 0, 1))
    output = scaled_dot_product_attention(
        query, key, value, attn_mask=attention_mask, scale=scaling
    )
    return output.transpose(1, 2).contiguous(), None


AttentionInterface.register(NAME, attention)
# Without this, calls that pass no masks would lose the attention window of gpt-oss.
AttentionMaskInterface.register(NAME, sdpa_mask)


class State:
    """A KV cache with the original position of every entry, and the logits after it."""

    def __init__(self, model) -> None:
        """Create an empty cache.

        Args:
            model: The model, loaded with the attention `NAME`.

        Raises:
            ValueError: If the model has another attention.
        """
        if model.config._attn_implementation != NAME:
            raise ValueError(f"load the model with attn_implementation={NAME!r}")
        self.model = model
        # Without a config the cache keeps all entries of the sliding layers as well.
        self.cache = DynamicCache()
        self.positions = torch.empty(0, dtype=torch.long)
        self.logits: torch.Tensor | None = None  # of the last token, float32
        types = getattr(model.config, "layer_types", None) or []
        self.window = model.config.sliding_window if "sliding_attention" in types else None

    @torch.inference_mode()
    def append(self, ids, positions) -> None:
        """Process tokens at their original positions.

        They attend to the whole cache and to each other.

        Args:
            ids: The token ids.
            positions: The position of every token.
        """
        ids = torch.as_tensor(ids, dtype=torch.long)
        positions = torch.as_tensor(positions, dtype=torch.long)
        for start in range(0, len(ids), CHUNK):
            new, past = positions[start : start + CHUNK], len(self.positions)
            seen = torch.cat([self.positions, new])
            full = torch.ones(len(new), len(seen), dtype=torch.bool).tril(diagonal=past)
            near = full if self.window is None else full & (seen > new[:, None] - self.window)
            masks = {"full_attention": full[None, None], "sliding_attention": near[None, None]}
            output = self.model(
                input_ids=ids[None, start : start + CHUNK],
                position_ids=new[None],
                attention_mask=masks if self.window is not None else full[None, None],
                cache=self.cache,
                use_cache=True,
                logits_to_keep=1,
            )
            self.positions = seen
            self.logits = output.logits[0, -1].float()

    def select(self, keep: np.ndarray) -> "State":
        """Create a state with some of the entries: the drop operation.

        Args:
            keep: The mask of the entries to keep.

        Returns:
            The new state, which has no logits.
        """
        index = torch.as_tensor(np.flatnonzero(keep))
        selected = State(self.model)
        for i, layer in enumerate(self.cache.layers):
            keys, values = (x.index_select(-2, index) for x in (layer.keys, layer.values))
            selected.cache.update(keys, values, i)
        selected.positions = self.positions[index]
        return selected


def _history_state(model, prompt_ids: np.ndarray, condition: Condition) -> tuple[State, np.ndarray]:
    """Compute the cache of the history.

    Args:
        model: The model, loaded with the attention `NAME`.
        prompt_ids: The token ids of the prompt.
        condition: The condition.

    Returns:
        The state, and the indices of the tokens it holds.
    """
    positions = condition.token_positions()
    history = np.flatnonzero(condition.computed_with)
    state = State(model)
    if condition.dropped_at is None:
        state.append(prompt_ids[history], positions[history])
        return state, history
    # Drop the tokens at the point where the policy did. This is exact, since a dropped
    # token never becomes visible again.
    dropped_at, end = condition.dropped_at, history[-1] + 1
    kept, start = history[:0], 0
    for cut in [*(c for c in np.unique(dropped_at) if c < end), end]:
        segment = history[(history >= start) & (history < cut)]
        if len(segment):
            state.append(prompt_ids[segment], positions[segment])
        kept, start = np.concatenate([kept, segment]), cut
        stays = dropped_at[kept] > cut
        if cut < end and not stays.all():
            state, kept = state.select(stays), kept[stays]
    return state, kept


def condition_states(
    model, prompt_ids: np.ndarray, newest: np.ndarray, conditions: list[Condition]
) -> Iterator[tuple[Condition, State]]:
    """Compute the state of the model at the start of the output, under every condition.

    Args:
        model: The model, loaded with the attention `NAME`.
        prompt_ids: The token ids of the prompt.
        newest: The mask of N_t.
        conditions: The conditions.

    Yields:
        Each condition with its state.

    Raises:
        ValueError: If the sets of a condition do not fit together.
    """
    new = np.flatnonzero(newest)
    for condition in conditions:
        if (condition.visible & ~newest & ~condition.computed_with).any():
            raise ValueError(f"{condition.name}: a visible history token has no cache")
        if (condition.computed_with & newest).any() or not condition.visible[newest].all():
            raise ValueError(f"{condition.name}: N_t must be visible and not part of U")
        base, history = _history_state(model, prompt_ids, condition)
        state = base.select(condition.visible[history])
        state.append(prompt_ids[new], condition.token_positions()[new])
        yield condition, state


def forward(model, prompt_ids, allowed):
    """Process the whole context `SOURCE` in one pass with an explicit mask.

    Args:
        model: The model, loaded with the attention `NAME`.
        prompt_ids: The token ids of the prompt.
        allowed: A matrix that says which token attends to which.

    Returns:
        The cache of all tokens, and the logits after the last one.
    """
    window = model.config.sliding_window or len(INDEX)
    near = INDEX[None, :] > INDEX[:, None] - window
    masks = {"full_attention": allowed, "sliding_attention": allowed & near}
    cache = DynamicCache()
    with torch.inference_mode():
        output = model(
            input_ids=torch.as_tensor(prompt_ids, dtype=torch.long)[None],
            attention_mask={k: torch.from_numpy(m)[None, None] for k, m in masks.items()},
            cache=cache,
        )
    return cache, output.logits[0, -1].float()
