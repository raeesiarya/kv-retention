"""KV caches computed under restricted attention, on Hugging Face `transformers`.

The cache κ_i(U) of a token i in U is the one a forward pass over the tokens of U alone
gives, if these keep their original positions: each of them then attends to exactly
U ∩ {1..i}. The other tokens do not have to be processed and masked.

gpt-oss attends to a window of the latest 128 tokens in every second layer. The window is
measured in original positions here, as in the serving system of Cache Engineering, so
that dropping a token does not bring older tokens into the window. `transformers` measures
it in cache indices, and the masks are therefore built here.
"""

from collections.abc import Iterator

import numpy as np
import torch
from transformers import DynamicCache

from kv_retention.cache import attention
from kv_retention.cache.conditions import Condition

# Tokens per forward pass where a mask has to be stored, which has this many rows.
CHUNK = 1024


class State:
    """A KV cache with the original position of every entry, and the logits after it."""

    def __init__(self, model) -> None:
        if model.config._attn_implementation != attention.NAME:
            raise ValueError(f"load the model with attn_implementation={attention.NAME!r}")
        self.model = model
        # Without a config the cache keeps all entries of the sliding layers as well.
        self.cache = DynamicCache()
        self.positions = torch.empty(0, dtype=torch.long, device=model.device)
        self.logits: torch.Tensor | None = None  # of the last token, float32
        types = getattr(model.config, "layer_types", None) or []
        self.window = model.config.sliding_window if "sliding_attention" in types else None

    def __len__(self) -> int:
        return len(self.positions)

    def _masks(self, new: torch.Tensor) -> dict:
        """Which cached and new tokens every new token attends to."""
        past, count = len(self), len(new)
        full = sliding = None  # None is causal attention, or attention to all for one token
        if past and count > 1:
            full = torch.ones(count, past + count, dtype=torch.bool, device=new.device)
            full = full.tril(diagonal=past)[None, None]
        if self.window is not None:
            seen = torch.cat([self.positions, new])
            sliding = seen[None, :] > new[:, None] - self.window
            sliding = sliding.tril(diagonal=past)[None, None]
        return {"full_attention": full, "sliding_attention": sliding}

    @torch.inference_mode()
    def append(self, ids, positions, all_logits: bool = False) -> torch.Tensor | None:
        """Process tokens at their original positions. They attend to the whole cache and
        to each other. With `all_logits`, return the logits after each of them."""
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.model.device)
        positions = torch.as_tensor(positions, dtype=torch.long, device=self.model.device)
        if len(ids) == 0:
            raise ValueError("there are no tokens to process")
        collected = []
        start = 0
        while start < len(ids):
            # The first pass over full attention needs no mask and no chunks.
            whole = len(self) == 0 and self.window is None and not all_logits
            end = len(ids) if whole else min(start + CHUNK, len(ids))
            new = positions[start:end]
            output = self.model(
                input_ids=ids[None, start:end],
                position_ids=new[None],
                attention_mask=self._masks(new),
                cache=self.cache,
                use_cache=True,
                logits_to_keep=0 if all_logits else 1,
            )
            self.positions = torch.cat([self.positions, new])
            self.logits = output.logits[0, -1].float()
            if all_logits:
                collected.append(output.logits[0].float())
            start = end
        return torch.cat(collected) if all_logits else None

    def truncate(self, length: int) -> None:
        """Remove all entries after the first `length`."""
        for layer in self.cache.layers:
            layer.keys = layer.keys[..., :length, :]
            layer.values = layer.values[..., :length, :]
        self.positions = self.positions[:length]

    def select(self, keep: np.ndarray) -> "State":
        """A new state with the entries where the mask `keep` is true: the drop operation."""
        index = torch.as_tensor(np.flatnonzero(keep), device=self.model.device)
        selected = State(self.model)
        for i, layer in enumerate(self.cache.layers):
            keys, values = (x.index_select(-2, index) for x in (layer.keys, layer.values))
            selected.cache.update(keys, values, i)
        selected.positions = self.positions[index]
        return selected


def condition_states(
    model, prompt_ids: np.ndarray, newest: np.ndarray, conditions: list[Condition]
) -> Iterator[tuple[Condition, State]]:
    """The state of the model at the start of the output, under every condition.

    `newest` is the mask of N_t. Conditions with the same U share its forward pass. A state
    must be used before the next one is requested, and the order is not that of the input:
    conditions with a larger U come first.
    """
    groups: dict[bytes, list[Condition]] = {}
    for condition in conditions:
        if (condition.visible & ~newest & ~condition.computed_with).any():
            raise ValueError(f"{condition.name}: a visible history token has no cache")
        if (condition.computed_with & newest).any() or not condition.visible[newest].all():
            raise ValueError(f"{condition.name}: N_t must be visible and not part of U")
        groups.setdefault(condition.computed_with.tobytes(), []).append(condition)

    new = np.flatnonzero(newest)
    for group in sorted(groups.values(), key=lambda g: -g[0].computed_with.sum()):
        history = np.flatnonzero(group[0].computed_with)
        base = State(model)
        base.append(prompt_ids[history], history)
        for condition in group:
            keep = condition.visible[history]
            state = base if keep.all() else base.select(keep)
            state.append(prompt_ids[new], new)
            yield condition, state
            base.truncate(len(history))
        del base, state  # before the next cache is allocated
