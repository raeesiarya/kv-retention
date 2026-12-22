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
RERUN_CHUNK = 768  # for the identity check
SHARED = -1  # the owner of the entries that all outputs attend to


class State:
    """A KV cache with the original position of every entry, and the logits after it.

    Several outputs can be generated on one state. The entries of the prompt are stored
    once and shared, and every other entry is owned by one output and visible to it alone.
    This is the same computation as one state per output, without the copies.
    """

    def __init__(self, model, rerun: bool = False) -> None:
        if model.config._attn_implementation != attention.NAME:
            raise ValueError(f"load the model with attn_implementation={attention.NAME!r}")
        self.model = model
        # Without a config the cache keeps all entries of the sliding layers as well.
        self.cache = DynamicCache()
        self.positions = torch.empty(0, dtype=torch.long, device=model.device)
        self.owners = torch.empty(0, dtype=torch.long, device=model.device)
        self.rerun = rerun
        self.logits: torch.Tensor | None = None  # of the last token, float32
        types = getattr(model.config, "layer_types", None) or []
        self.window = model.config.sliding_window if "sliding_attention" in types else None

    def __len__(self) -> int:
        return len(self.positions)

    def _masks(self, new: torch.Tensor, owners: torch.Tensor | None) -> dict:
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
        if owners is not None:
            seen = torch.cat([self.owners, owners])
            own = ((seen == SHARED) | (seen == owners[:, None])).tril(diagonal=past)[None, None]
            full = own
            sliding = None if sliding is None else sliding & own
        return {"full_attention": full, "sliding_attention": sliding}

    @torch.inference_mode()
    def append(
        self, ids, positions, all_logits: bool = False, owners: list[int] | None = None
    ) -> torch.Tensor | None:
        """Process tokens at their original positions. They attend to the whole cache and
        to each other. With `all_logits`, return the logits after each of them.

        With `owners`, every token continues the output of its owner: it attends to the
        shared entries and to those of its owner. The logits are returned as well."""
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.model.device)
        positions = torch.as_tensor(positions, dtype=torch.long, device=self.model.device)
        if len(ids) == 0:
            raise ValueError("there are no tokens to process")
        if owners is not None:
            all_logits = True
            owners = torch.as_tensor(owners, dtype=torch.long, device=self.model.device)
        chunk = RERUN_CHUNK if self.rerun else CHUNK
        collected = []
        start = 0
        while start < len(ids):
            # The first pass over full attention needs no mask and no chunks.
            whole = len(self) == 0 and self.window is None and not (all_logits or self.rerun)
            end = len(ids) if whole else min(start + chunk, len(ids))
            new = positions[start:end]
            owner = None if owners is None else owners[start:end]
            output = self.model(
                input_ids=ids[None, start:end],
                position_ids=new[None],
                attention_mask=self._masks(new, owner),
                cache=self.cache,
                use_cache=True,
                logits_to_keep=0 if all_logits else 1,
            )
            self.positions = torch.cat([self.positions, new])
            owner = torch.full_like(new, SHARED) if owner is None else owner
            self.owners = torch.cat([self.owners, owner])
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
        self.owners = self.owners[:length]

    def drop_other_owners(self, owners: list[int]) -> None:
        """Remove the entries of outputs that are finished."""
        kept = torch.tensor([SHARED, *owners], device=self.model.device)
        index = torch.isin(self.owners, kept).nonzero()[:, 0]
        for layer in self.cache.layers:
            local = index.to(layer.keys.device)
            layer.keys = layer.keys.index_select(-2, local)
            layer.values = layer.values.index_select(-2, local)
        self.positions, self.owners = self.positions[index], self.owners[index]

    def select(self, keep: np.ndarray) -> "State":
        """A new state with the entries where the mask `keep` is true: the drop operation."""
        index = torch.as_tensor(np.flatnonzero(keep), device=self.model.device)
        selected = State(self.model, self.rerun)
        for i, layer in enumerate(self.cache.layers):
            local = index.to(layer.keys.device)  # the layers can be on several GPUs
            keys, values = (x.index_select(-2, local) for x in (layer.keys, layer.values))
            selected.cache.update(keys, values, i)
        selected.positions, selected.owners = self.positions[index], self.owners[index]
        return selected

    @torch.inference_mode()
    def replace(self, other: "State", positions: np.ndarray, layers: tuple[int, ...]) -> None:
        """Take the entries at these positions from another state, in the given layers."""
        wanted = torch.as_tensor(positions, dtype=torch.long, device=self.model.device)
        ours = torch.isin(self.positions, wanted).nonzero()[:, 0]
        theirs = torch.isin(other.positions, wanted).nonzero()[:, 0]
        if not torch.equal(self.positions[ours], other.positions[theirs]):
            raise ValueError("the states have different tokens at these positions")
        for i in layers:
            target, source = self.cache.layers[i], other.cache.layers[i]
            to, of = (x.to(target.keys.device) for x in (ours, theirs))
            target.keys = target.keys.index_copy(-2, to, source.keys.index_select(-2, of))
            target.values = target.values.index_copy(-2, to, source.values.index_select(-2, of))


def _history_state(model, prompt_ids: np.ndarray, condition: Condition) -> tuple[State, np.ndarray]:
    """The cache of the history, and the indices of the tokens it holds."""
    positions = condition.token_positions()
    history = np.flatnonzero(condition.computed_with)
    state = State(model, condition.rerun)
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
    """The state of the model at the start of the output, under every condition.

    `newest` is the mask of N_t. Conditions with the same U share its forward pass. A state
    must be used before the next one is requested. The order is that of the input, except
    that conditions which share a forward pass follow each other.
    """
    groups: dict[tuple, list[Condition]] = {}
    for condition in conditions:
        if (condition.visible & ~newest & ~condition.computed_with).any():
            raise ValueError(f"{condition.name}: a visible history token has no cache")
        if (condition.computed_with & newest).any() or not condition.visible[newest].all():
            raise ValueError(f"{condition.name}: N_t must be visible and not part of U")
        groups.setdefault(condition.cache_key, []).append(condition)

    new = np.flatnonzero(newest)
    for group in groups.values():
        positions = group[0].token_positions()
        base, history = _history_state(model, prompt_ids, group[0])
        text = None
        for condition in group:
            keep = condition.visible[history]
            mixed = condition.text_tokens is not None
            state = base if keep.all() and not mixed else base.select(keep)
            if mixed:
                if text is None:
                    text = State(model)
                    own = np.flatnonzero(condition.visible & ~newest)
                    text.append(prompt_ids[own], positions[own])
                state.replace(text, positions[condition.text_tokens], condition.text_layers)
            state.append(prompt_ids[new], positions[new])
            yield condition, state
            base.truncate(len(history))
        del base, state, text  # before the next cache is allocated
