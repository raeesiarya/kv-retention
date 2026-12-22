"""The conditions under which a step is replayed (Eq. 2)."""

from dataclasses import dataclass

import numpy as np

from kv_retention.trajectories.partition import Source


@dataclass(frozen=True)
class Condition:
    """The two sets of a condition c = (V, U), as masks over the prompt of the step.

    `visible` is V, the tokens the step can attend to. `computed_with` is U, the tokens
    the retained history attended to when its cache was computed. Every history token in V
    must be in U, since only tokens of U have a cache.

    `positions` replaces the original positions of the tokens. `rerun` asks for the same
    computation in other batches, for the identity check.

    `dropped_at` describes a cache whose tokens were dropped while the trajectory
    proceeded: token j is visible to the tokens before index dropped_at[j] only.

    `text_tokens` describes a mixed cache: the entries of these tokens, in the layers
    `text_layers`, come from the forward pass of Text instead.
    """

    name: str
    visible: np.ndarray
    computed_with: np.ndarray
    positions: np.ndarray | None = None
    rerun: bool = False
    dropped_at: np.ndarray | None = None
    text_tokens: np.ndarray | None = None
    text_layers: tuple[int, ...] = ()

    def token_positions(self) -> np.ndarray:
        return np.arange(len(self.visible)) if self.positions is None else self.positions

    @property
    def cache_key(self) -> tuple:
        """Conditions with the same key share the forward pass over U."""
        dropped = None if self.dropped_at is None else self.dropped_at.tobytes()
        positions = self.token_positions().tobytes()
        return self.computed_with.tobytes(), positions, self.rerun, dropped

    @property
    def key(self) -> tuple:
        """Conditions with the same key are the same computation."""
        text = None if self.text_tokens is None else self.text_tokens.tobytes()
        return *self.cache_key, self.visible.tobytes(), text, self.text_layers


ORDER = ("new", "text", "kv", "full")


def four_conditions(source: np.ndarray) -> list[Condition]:
    """New, Text, Kv and Full, in the order c_0, ..., c_3."""
    p, s, o, n = (source == value for value in Source)
    return [
        Condition("new", p | n, p),
        Condition("text", p | s | n, p | s),
        Condition("kv", p | s | n, p | s | o),
        Condition("full", p | s | o | n, p | s | o),
    ]


# Numbers of visible old tool responses. The policy of Cache Engineering shows 11 of them.
DEPTHS = (1, 2, 4, 8, 11, 16, 32)
# Tool responses that a rolling cache keeps, with the newest one, as in Cache Engineering.
ROLLING = (1, 2, 5, 12)
DISTANCES = (32, 128, 512)  # tokens
LAYER_CUTS = (25, 50, 75)  # percent of the layers


def latest_tool_responses(source: np.ndarray, turn: np.ndarray, k: int) -> np.ndarray:
    """The mask of O_t^(k), the latest k old tool responses. All responses to one turn of
    the agent count as one, as in Cache Engineering."""
    old = source == Source.OLD_TOOL
    turns = np.unique(turn[old])
    return old & np.isin(turn, turns[len(turns) - min(k, len(turns)) :])


def depth_conditions(source: np.ndarray, turn: np.ndarray) -> list[Condition]:
    """Kv with the latest k old tool responses visible (c_2^(k))."""
    history = source != Source.NEW_TOOL
    base = source != Source.OLD_TOOL
    return [
        Condition(f"depth_{k}", base | latest_tool_responses(source, turn, k), history)
        for k in DEPTHS
    ]


def rolling_conditions(source: np.ndarray, turn: np.ndarray) -> list[Condition]:
    """The cache of a policy that keeps the latest k tool responses at every step.

    A response is dropped before the k-th response after it is processed. Tokens that
    follow never attend to it.
    """
    history = source != Source.NEW_TOOL
    old = source == Source.OLD_TOOL
    newest = int(np.flatnonzero(~history)[0])
    responses = old | ~history
    start = {int(u): int(np.flatnonzero(responses & (turn == u))[0]) for u in set(turn[responses])}
    conditions = []
    for k in ROLLING:
        dropped_at = np.full(len(source), len(source))
        for u in np.unique(turn[old]):
            dropped_at[old & (turn == u)] = start.get(int(u) + k, len(source))
        visible = dropped_at > newest
        # Without a drop inside the history this is the cache of Full.
        during = dropped_at if (dropped_at < newest).any() else None
        conditions.append(Condition(f"rolling_{k}", visible, history, dropped_at=during))
    return conditions


def mixed_conditions(source: np.ndarray, layer_types: list[str]) -> list[Condition]:
    """Kv with some entries of S_t taken from Text.

    The name says which entries keep the cache of Kv: those of tokens near to or far from
    the preceding tool response, or those of the upper or lower layers. "upper_25" are the
    layers above the lowest 25 %.
    """
    visible, history = source != Source.OLD_TOOL, source != Source.NEW_TOOL
    index = np.arange(len(source))
    preceding = np.maximum.accumulate(np.where(source == Source.OLD_TOOL, index, -1))
    # The messages before the first tool response have the same cache in both.
    own = (source == Source.OWN) & (preceding >= 0)
    count = len(layer_types)
    every = tuple(range(count))

    def mixed(name: str, tokens: np.ndarray, layers) -> Condition:
        if not tokens.any():
            return Condition(name, visible, history)
        return Condition(name, visible, history, text_tokens=tokens, text_layers=tuple(layers))

    conditions = []
    for distance in DISTANCES:
        near = index - preceding <= distance
        conditions.append(mixed(f"near_{distance}", own & ~near, every))
        conditions.append(mixed(f"far_{distance}", own & near, every))
    for cut in LAYER_CUTS:
        first = round(count * cut / 100)
        conditions.append(mixed(f"upper_{cut}", own, every[:first]))
        conditions.append(mixed(f"lower_{cut}", own, every[first:]))
    windowed = [i for i in every if layer_types[i] == "sliding_attention"]
    if windowed:
        conditions.append(mixed("full_layers", own, windowed))
        conditions.append(mixed("window_layers", own, [i for i in every if i not in windowed]))
    return conditions
