"""The conditions under which a step is measured."""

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
    computation in another way, for the identity check.

    `dropped_at` describes a cache whose tokens were dropped while the trajectory
    proceeded: token j is visible to the tokens before index dropped_at[j] only.
    """

    name: str
    visible: np.ndarray
    computed_with: np.ndarray
    positions: np.ndarray | None = None
    rerun: bool = False
    dropped_at: np.ndarray | None = None

    def token_positions(self) -> np.ndarray:
        """Return the position of every token, by default its index in the prompt.

        Returns:
            One position per token of the prompt.
        """
        return np.arange(len(self.visible)) if self.positions is None else self.positions

    @property
    def cache_key(self) -> tuple:
        """Conditions with the same key share the forward pass over U.

        Returns:
            A key that can be hashed, made of U, the positions, `rerun` and `dropped_at`.
        """
        dropped = None if self.dropped_at is None else self.dropped_at.tobytes()
        positions = self.token_positions().tobytes()
        return self.computed_with.tobytes(), positions, self.rerun, dropped

    @property
    def key(self) -> tuple:
        """Conditions with the same key are the same computation.

        Returns:
            `cache_key` with V.
        """
        return *self.cache_key, self.visible.tobytes()


ORDER = ("new", "text", "kv", "full")


def four_conditions(source: np.ndarray) -> list[Condition]:
    """Build New, Text, Kv and Full, in the order c_0, ..., c_3.

    Args:
        source: The `Source` of every token of the prompt.

    Returns:
        The four conditions, in the order of `ORDER`.
    """
    p, s, o, n = (source == value for value in Source)
    return [
        Condition("new", p | n, p),
        Condition("text", p | s | n, p | s),
        Condition("kv", p | s | n, p | s | o),
        Condition("full", p | s | o | n, p | s | o),
    ]


# Numbers of visible old tool responses. The policy of Cache Engineering shows 11 of them.
DEPTHS = (1, 4, 11)
# Tool responses that a rolling cache keeps, with the newest one: the policy of Cache
# Engineering. Its loss is measured against depth 11, which shows the same tokens.
ROLLING = (12,)


def latest_tool_responses(source: np.ndarray, turn: np.ndarray, k: int) -> np.ndarray:
    """Mark O_t^(k), the latest k old tool responses.

    All responses to one turn of the agent count as one, as in Cache Engineering.

    Args:
        source: The `Source` of every token of the prompt.
        turn: The turn of every token.
        k: The number of responses.

    Returns:
        A mask over the prompt. It has all old responses if there are fewer than k.
    """
    old = source == Source.OLD_TOOL
    turns = np.unique(turn[old])
    return old & np.isin(turn, turns[len(turns) - min(k, len(turns)) :])


def depth_conditions(source: np.ndarray, turn: np.ndarray) -> list[Condition]:
    """Build Kv with the latest k old tool responses visible (c_2^(k)).

    Args:
        source: The `Source` of every token of the prompt.
        turn: The turn of every token.

    Returns:
        One condition for every k in `DEPTHS`.
    """
    history = source != Source.NEW_TOOL
    base = source != Source.OLD_TOOL
    return [
        Condition(f"depth_{k}", base | latest_tool_responses(source, turn, k), history)
        for k in DEPTHS
    ]


def rolling_conditions(source: np.ndarray, turn: np.ndarray) -> list[Condition]:
    """Build the cache of a policy that keeps the latest k tool responses at every step.

    A response is dropped before the k-th response after it is processed. Tokens that
    follow never attend to it.

    Args:
        source: The `Source` of every token of the prompt.
        turn: The turn of every token.

    Returns:
        One condition for every k in `ROLLING`.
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
