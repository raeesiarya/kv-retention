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
    """

    name: str
    visible: np.ndarray
    computed_with: np.ndarray
    positions: np.ndarray | None = None
    rerun: bool = False

    def token_positions(self) -> np.ndarray:
        return np.arange(len(self.visible)) if self.positions is None else self.positions

    @property
    def cache_key(self) -> tuple:
        """Conditions with the same key share the forward pass over U."""
        return self.computed_with.tobytes(), self.token_positions().tobytes(), self.rerun

    @property
    def key(self) -> tuple:
        """Conditions with the same key are the same computation."""
        return *self.cache_key, self.visible.tobytes()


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
