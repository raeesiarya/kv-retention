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
    """

    name: str
    visible: np.ndarray
    computed_with: np.ndarray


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
