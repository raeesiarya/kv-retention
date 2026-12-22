"""The conditions of the calibration checks that run on the recorded steps."""

import numpy as np

from kv_retention.cache.conditions import Condition
from kv_retention.trajectories.partition import Source

IDENTITY = "full_again"
RANDOM = "random_control"
POSITIONS = "text_contiguous"


def control_conditions(source: np.ndarray, random: np.random.Generator) -> list[Condition]:
    """The conditions for (i) identity, (ii) random control and (iv) positions.

    Nesting (iii) follows from the four conditions, and the known states (v) have tasks of
    their own.
    """
    p, s, o, n = (source == value for value in Source)
    history = p | s | o
    # As many tokens as Kv drops, chosen uniformly from the agent's messages and the old
    # tool responses.
    dropped = random.choice(np.flatnonzero(s | o), size=int(o.sum()), replace=False)
    kept = history | n
    kept[dropped] = False
    text = p | s | n
    return [
        Condition(IDENTITY, history | n, history, rerun=True),
        Condition(RANDOM, kept, history),
        # Tokens outside of Text are not processed, so their positions do not matter.
        Condition(POSITIONS, text, p | s, positions=np.maximum(np.cumsum(text) - 1, 0)),
    ]
