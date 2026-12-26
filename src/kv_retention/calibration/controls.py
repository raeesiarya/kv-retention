"""The conditions of the calibration checks that run on the recorded steps."""

import numpy as np

from kv_retention.cache.conditions import Condition
from kv_retention.trajectories.partition import Source

IDENTITY = "full_again"
POSITIONS = "text_contiguous"


def control_conditions(source: np.ndarray) -> list[Condition]:
    """Build the conditions for identity and positions.

    Args:
        source: The `Source` of every token of the prompt.

    Returns:
        The conditions `IDENTITY` and `POSITIONS`.
    """
    p, s, o, n = (source == value for value in Source)
    history = p | s | o
    text = p | s | n
    return [
        Condition(IDENTITY, history | n, history, rerun=True),
        # Tokens outside of Text are not processed, so their positions do not matter.
        Condition(POSITIONS, text, p | s, positions=np.maximum(np.cumsum(text) - 1, 0)),
    ]
