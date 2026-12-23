"""Model calls without a model, to store and to read."""

import numpy as np

from kv_retention.trajectories.store import ModelCall, load_trajectory, save_call


def make_call(index, turns, error=None):
    """Create a model call whose context has some turns.

    Args:
        index: The index of the call.
        turns: The number of turns in its context.
        error: The error of a call without a partition.

    Returns:
        The call.
    """
    size = 0 if error else turns + 3
    return ModelCall(
        index=index,
        started=10.0 * index,
        ended=10.0 * index + 4,
        request={"messages": [{"role": "user", "content": "blåbær"}]},
        response={"id": "x"},
        sampling={"temperature": 0.7},
        prompt_ids=np.arange(size, dtype=np.int32),
        output_ids=np.array([5, 6], dtype=np.int32),
        source=np.zeros(size, dtype=np.uint8),
        turn=np.minimum(np.arange(size, dtype=np.int32) - 1, turns - 1),
        harness=np.arange(size) % 2 == 1,
        error=error,
    )


def save(directory, *calls):
    """Store calls as one trajectory, and read it again.

    Args:
        directory: Directory of the trajectory.
        *calls: The calls.

    Returns:
        The trajectory.
    """
    for call in calls:
        save_call(directory, call)
    return load_trajectory(directory)
