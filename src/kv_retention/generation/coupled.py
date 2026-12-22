"""Generation under shared noise (Eq. 3) and token-level agreement (Eq. 5)."""

from collections.abc import Collection

import numpy as np
import torch

from kv_retention.cache.restricted import State
from kv_retention.generation.sampler import Sampler, Sampling, SharedNoise

# Rows of logits that are held at once in a teacher-forced pass.
LOGIT_ROWS = 256


def generate(
    state: State,
    visible_ids: np.ndarray,
    first_position: int,
    sampling: Sampling,
    noise: SharedNoise,
    draw: int,
    stop_ids: Collection[int],
    max_tokens: int,
) -> list[int]:
    """Generate one output. The state is restored afterwards.

    The first generated token has the position `first_position`, which is the length of the
    recorded prompt under every condition. The stop token is part of the output.
    """
    length, logits = len(state), state.logits
    sampler = Sampler(sampling, visible_ids, len(logits), logits.device)
    output: list[int] = []
    while len(output) < max_tokens:
        gumbel = torch.from_numpy(noise(draw, len(output))).to(logits.device)
        token = int((sampler.log_probabilities(state.logits) + gumbel).argmax())
        output.append(token)
        sampler.accept(token)
        if token in stop_ids or len(output) == max_tokens:
            break
        state.append([token], [first_position + len(output) - 1])
    state.truncate(length)
    state.logits = logits
    return output


def forced_log_probabilities(
    state: State,
    visible_ids: np.ndarray,
    first_position: int,
    sampling: Sampling,
    output: list[int],
) -> np.ndarray:
    """log q_j(a_m | a_<m) for every token of a given output. The state is restored."""
    length, logits = len(state), state.logits
    sampler = Sampler(sampling, visible_ids, len(logits), logits.device)
    values = []

    def score(row: torch.Tensor) -> None:
        token = output[len(values)]
        values.append(float(sampler.log_probabilities(row)[token]))
        sampler.accept(token)

    score(logits)
    for start in range(0, len(output) - 1, LOGIT_ROWS):
        part = output[start : min(start + LOGIT_ROWS, len(output) - 1)]
        positions = np.arange(len(part)) + first_position + start
        for row in state.append(part, positions, all_logits=True):
            score(row)
    state.truncate(length)
    state.logits = logits
    return np.array(values)


def token_agreement(log_q: np.ndarray, log_q_full: np.ndarray) -> float:
    """α_j(t): the probability that condition j reproduces an output of Full (Eq. 5).

    A token that Full sampled can have probability 0 in its own teacher-forced pass, if it
    is at the edge of the truncation and rounding moves the edge. Its factor is 1.
    """
    with np.errstate(invalid="ignore"):
        ratio = np.where(np.isneginf(log_q_full), 0.0, log_q - log_q_full)
    return float(np.exp(np.minimum(ratio, 0.0).sum()))
