"""Generation under shared noise (Eq. 3) and token-level agreement (Eq. 5)."""

from collections.abc import Collection, Sequence

import numpy as np
import torch

from kv_retention.cache.restricted import State
from kv_retention.generation.sampler import Sampler, Sampling, SharedNoise

# Rows of logits that are held at once in a teacher-forced pass.
LOGIT_ROWS = 128


@torch.inference_mode()
def generate(
    state: State,
    visible_ids: np.ndarray,
    first_position: int,
    sampling: Sampling,
    noise: SharedNoise,
    draws: Sequence[int],
    stop_ids: Collection[int],
    max_tokens: int,
) -> list[list[int]]:
    """Generate one output for every draw. The state is restored afterwards.

    All outputs are generated at the same time and share the cache of the prompt. The first
    generated token has the position `first_position`. The stop token is part of the output.
    """
    length, logits = len(state), state.logits
    vocabulary, device = len(logits), logits.device
    sampler = Sampler(sampling, visible_ids, vocabulary, device)
    outputs: list[list[int]] = [[] for _ in draws]
    active = list(range(len(draws)))
    counts = torch.zeros(len(draws), vocabulary, device=device)
    rows = logits.expand(len(draws), -1)
    for m in range(max_tokens):
        gumbel = noise([draws[i] for i in active], m)
        tokens = (sampler.log_probabilities(rows, counts) + gumbel).argmax(-1)
        counts[torch.arange(len(active), device=device), tokens] += 1
        tokens = tokens.tolist()
        for i, token in zip(active, tokens, strict=True):
            outputs[i].append(token)
        running = [r for r, token in enumerate(tokens) if token not in stop_ids]
        if not running or m + 1 == max_tokens:
            break
        if len(running) < len(active):
            active = [active[r] for r in running]
            tokens = [tokens[r] for r in running]
            counts = counts[running]
            state.drop_other_owners(active)
        rows = state.append(tokens, [first_position + m] * len(active), owners=active)
    state.truncate(length)
    state.logits = logits
    return outputs


@torch.inference_mode()
def forced_log_probabilities(
    state: State,
    visible_ids: np.ndarray,
    first_position: int,
    sampling: Sampling,
    output: list[int],
) -> np.ndarray:
    """log q_j(a_m | a_<m) for every token of a given output. The state is restored."""
    length, logits = len(state), state.logits
    vocabulary, device = len(logits), logits.device
    sampler = Sampler(sampling, visible_ids, vocabulary, device)
    before = torch.zeros(vocabulary, device=device)  # counts of a_<m
    values = []

    def score(rows: torch.Tensor, start: int) -> None:
        nonlocal before
        tokens = torch.tensor(output[start : start + len(rows)], device=device)
        steps = torch.zeros(len(rows) + 1, vocabulary, device=device)
        steps[0] = before
        steps[torch.arange(1, len(rows) + 1, device=device), tokens] = 1
        counts = steps.cumsum(0)
        before = counts[-1]
        log_q = sampler.log_probabilities(rows, counts[:-1])
        values.append(log_q.gather(-1, tokens[:, None])[:, 0].cpu().numpy())

    score(logits[None], 0)
    for start in range(0, len(output) - 1, LOGIT_ROWS):
        part = output[start : min(start + LOGIT_ROWS, len(output) - 1)]
        positions = np.arange(len(part)) + first_position + start
        score(state.append(part, positions, all_logits=True), start + 1)
    state.truncate(length)
    state.logits = logits
    return np.concatenate(values).astype(np.float64)


def token_agreement(log_q: np.ndarray, log_q_full: np.ndarray) -> float:
    """α_j(t): the probability that condition j reproduces an output of Full (Eq. 5).

    A token that Full sampled can have probability 0 in its own teacher-forced pass, if it
    is at the edge of the truncation and rounding moves the edge. Its factor is 1.
    """
    with np.errstate(invalid="ignore"):
        ratio = np.where(np.isneginf(log_q_full), 0.0, log_q - log_q_full)
    return float(np.exp(np.minimum(ratio, 0.0).sum()))
