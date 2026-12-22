"""The sampling distribution q_j, as vLLM computes it, and the shared Gumbel noise."""

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

GREEDY_BELOW = 1e-5  # as in vLLM
MINIMAL_TEMPERATURE = 1e-2


@dataclass(frozen=True)
class Sampling:
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0  # 0 or -1 for all tokens
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0

    @classmethod
    def from_recorded(cls, sampling: dict) -> "Sampling":
        """From the settings stored with a model call."""
        if sampling.get("stop"):
            raise NotImplementedError("stop strings are not supported")
        return cls(**{k: v for k, v in sampling.items() if k in cls.__dataclass_fields__})


class Sampler:
    """The distribution q_j(· | y_<m) of one condition.

    The penalties depend on the tokens that precede the output. These are the visible
    tokens V of the condition. If a penalty saw the tokens that a condition removes, it
    would pass information about them around the cache.
    """

    def __init__(self, sampling: Sampling, visible_ids: np.ndarray, vocabulary: int, device):
        self.sampling = sampling
        self.in_prompt = torch.zeros(vocabulary, dtype=torch.bool, device=device)
        self.in_prompt[torch.as_tensor(visible_ids, dtype=torch.long, device=device)] = True

    def log_probabilities(self, logits: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        """log q_j for the next token, one row per output. `counts` holds how often every
        token occurs in the output so far. Tokens that the truncation removes have -inf."""
        s = self.sampling
        logits = logits.float()
        in_output = counts > 0
        if s.repetition_penalty != 1.0:
            scaled = torch.where(
                logits > 0, logits / s.repetition_penalty, logits * s.repetition_penalty
            )
            logits = torch.where(self.in_prompt | in_output, scaled, logits)
        if s.frequency_penalty or s.presence_penalty:
            logits = logits - s.frequency_penalty * counts - s.presence_penalty * in_output
        if s.temperature < GREEDY_BELOW:
            greedy = torch.full_like(logits, -torch.inf)
            return greedy.scatter(-1, logits.argmax(-1, keepdim=True), 0.0)
        logits = logits / max(s.temperature, MINIMAL_TEMPERATURE)
        if s.min_p > 0:
            threshold = logits.amax(-1, keepdim=True) + math.log(s.min_p)
            logits = logits.masked_fill(logits < threshold, -torch.inf)
        if 0 < s.top_k < logits.shape[-1]:
            threshold = logits.topk(s.top_k, dim=-1).values[..., -1:]
            logits = logits.masked_fill(logits < threshold, -torch.inf)
        if s.top_p < 1:
            ordered, index = logits.sort(dim=-1)
            removed = ordered.softmax(-1).cumsum(-1) <= 1 - s.top_p
            removed[..., -1] = False
            removed = torch.zeros_like(removed).scatter(-1, index, removed)
            logits = logits.masked_fill(removed, -torch.inf)
        return logits.log_softmax(-1)


def _signed(value: int) -> int:
    """The int64 with the bits of an unsigned 64-bit integer."""
    value %= 1 << 64
    return value - (1 << 64) if value >= 1 << 63 else value


def _shift(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Logical right shift of int64."""
    return (x >> bits) & ((1 << (64 - bits)) - 1)


def splitmix64(seeds: torch.Tensor, count: int) -> torch.Tensor:
    """The first `count` outputs of the SplitMix64 generator for every seed. It uses
    integers only, so the result is the same on every device."""
    steps = torch.arange(1, count + 1, dtype=torch.int64, device=seeds.device)
    x = seeds[:, None] + steps * _signed(0x9E3779B97F4A7C15)
    x = (x ^ _shift(x, 30)) * _signed(0xBF58476D1CE4E5B9)
    x = (x ^ _shift(x, 27)) * _signed(0x94D049BB133111EB)
    return x ^ _shift(x, 31)


class SharedNoise:
    """The noise ω_b of Eq. 3: standard Gumbel variables for every token position m and
    every vocabulary entry.

    A value depends only on the step, the seed, b and m. All conditions of a step
    therefore see the same noise, in every order of evaluation and on every device, up to
    the rounding of the logarithm.
    """

    def __init__(self, step: str, seed: int, vocabulary: int, device="cpu") -> None:
        self.name, self.vocabulary, self.device = f"{seed}/{step}", vocabulary, device

    def _seed(self, draw: int, position: int) -> int:
        digest = hashlib.sha256(f"{self.name}/{draw}/{position}".encode()).digest()
        return _signed(int.from_bytes(digest[:8], "big"))

    def __call__(self, draws: Sequence[int], position: int) -> torch.Tensor:
        """The noise at one position, with one row per draw."""
        seeds = torch.tensor([self._seed(b, position) for b in draws], device=self.device)
        # 53 random bits. Small uniform values, which become large noise, keep a relative
        # precision of 24 bits as float32, so the upper tail is not cut off.
        uniform = (_shift(splitmix64(seeds, self.vocabulary), 11).float() + 0.5) * 2.0**-53
        exponential = -torch.log1p(-uniform.clamp(max=1 - 2.0**-24))
        return -torch.log(exponential)
