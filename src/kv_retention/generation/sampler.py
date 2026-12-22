"""The sampling distribution q_j, as vLLM computes it, and the shared Gumbel noise."""

import hashlib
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
    """The distribution q_j(· | y_<m) of one condition, for one output.

    The penalties depend on the tokens that precede the output. These are the visible
    tokens V of the condition. If a penalty saw the tokens that a condition removes, it
    would pass information about them around the cache.
    """

    def __init__(self, sampling: Sampling, visible_ids: np.ndarray, vocabulary: int, device):
        self.sampling = sampling
        self.in_prompt = torch.zeros(vocabulary, dtype=torch.bool, device=device)
        self.in_prompt[torch.as_tensor(visible_ids, dtype=torch.long, device=device)] = True
        self.counts = torch.zeros(vocabulary, dtype=torch.float32, device=device)

    def accept(self, token: int) -> None:
        """Add a token to the output."""
        self.counts[token] += 1

    def log_probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        """log q_j for the next token. Tokens that the truncation removes have -inf."""
        s = self.sampling
        logits = logits.float()
        in_output = self.counts > 0
        if s.repetition_penalty != 1.0:
            scaled = torch.where(
                logits > 0, logits / s.repetition_penalty, logits * s.repetition_penalty
            )
            logits = torch.where(self.in_prompt | in_output, scaled, logits)
        logits = logits - s.frequency_penalty * self.counts - s.presence_penalty * in_output
        if s.temperature < GREEDY_BELOW:
            greedy = torch.full_like(logits, -torch.inf)
            greedy[logits.argmax()] = 0.0
            return greedy
        logits = logits / max(s.temperature, MINIMAL_TEMPERATURE)
        if s.min_p > 0:
            threshold = logits.max() + np.log(s.min_p)
            logits = logits.masked_fill(logits < threshold, -torch.inf)
        if 0 < s.top_k < len(logits):
            logits = logits.masked_fill(logits < logits.topk(s.top_k).values[-1], -torch.inf)
        if s.top_p < 1:
            ordered, index = logits.sort()
            removed = ordered.softmax(-1).cumsum(-1) <= 1 - s.top_p
            removed[-1] = False
            logits = logits.masked_fill(removed.scatter(0, index, removed), -torch.inf)
        return logits.log_softmax(-1)


class SharedNoise:
    """The noise ω_b of Eq. 3: standard Gumbel variables for every token position m and
    every vocabulary entry.

    A value depends only on the step, the seed, b and m. All conditions of a step
    therefore see the same noise, on every machine and in every order of evaluation.
    """

    def __init__(self, step: str, seed: int, vocabulary: int) -> None:
        digest = hashlib.sha256(f"{seed}/{step}".encode()).digest()
        self.entropy = int.from_bytes(digest[:16], "big")
        self.vocabulary = vocabulary

    def __call__(self, draw: int, position: int) -> np.ndarray:
        sequence = np.random.SeedSequence(self.entropy, spawn_key=(draw, position))
        generator = np.random.Generator(np.random.PCG64(sequence))
        return generator.gumbel(size=self.vocabulary).astype(np.float32)
