"""The estimators (Eq. 6, 8, 9 and 10) and the calibration quantities, with bootstrap
intervals over trajectories. Needs numpy only.

Every estimate is a function of sums over steps. The bootstrap resamples whole
trajectories, because the steps of one trajectory are not independent, and only has to
add up the sums of the trajectories it draws.
"""

import numpy as np

from kv_retention.cache.conditions import ORDER
from kv_retention.calibration.controls import IDENTITY, POSITIONS, RANDOM

STATES = ("reflex", "written", "latent", "raw")
SUMS = (
    "steps",
    *STATES,
    *(f"E_{name}" for name in (*ORDER, IDENTITY, RANDOM, POSITIONS)),
    *(f"alpha_{name}" for name in ORDER),
    *(f"malformed_{name}" for name in ORDER),
    "eta",
    "old_tokens",
    "harness_tokens",
    "tokens",
)


def state_distribution(agreement: np.ndarray) -> np.ndarray:
    """Z_0..Z_3 of one step (Eq. 6), from e_j^(b) as an array of conditions by draws."""
    first = np.argmax(agreement, axis=0)  # Full agrees with itself, so there is always one
    return np.bincount(first, minlength=4) / agreement.shape[1]


def violates_nesting(agreement: np.ndarray) -> np.ndarray:
    """For every draw: one of c_0, c_1, c_2 agrees and a later one does not."""
    return (np.maximum.accumulate(agreement, axis=0) & ~agreement).any(axis=0)


def step_sums(step: dict) -> np.ndarray:
    """The contribution of one step to every sum."""
    conditions = step["conditions"]
    e = {name: np.array(c["agreement"], dtype=bool) for name, c in conditions.items()}
    four = np.stack([e[name] for name in ORDER])
    if not four[3].all():
        raise ValueError("Full must agree with itself")
    values = {"steps": 1.0} | dict(zip(STATES, state_distribution(four), strict=True))
    values |= {f"E_{name}": e[name].mean() for name in (*ORDER, IDENTITY, RANDOM, POSITIONS)}
    for name in ORDER:
        values[f"alpha_{name}"] = np.mean(conditions[name]["token_agreement"])
        malformed = [action[0] == "malformed" for action in conditions[name]["actions"]]
        values[f"malformed_{name}"] = np.mean(malformed)
    values["eta"] = violates_nesting(four).mean()
    values["old_tokens"] = step["tokens"]["O"]
    values["harness_tokens"] = step["harness_tokens_in_old"]
    values["tokens"] = sum(step["tokens"].values())
    return np.array([values[name] for name in SUMS], dtype=float)


def derive(sums: np.ndarray) -> dict[str, np.ndarray]:
    """All estimates from the sums, which are in the last dimension."""
    total = {name: sums[..., i] for i, name in enumerate(SUMS)}
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = {name: value / total["steps"] for name, value in total.items()}
        result = {name: mean[name] for name in (*STATES, *SUMS[5:]) if "tokens" not in name}
        # Eq. 9. Undefined if Text always agrees with Full.
        result["gamma"] = np.where(
            mean["E_text"] < 1, (mean["E_kv"] - mean["E_text"]) / (1 - mean["E_text"]), np.nan
        )
        result["pi_old"] = total["old_tokens"] / total["tokens"]  # Eq. 10
        without = total["old_tokens"] - total["harness_tokens"]
        result["pi_old_without_harness"] = without / total["tokens"]
    result["epsilon"] = 1 - mean[f"E_{IDENTITY}"]
    result["delta"] = mean["E_kv"] - mean[f"E_{RANDOM}"]
    result["position_change"] = mean[f"E_{POSITIONS}"] - mean["E_text"]
    return result


def estimate(
    steps: list[dict], resamples: int = 10_000, level: float = 0.95, seed: int = 0
) -> dict:
    """Every estimate with its percentile interval. The interval is None for fewer than two
    trajectories, and if the estimate is undefined in more than 1 % of the resamples."""
    if not steps:
        return {"steps": 0, "trajectories": 0, "estimates": {}}
    tasks = sorted({step["task"] for step in steps})
    row = {task: i for i, task in enumerate(tasks)}
    sums = np.zeros((len(tasks), len(SUMS)))
    for step in steps:
        sums[row[step["task"]]] += step_sums(step)
    points = derive(sums.sum(0))
    random = np.random.default_rng(seed)
    weights = random.multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), resamples)
    replicates = derive(weights @ sums)
    tail = (1 - level) / 2
    estimates = {}
    for name, point in points.items():
        values = replicates[name][np.isfinite(replicates[name])]
        interval = None
        if len(tasks) > 1 and len(values) >= 0.99 * resamples:
            interval = [float(x) for x in np.quantile(values, [tail, 1 - tail])]
        value = float(point) if np.isfinite(point) else None
        estimates[name] = {"estimate": value, "interval": interval}
    return {"steps": len(steps), "trajectories": len(tasks), "estimates": estimates}
