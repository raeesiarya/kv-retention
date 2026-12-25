"""The estimators and the calibration quantities, with bootstrap intervals over trajectories.

The results compare the distributions of the action under two conditions, from independent
draws. Needs numpy only.

Every estimate is a function of sums over steps. The bootstrap resamples whole
trajectories, because the steps of one trajectory are not independent, and only has to
add up the sums of the trajectories it draws.
"""

import numpy as np

from kv_retention.actions.similarity import identical, word_similarity
from kv_retention.calibration.controls import POSITIONS, RANDOM

# How much closer to Full each part of the context brings the distribution of the action. The
# three sum to the distance of New.
PARTS = {
    "part_text": ("new", "text"),  # the text of the agent's own messages
    "part_cache": ("text", "kv"),  # what their cache holds of the old tool responses
    "part_responses": ("kv", "full"),  # the old tool responses themselves
}

# How two draws are compared, by the prefix of the estimates: the field of the condition and the
# similarity of all pairs. The first one is the main measure.
MEASURES = {
    "": ("actions", word_similarity),
    "exact_": ("actions", identical),
    "tool_": ("tools", identical),
}


def agreement(similarity: np.ndarray) -> float:
    """Estimate how similar two different draws are on average.

    This is an unbiased estimate of the sum of p(x) q(y) s(x, y) over all actions x and y. Pairs
    with the same index are left out, so that a condition can be compared with itself.

    Args:
        similarity: The similarity s of every draw from p, by row, to every one of as many draws
            from q.

    Returns:
        The mean similarity of the pairs.
    """
    draws = len(similarity)
    return (similarity.sum() - np.trace(similarity)) / (draws * (draws - 1))


def step_values(step: dict) -> dict[str, float]:
    """Compute what one step contributes to every sum.

    Args:
        step: A measured step.

    Returns:
        The values by name. Those that begin with an underscore are no estimates themselves.
    """
    conditions = step["conditions"]
    values = {"steps": 1.0}
    for prefix, (field, compare) in MEASURES.items():
        similarity = compare([x for c in conditions.values() for x in c[field]])
        ends = np.cumsum([len(c[field]) for c in conditions.values()])
        rows = dict(zip(conditions, np.split(np.arange(ends[-1]), ends[:-1]), strict=True))
        for name, own in rows.items():
            values[f"{prefix}self_{name}"] = agreement(similarity[np.ix_(own, own)])
            values[f"_{prefix}cross_{name}"] = agreement(similarity[np.ix_(own, rows["full"])])
        values[f"_{prefix}restore"] = agreement(similarity[np.ix_(rows["text"], rows["kv"])])
    for name, condition in conditions.items():
        malformed = [action[0] == "malformed" for action in condition["actions"]]
        values[f"malformed_{name}"] = np.mean(malformed)
        if name.startswith("depth_"):
            k = name.removeprefix("depth_")
            values[f"restored_{k}"] = step["restored"][k]
    values["_old"] = step["tokens"]["O"]
    values["_harness"] = step["harness_tokens_in_old"]
    values["_tokens"] = sum(step["tokens"].values())
    return values


def derive(total: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Compute all estimates from the sums over steps.

    Args:
        total: The sums of the values from `step_values`, one entry per resample.

    Returns:
        The estimates by name, which are NaN where they are undefined.
    """
    mean = {name: value / total["steps"] for name, value in total.items()}
    result = {name: x for name, x in mean.items() if name != "steps" and name[0] != "_"}

    def ratio(a, b):
        """Divide where the denominator is positive.

        Args:
            a: The numerators.
            b: The denominators.

        Returns:
            The ratios, which are NaN where they are undefined.
        """
        return np.divide(a, b, out=np.full(np.shape(b), np.nan), where=b > 1e-12)

    # The distributions of the action under a condition and under Full
    for prefix in MEASURES:
        for name in [
            n.removeprefix(f"_{prefix}cross_") for n in mean if n.startswith(f"_{prefix}cross_")
        ]:
            own = (mean[f"{prefix}self_{name}"] + mean[f"{prefix}self_full"]) / 2
            cross = mean[f"_{prefix}cross_{name}"]
            result[f"{prefix}distance_{name}"] = own - cross
            result[f"{prefix}overlap_{name}"] = ratio(cross, own)
        distance = f"{prefix}distance_"
        # The same distance between Text and Kv, the error of a restore by causal prefill
        own = (mean[f"{prefix}self_text"] + mean[f"{prefix}self_kv"]) / 2
        result[f"{prefix}nu_distance"] = own - mean[f"_{prefix}restore"]
        for part, (without, with_) in PARTS.items():
            result[prefix + part] = result[distance + without] - result[distance + with_]
        result[f"{prefix}control_distance"] = result[distance + RANDOM] - result[distance + "kv"]
        result[f"{prefix}position_distance"] = (
            result[distance + POSITIONS] - result[distance + "text"]
        )
        for name, same in _without_earlier_drops(mean):
            if distance + name in result:
                result[f"{prefix}loss_distance_{name}"] = (
                    result[distance + name] - result[distance + same]
                )

    result["pi_old"] = ratio(total["_old"], total["_tokens"])
    result["pi_old_without_harness"] = ratio(total["_old"] - total["_harness"], total["_tokens"])
    return result


def _without_earlier_drops(names) -> list[tuple[str, str]]:
    """Pair every rolling cache with the condition that dropped nothing before this step.

    Both show the same tokens. A rolling cache of k responses includes the newest one, which is
    not an old one.

    Args:
        names: The names of the values from `step_values`.

    Returns:
        The names of the rolling cache and of the other condition, for every pair that was measured.
    """
    measured = {n.removeprefix("malformed_") for n in names if n.startswith("malformed_")}
    pairs = []
    for name in sorted(n for n in measured if n.startswith("rolling_")):
        old = int(name.removeprefix("rolling_")) - 1
        same = f"depth_{old}" if old else "kv"
        if same in measured:
            pairs.append((name, same))
    return pairs


def estimate(
    steps: list[dict], resamples: int = 10_000, level: float = 0.95, seed: int = 0
) -> dict:
    """Compute every estimate with its percentile interval.

    Quantities that some of the steps do not have are left out.

    Args:
        steps: The measured steps.
        resamples: The number of bootstrap resamples.
        level: The coverage of the intervals.
        seed: The seed of the bootstrap.

    Returns:
        The number of `steps` and `trajectories`, and the `estimates` with their `interval`. The
        interval is None for fewer than two trajectories, and if the estimate is undefined in
        more than 1 % of the resamples.
    """
    if not steps:
        return {"steps": 0, "trajectories": 0, "estimates": {}}
    values = [step_values(step) for step in steps]
    names = [name for name in values[0] if all(name in v for v in values)]
    tasks = sorted({step["task"] for step in steps})
    row = {task: i for i, task in enumerate(tasks)}
    sums = np.zeros((len(tasks), len(names)))
    for step, value in zip(steps, values, strict=True):
        sums[row[step["task"]]] += [value[name] for name in names]
    points = derive(dict(zip(names, sums.sum(0), strict=True)))
    random = np.random.default_rng(seed)
    weights = random.multinomial(len(tasks), np.full(len(tasks), 1 / len(tasks)), resamples)
    replicates = derive(dict(zip(names, (weights @ sums).T, strict=True)))
    tail = (1 - level) / 2
    estimates = {}
    for name, point in points.items():
        finite = replicates[name][np.isfinite(replicates[name])]
        interval = None
        if len(tasks) > 1 and len(finite) >= 0.99 * resamples:
            interval = [float(x) for x in np.quantile(finite, [tail, 1 - tail])]
        value = float(point) if np.isfinite(point) else None
        estimates[name] = {"estimate": value, "interval": interval}
    return {"steps": len(steps), "trajectories": len(tasks), "estimates": estimates}
