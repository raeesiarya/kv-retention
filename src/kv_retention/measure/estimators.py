"""The estimators and the calibration quantities, with bootstrap intervals over
trajectories. Needs numpy only.

The main results compare the distributions of the action under two conditions, which needs
independent draws only. The states of single draws (Eq. 6, 8 and 9) need shared noise, and
are left out for results without it.

Every estimate is a function of sums over steps. The bootstrap resamples whole
trajectories, because the steps of one trajectory are not independent, and only has to
add up the sums of the trajectories it draws.
"""

import json

import numpy as np

from kv_retention.cache.conditions import ORDER
from kv_retention.calibration.controls import IDENTITY, POSITIONS, RANDOM

STATES = ("reflex", "written", "latent", "raw")
# How much closer to Full each part of the context brings the distribution of the action. The
# three sum to the distance of New.
PARTS = {
    "part_text": ("new", "text"),  # the text of the agent's own messages
    "part_cache": ("text", "kv"),  # what their cache holds of the old tool responses
    "part_responses": ("kv", "full"),  # the old tool responses themselves
}
MIXED = ("near_", "far_", "upper_", "lower_", "full_layers", "window_layers")


def state_distribution(agreement: np.ndarray) -> np.ndarray:
    """Z_0..Z_3 of one step (Eq. 6), from e_j^(b) as an array of conditions by draws."""
    first = np.argmax(agreement, axis=0)  # Full agrees with itself, so there is always one
    return np.bincount(first, minlength=4) / agreement.shape[1]


def violates_nesting(agreement: np.ndarray) -> np.ndarray:
    """For every draw: one of c_0, c_1, c_2 agrees and a later one does not."""
    return (np.maximum.accumulate(agreement, axis=0) & ~agreement).any(axis=0)


def depths(conditions) -> list[str]:
    """The names of the depth conditions, from no visible tool response to all of them."""
    middle = sorted((c for c in conditions if c.startswith("depth_")), key=lambda c: int(c[6:]))
    return ["kv", *middle, "full"] if middle else []


def depth_of_draws(agreement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For every draw, the index of the first depth that agrees with Full, and of the first
    depth from which all larger ones agree too. `agreement` is depths by draws.

    The first can be a chance agreement, so it is a lower end. The second is an upper end.
    If the two are far apart, the depth is not well defined.
    """
    lasting = np.logical_and.accumulate(agreement[::-1], axis=0)[::-1]
    return np.argmax(agreement, axis=0), np.argmax(lasting, axis=0)


def matches(a: list, b: list) -> float:
    """How often two draws with independent noise give the same action: an unbiased estimate
    of the sum of p(x) q(x) over all actions x. Pairs of the same draw share their noise
    and are left out."""
    equal = np.array([[x == y for y in b] for x in a])
    return (equal.sum() - np.trace(equal)) / (len(a) * (len(a) - 1))


def restore_error(step: dict, key: str = "actions") -> tuple[float, float]:
    """ν(t), the share of draws in which Text and Kv give different actions (Eq. 11), and
    half the squared distance between their distributions, which chance does not inflate."""
    text, kv = ([json.dumps(x) for x in step["conditions"][n][key]] for n in ("text", "kv"))
    nu = float(np.mean([a != b for a, b in zip(text, kv, strict=True)]))
    if len(kv) < 2:
        return nu, float("nan")
    own = (matches(text, text) + matches(kv, kv)) / 2
    return nu, float(own - matches(text, kv))


def coupled_values(step: dict) -> dict[str, float]:
    """The contributions of single draws under shared noise."""
    conditions = step["conditions"]
    e = {name: np.array(c["agreement"], dtype=bool) for name, c in conditions.items()}
    # Weaker than Eq. 4: the same tools, with any arguments.
    tools = {
        name: np.array(
            [a == b for a, b in zip(c["tools"], conditions["full"]["tools"], strict=True)]
        )
        for name, c in conditions.items()
    }
    values = {}
    for prefix, agreement in (("", e), ("tool_", tools)):
        four = np.stack([agreement[name] for name in ORDER])
        if not four[3].all():
            raise ValueError("Full must agree with itself")
        shares = state_distribution(four)
        values |= {prefix + s: z for s, z in zip(STATES, shares, strict=True)}
        values |= {f"{prefix}E_{name}": x.mean() for name, x in agreement.items()}
    values["nu"] = restore_error(step)[0]
    values["tool_nu"] = restore_error(step, "tools")[0]
    for name, condition in conditions.items():
        values[f"alpha_{name}"] = np.mean(condition["token_agreement"])
    values["eta"] = violates_nesting(np.stack([e[name] for name in ORDER])).mean()
    if names := depths(conditions):
        short = [name.removeprefix("depth_") for name in names]
        restored = [0, *(step["restored"][k] for k in short[1:])]
        found = depth_of_draws(np.stack([e[name] for name in names]))
        for kind, index in zip(("first", "lasting"), found, strict=True):
            share = np.bincount(index, minlength=len(names)) / len(index)
            values |= {f"depth_{kind}_{k}": x for k, x in zip(short, share, strict=True)}
            values[f"phi_{kind}"] = share @ restored  # Eq. 10
    return values


def step_values(step: dict) -> dict[str, float]:
    """What one step contributes to every sum."""
    conditions = step["conditions"]
    values = {"steps": 1.0}
    if "agreement" in conditions["full"]:
        values |= coupled_values(step)
    if len(conditions["full"]["actions"]) > 1:
        for prefix, key in (("", "actions"), ("tool_", "tools")):
            values[f"{prefix}nu_distance"] = restore_error(step, key)[1]
            drawn = {name: [json.dumps(x) for x in c[key]] for name, c in conditions.items()}
            for name, actions in drawn.items():
                values[f"{prefix}self_{name}"] = matches(actions, actions)
                values[f"_{prefix}cross_{name}"] = matches(actions, drawn["full"])
    for name, condition in conditions.items():
        malformed = [action[0] == "malformed" for action in condition["actions"]]
        values[f"malformed_{name}"] = np.mean(malformed)
    for name in depths(conditions)[1:]:
        k = name.removeprefix("depth_")
        values[f"restored_{k}"] = step["restored"][k]
    values["_old"] = step["tokens"]["O"]
    values["_harness"] = step["harness_tokens_in_old"]
    values["_tokens"] = sum(step["tokens"].values())
    return values


def derive(total: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """All estimates from the sums over steps."""
    mean = {name: value / total["steps"] for name, value in total.items()}
    result = {name: x for name, x in mean.items() if name != "steps" and name[0] != "_"}

    def ratio(a, b):
        """a / b where b is positive. Otherwise the ratio is undefined."""
        return np.divide(a, b, out=np.full(np.shape(b), np.nan), where=b > 1e-12)

    # The distributions of the action under a condition and under Full, without the coupling
    for prefix in ("", "tool_"):
        for name in [
            n.removeprefix(f"_{prefix}cross_") for n in mean if n.startswith(f"_{prefix}cross_")
        ]:
            own = (mean[f"{prefix}self_{name}"] + mean[f"{prefix}self_full"]) / 2
            cross = mean[f"_{prefix}cross_{name}"]
            result[f"{prefix}distance_{name}"] = own - cross
            result[f"{prefix}overlap_{name}"] = ratio(cross, own)
        distance = f"{prefix}distance_"
        if f"{distance}full" not in result:
            continue  # a single draw has no distribution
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

    result["pi_old"] = ratio(total["_old"], total["_tokens"])  # Eq. 10
    result["pi_old_without_harness"] = ratio(total["_old"] - total["_harness"], total["_tokens"])
    if "E_full" not in mean:
        return result

    gain = mean["E_kv"] - mean["E_text"]
    result["gamma"] = ratio(gain, 1 - mean["E_text"])  # Eq. 9
    result["epsilon"] = 1 - mean[f"E_{IDENTITY}"]
    result["delta"] = mean["E_kv"] - mean[f"E_{RANDOM}"]
    result["position_change"] = mean[f"E_{POSITIONS}"] - mean["E_text"]
    result["gain_kv"] = gain
    for name, same in _without_earlier_drops(mean):
        result[f"loss_{name}"] = mean[f"E_{same}"] - mean[f"E_{name}"]
    for name in [n[2:] for n in mean if n.startswith("E_") and n[2:].startswith(MIXED)]:
        result[f"gain_{name}"] = mean[f"E_{name}"] - mean["E_text"]
        result[f"recovered_{name}"] = ratio(result[f"gain_{name}"], gain)
    return result


def _without_earlier_drops(names) -> list[tuple[str, str]]:
    """Every rolling cache, with the condition that shows the same tokens and dropped none
    before this step. A rolling cache of k responses includes the newest one, which is not
    an old one."""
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
    """Every estimate with its percentile interval. The interval is None for fewer than two
    trajectories, and if the estimate is undefined in more than 1 % of the resamples.

    Quantities that some of the steps do not have are left out."""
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
