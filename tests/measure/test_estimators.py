import numpy as np
import pytest

from kv_retention.measure.estimators import agreement, estimate
from tests.measured import make_step


def estimates(*steps, **options):
    """Estimate everything, without the intervals.

    Args:
        *steps: The measured steps.
        **options: More arguments of `estimate`.

    Returns:
        The estimates by name.
    """
    return {k: v["estimate"] for k, v in estimate(list(steps), **options)["estimates"].items()}


def test_memory_by_hand():
    """Compute the share of old tool responses over all steps together."""
    tokens = {"P": 10, "S": 20, "O": 160, "N": 10}
    values = estimates(make_step("a"), make_step("b", more={"tokens": tokens}))
    assert values["pi_old"] == pytest.approx(220 / 300)
    assert values["pi_old_without_harness"] == pytest.approx(180 / 300)


def test_what_is_undefined():
    """Give no estimate without repeated actions, and no interval for one trajectory."""
    # Full never repeats an action, and nor does Kv.
    result = estimate([make_step(t, full="ab", kv="cd") for t in "xy"])["estimates"]
    assert result["overlap_kv"] == {"estimate": None, "interval": None}
    assert estimate([make_step("a")])["estimates"]["distance_kv"]["interval"] is None
    assert estimate([])["steps"] == 0


def test_bootstrap_covers_the_truth_when_steps_are_dependent():
    """The interval over trajectories has its nominal coverage.

    The steps of a trajectory have almost the same distance.
    """
    random = np.random.default_rng(0)
    covered = 0
    for repetition in range(200):
        steps = []
        for task in range(40):
            p = random.beta(0.5, 0.5)  # E[p^2] = 0.375
            for _ in range(random.integers(3, 8)):
                kv = np.where(random.random(4) < p, "b", "a")
                steps.append(make_step(str(task), full="aaaa", kv=kv))
        result = estimate(steps, resamples=400, seed=repetition)
        low, high = result["estimates"]["distance_kv"]["interval"]
        covered += low <= 0.375 <= high
    assert 0.88 <= covered / 200 <= 0.99


def test_same_tool_with_other_arguments():
    """Tell another tool from other arguments of the same tool."""
    step = make_step("a", kv="bb", text="cc")
    step["conditions"]["text"]["tools"] = ["bash:cat"] * 2
    values = estimates(step)
    assert (values["distance_kv"], values["tool_distance_kv"]) == (1, 0)
    assert (values["distance_text"], values["tool_distance_text"]) == (1, 1)


def test_distance_by_hand():
    """Compute agreement, distance and overlap from few draws."""
    aab, bba = np.array([1, 1, 0]), np.array([0, 0, 1])
    assert agreement(np.equal.outer(aab, aab)) == pytest.approx(1 / 3)
    assert agreement(np.equal.outer(aab, bba)) == pytest.approx(4 / 6)

    values = estimates(make_step("a", full="aa", kv="aa", text="bb", new="ab"))
    assert values["self_full"] == 1
    assert (values["distance_kv"], values["overlap_kv"]) == (0, 1)
    assert (values["distance_text"], values["overlap_text"]) == (1, 0)
    # The estimate has no bias, but it is rough for two draws. The true distance is 0.25.
    assert (values["distance_new"], values["overlap_new"]) == (0, 1)


def test_actions_that_share_words():
    """Actions with a common word are closer than their exact comparison says."""
    values = estimates(make_step("a", full=["red fox"] * 2, kv=["fox den"] * 2, text=["cat"] * 2))
    assert (values["self_full"], values["exact_self_full"]) == (1, 1)
    assert (values["distance_kv"], values["exact_distance_kv"]) == (pytest.approx(2 / 3), 1)
    assert (values["distance_text"], values["exact_distance_text"]) == (1, 1)
    assert values["part_cache"] == pytest.approx(1 / 3) and values["exact_part_cache"] == 0


def test_restore_error_by_hand():
    """Compute the distance between Text and Kv from three draws."""
    values = estimates(make_step("a", full="aaa", text="abb", kv="aab"))
    # Each repeats an action in 1 of 3 pairs, and 2 of the 6 pairs between them are equal.
    assert values["nu_distance"] == pytest.approx(1 / 3 - 2 / 6)
    assert values["tool_nu_distance"] == 0


def test_distances_from_many_draws():
    """Kv has the distribution of Full, and Text has another one."""
    random = np.random.default_rng(0)
    steps = []
    for i in range(600):
        full, kv = (random.choice(list("abc"), 16, p=[0.5, 0.3, 0.2]) for _ in range(2))
        text = random.choice(list("abd"), 16, p=[0.2, 0.3, 0.5])
        steps.append(make_step(str(i), full=full, kv=kv, text=text))
    values = estimates(*steps, resamples=300)
    assert values["distance_kv"] == pytest.approx(0, abs=0.01)
    assert values["overlap_kv"] == pytest.approx(1, abs=0.03)
    # Half of 0.3^2 + 0.2^2 + 0.5^2
    assert values["distance_text"] == pytest.approx(0.19, abs=0.02)
    assert values["nu_distance"] == pytest.approx(0.19, abs=0.02)


def test_depth_and_rolling_by_hand():
    """Compare each rolling cache with the depth that shows the same tokens."""
    more = {"restored": {"1": 10, "11": 50, "full": 60}}
    draws = {"kv": "bb", "depth_1": "bb", "depth_11": "aa", "rolling_12": "bb", "rolling_1": "aa"}
    values = estimates(make_step("a", **draws, more=more))
    assert (values["distance_depth_1"], values["distance_depth_11"]) == (1, 0)
    assert (values["restored_1"], values["restored_11"]) == (10, 50)
    assert values["loss_distance_rolling_12"] == 1  # against depth 11
    assert values["loss_distance_rolling_1"] == -1  # against Kv


def test_parts_by_hand():
    """Divide the distance of New into its three parts."""
    draws = {"full": "aa", "kv": "aa", "text": "bb", "new": "cc", "text_contiguous": "aa"}
    values = estimates(make_step("a", **draws))
    # The cache brings the action to that of Full, and the text alone does not.
    assert [values[f"part_{x}"] for x in ("text", "cache", "responses")] == [0, 1, 0]
    assert values["nu_distance"] == 1 and values["distance_full_again"] == 0
    assert (values["control_distance"], values["position_distance"]) == (1, -1)
    assert values["tool_part_cache"] == 0
