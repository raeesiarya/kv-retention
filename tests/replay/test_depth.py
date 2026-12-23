import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kv_retention.cache import conditions as c  # noqa: E402
from kv_retention.cache.conditions import (  # noqa: E402
    depth_conditions,
    four_conditions,
    rolling_conditions,
)

from .conftest import SOURCE, TURN, N, O  # noqa: E402
from .reference import condition_states  # noqa: E402

NEWEST = SOURCE == N
INDEX = np.arange(len(SOURCE))


def forward(model, prompt_ids, allowed):
    """One pass over the whole prompt with an explicit mask."""
    from transformers import DynamicCache

    window = model.config.sliding_window or len(INDEX)
    near = INDEX[None, :] > INDEX[:, None] - window
    masks = {"full_attention": allowed, "sliding_attention": allowed & near}
    cache = DynamicCache()
    with torch.inference_mode():
        output = model(
            input_ids=torch.as_tensor(prompt_ids, dtype=torch.long)[None],
            attention_mask={k: torch.from_numpy(m)[None, None] for k, m in masks.items()},
            cache=cache,
        )
    return cache, output.logits[0, -1].float()


def rolling_mask(k):
    """Directly from the policy: which responses are kept when a token is processed. The
    agent's turn u reads the responses to the turns before it, and the response to turn u
    is processed together with the k - 1 before it."""
    n = len(SOURCE)
    allowed = np.zeros((n, n), dtype=bool)
    for i in range(n):
        latest = TURN[i] if SOURCE[i] in (O, N) else TURN[i] - 1
        for j in range(i + 1):
            tool = SOURCE[j] in (O, N)
            allowed[i, j] = not tool or TURN[j] > latest - k
    return allowed


def states(model, prompt_ids, conditions):
    return condition_states(model, prompt_ids, NEWEST, conditions)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_rolling_cache_matches_an_explicit_mask(model, prompt_ids, monkeypatch, k):
    monkeypatch.setattr(c, "ROLLING", (k,))
    (condition,) = rolling_conditions(SOURCE, TURN)
    allowed = rolling_mask(k)
    np.testing.assert_array_equal(condition.visible, allowed[-1])
    cache, logits = forward(model, prompt_ids, allowed)
    _, state = next(states(model, prompt_ids, [condition]))
    kept = np.flatnonzero(condition.visible)
    assert state.positions.tolist() == kept.tolist()
    for layer, expected in zip(state.cache.layers, cache.layers, strict=True):
        torch.testing.assert_close(layer.keys, expected.keys[..., kept, :])
        torch.testing.assert_close(layer.values, expected.values[..., kept, :])
    torch.testing.assert_close(state.logits, logits)


def test_rolling_cache_is_known_at_its_ends(monkeypatch):
    monkeypatch.setattr(c, "ROLLING", (1, 2, 3))
    monkeypatch.setattr(c, "DEPTHS", (1, 2))
    full = four_conditions(SOURCE)[3]
    one, two, three = rolling_conditions(SOURCE, TURN)
    assert one.dropped_at is not None  # both old responses were dropped, one of them early
    np.testing.assert_array_equal(one.visible, SOURCE != O)
    # With two old responses, keeping two drops the first one only now, as Kv with depth 1.
    assert two.key == depth_conditions(SOURCE, TURN)[0].key
    assert three.key == full.key == depth_conditions(SOURCE, TURN)[1].key


def test_depth_shows_the_latest_responses(monkeypatch):
    monkeypatch.setattr(c, "DEPTHS", (1, 5))
    one, five = depth_conditions(SOURCE, TURN)
    assert set(TURN[one.visible & (SOURCE == O)]) == {1}
    assert five.visible.all()


def test_the_loss_of_the_rolling_cache_has_its_comparison():
    """The policy shows as many old responses as one of the depths."""
    assert {k - 1 for k in c.ROLLING} <= set(c.DEPTHS)
