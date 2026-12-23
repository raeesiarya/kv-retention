import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kv_retention.cache import conditions as c  # noqa: E402
from kv_retention.cache.conditions import (  # noqa: E402
    Condition,
    depth_conditions,
    four_conditions,
    mixed_conditions,
    rolling_conditions,
)
from kv_retention.cache.restricted import condition_states  # noqa: E402

from .conftest import SOURCE, TURN, N, O, P, S  # noqa: E402

NEWEST = SOURCE == N
INDEX = np.arange(len(SOURCE))


def forward(model, prompt_ids, allowed, entries=None):
    """One pass over the whole prompt with an explicit mask. `entries` maps layers to
    token masks and the caches that replace what these tokens show to the newest tokens."""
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


def test_mixed_caches_take_the_named_entries(model, prompt_ids, monkeypatch):
    monkeypatch.setattr(c, "DISTANCES", (2,))
    monkeypatch.setattr(c, "LAYER_CUTS", (25,))
    types = getattr(model.config, "layer_types", None) or ["full_attention"] * 4
    text, kv = (
        [(x.keys, x.values) for x in state.cache.layers]
        for _, state in list(states(model, prompt_ids, four_conditions(SOURCE)[1:3]))
    )
    kept = np.flatnonzero(SOURCE != O)
    history = kept[SOURCE[kept] != N]
    # The third own message has 4 tokens after a response, and the second one has 2.
    near = np.isin(history, [15, 16, 26, 27])
    own = SOURCE[history] == S
    windowed = [t == "sliding_attention" for t in types]
    expected = {
        "near_2": lambda layer: near | ~own,
        "far_2": lambda layer: ~near,
        "upper_25": lambda layer: ~own | (layer >= 1),
        "lower_25": lambda layer: ~own | (layer < 1),
        "full_layers": lambda layer: ~own | (not windowed[layer]),
        "window_layers": lambda layer: ~own | windowed[layer],
    }
    logits = {}
    for condition, state in states(model, prompt_ids, mixed_conditions(SOURCE, types)):
        for i, layer in enumerate(state.cache.layers):
            from_kv = torch.from_numpy(np.asarray(expected[condition.name](i)))[:, None]
            for ours, a, b in zip((layer.keys, layer.values), kv[i], text[i], strict=True):
                n = len(history)
                torch.testing.assert_close(
                    ours[..., :n, :], torch.where(from_kv, a[..., :n, :], b[..., :n, :])
                )
        logits[condition.name] = state.logits
    assert set(logits) == set(expected if any(windowed) else list(expected)[:4])
    values = list(logits.values())
    for i, a in enumerate(values):
        assert all(not torch.allclose(a, b, atol=1e-6) for b in values[i + 1 :])


def test_mixed_caches_between_text_and_kv(model, prompt_ids):
    text, kv = (s.logits for _, s in states(model, prompt_ids, four_conditions(SOURCE)[1:3]))
    history, visible, own = SOURCE != N, SOURCE != O, SOURCE == S
    for layers, expected in [(range(4), text), ((), kv)]:
        condition = Condition("x", visible, history, text_tokens=own, text_layers=tuple(layers))
        _, state = next(states(model, prompt_ids, [condition]))
        torch.testing.assert_close(state.logits, expected)


def test_conditions_that_change_nothing_are_not_computed_twice():
    kv = four_conditions(SOURCE)[2]
    by_name = {x.name: x for x in mixed_conditions(SOURCE, ["full_attention"] * 4)}
    assert by_name["near_512"].key == kv.key
    assert by_name["far_512"].key != kv.key
    assert P not in SOURCE[by_name["far_512"].text_tokens]
