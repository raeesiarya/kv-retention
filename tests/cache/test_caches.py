"""The caches of the conditions in small models, against their definition."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kv_retention.cache import conditions as c
from kv_retention.cache.conditions import Condition, four_conditions, rolling_conditions
from tests import reference as r
from tests.context import NEWEST, SOURCE, TURN, N, O, P, S, tiny_model
from tests.reference import condition_states, forward


@pytest.mark.parametrize("kind", ["qwen", "gpt-oss"])
def test_attention_matches_the_eager_implementation(kind, prompt_ids):
    """Compare the attention of the reference with that of `transformers`.

    Args:
        kind: The kind of model.
        prompt_ids: The token ids of the context `SOURCE`.
    """
    ids = torch.as_tensor(prompt_ids, dtype=torch.long)[None]
    with torch.inference_mode():
        ours, eager = (tiny_model(kind, name)(input_ids=ids).logits for name in (None, "eager"))
    torch.testing.assert_close(ours, eager)


def by_definition(model, prompt_ids, visible, computed_with):
    """Compute the definition, with one explicit mask over all tokens of the prompt.

    History tokens attend to U, the newest tokens to V, and all within the window of the layer.
    History tokens outside of U are processed too, but nobody attends to them.

    The caches of dropped tokens must not be visible to N_t, which the mask takes care of.

    Args:
        model: A small model with random weights.
        prompt_ids: The token ids of the context `SOURCE`.
        visible: V, as a mask over the prompt.
        computed_with: U, as a mask over the prompt.

    Returns:
        The cache of all tokens, and the logits after the last one.
    """
    from transformers import DynamicCache

    n = len(prompt_ids)
    position = np.arange(n)
    allowed = np.where(NEWEST[:, None], visible[None, :], computed_with[None, :])
    allowed = (allowed | np.eye(n, dtype=bool)) & (position[None, :] <= position[:, None])
    window = model.config.sliding_window or n
    near = position[None, :] > position[:, None] - window
    masks = {"full_attention": allowed, "sliding_attention": allowed & near}
    cache = DynamicCache()
    with torch.inference_mode():
        output = model(
            input_ids=torch.as_tensor(prompt_ids, dtype=torch.long)[None],
            attention_mask={k: torch.from_numpy(m)[None, None] for k, m in masks.items()},
            cache=cache,
        )
    return cache, output.logits[0, -1].float()


@pytest.mark.parametrize("chunk", [1024, 4])
def test_conditions_match_their_definition(model, prompt_ids, monkeypatch, chunk):
    """Compare the cache and the logits of the four conditions with their definition.

    Args:
        model: A small model with random weights.
        prompt_ids: The token ids of the context `SOURCE`.
        monkeypatch: Replaces attributes for this test.
        chunk: Tokens per forward pass.
    """
    monkeypatch.setattr(r, "CHUNK", chunk)
    seen = {}
    for condition, state in condition_states(model, prompt_ids, NEWEST, four_conditions(SOURCE)):
        cache, logits = by_definition(model, prompt_ids, condition.visible, condition.computed_with)
        kept = np.flatnonzero(condition.visible)
        assert state.positions.tolist() == kept.tolist()
        for layer, expected in zip(state.cache.layers, cache.layers, strict=True):
            torch.testing.assert_close(layer.keys, expected.keys[..., kept, :])
            torch.testing.assert_close(layer.values, expected.values[..., kept, :])
        torch.testing.assert_close(state.logits, logits)
        seen[condition.name] = state.logits
    assert set(seen) == {"new", "text", "kv", "full"}
    # The four conditions are different computations.
    values = list(seen.values())
    for i, a in enumerate(values):
        assert all(not torch.allclose(a, b, atol=1e-5) for b in values[i + 1 :])


def test_full_is_the_ordinary_model(model, prompt_ids):
    """Compare Full with the model without any masks.

    Args:
        model: A small model with random weights.
        prompt_ids: The token ids of the context `SOURCE`.
    """
    with torch.inference_mode():
        ids = torch.as_tensor(prompt_ids, dtype=torch.long)[None]
        expected = model(input_ids=ids).logits[0, -1].float()
    states = condition_states(model, prompt_ids, NEWEST, four_conditions(SOURCE)[3:])
    torch.testing.assert_close(next(states)[1].logits, expected)


def test_conditions_agree_without_old_tool_responses(model):
    """Get the same logits from Text, Kv and Full if there is no O_t.

    Args:
        model: A small model with random weights.
    """
    source = np.repeat([P, S, N], [5, 6, 4])
    ids = np.arange(len(source))
    states = condition_states(model, ids, source == N, four_conditions(source))
    logits = {condition.name: state.logits for condition, state in states}
    assert torch.equal(logits["text"], logits["full"])
    assert torch.equal(logits["kv"], logits["full"])


def test_impossible_conditions_are_rejected(model, prompt_ids):
    """Refuse visible tokens without a cache, and an N_t that is part of U.

    Args:
        model: A small model with random weights.
        prompt_ids: The token ids of the context `SOURCE`.
    """
    everything = np.ones(len(SOURCE), dtype=bool)
    history = ~NEWEST
    for visible, computed_with in [(everything, SOURCE == P), (history, history)]:
        with pytest.raises(ValueError):
            condition = Condition("x", visible, computed_with)
            next(condition_states(model, prompt_ids, NEWEST, [condition]))


def rolling_mask(k):
    """Read from the policy which responses are kept when a token is processed.

    The agent's turn u reads the responses to the turns before it, and the response to turn u
    is processed together with the k - 1 before it.

    Args:
        k: The number of responses that are kept, with the newest one.

    Returns:
        A matrix that says which token attends to which.
    """
    n = len(SOURCE)
    allowed = np.zeros((n, n), dtype=bool)
    for i in range(n):
        latest = TURN[i] if SOURCE[i] in (O, N) else TURN[i] - 1
        for j in range(i + 1):
            tool = SOURCE[j] in (O, N)
            allowed[i, j] = not tool or TURN[j] > latest - k
    return allowed


def states(model, prompt_ids, conditions):
    """Compute the states of some conditions on the context `SOURCE`.

    Args:
        model: A small model with random weights.
        prompt_ids: The token ids of the context `SOURCE`.
        conditions: The conditions.

    Returns:
        An iterator over the conditions with their states.
    """
    return condition_states(model, prompt_ids, NEWEST, conditions)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_rolling_cache_matches_an_explicit_mask(model, prompt_ids, monkeypatch, k):
    """Compare the rolling cache with a forward pass under the mask of the policy.

    Args:
        model: A small model with random weights.
        prompt_ids: The token ids of the context `SOURCE`.
        monkeypatch: Replaces attributes for this test.
        k: The number of responses that are kept.
    """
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
