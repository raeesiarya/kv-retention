import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kv_retention.cache import restricted  # noqa: E402
from kv_retention.cache.conditions import Condition, four_conditions  # noqa: E402
from kv_retention.cache.restricted import State, condition_states  # noqa: E402

from .conftest import SOURCE, N, O, P, S, tiny_model  # noqa: E402

NEWEST = SOURCE == N


@pytest.mark.parametrize("kind", ["qwen", "gpt-oss"])
def test_attention_matches_the_eager_implementation(kind, prompt_ids):
    ids = torch.as_tensor(prompt_ids, dtype=torch.long)[None]
    with torch.inference_mode():
        ours, eager = (tiny_model(kind, name)(input_ids=ids).logits for name in (None, "eager"))
    torch.testing.assert_close(ours, eager)


def reference(model, prompt_ids, visible, computed_with):
    """The definition, with one explicit mask over all tokens of the prompt: history
    tokens attend to U, the newest tokens to V, and all within the window of the layer.
    History tokens outside of U are processed too, but nobody attends to them.

    The caches of dropped tokens must not be visible to N_t, which the mask takes care of.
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
    monkeypatch.setattr(restricted, "CHUNK", chunk)
    seen = {}
    for condition, state in condition_states(model, prompt_ids, NEWEST, four_conditions(SOURCE)):
        cache, logits = reference(model, prompt_ids, condition.visible, condition.computed_with)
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
    with torch.inference_mode():
        ids = torch.as_tensor(prompt_ids, dtype=torch.long)[None]
        expected = model(input_ids=ids).logits[0, -1].float()
    states = condition_states(model, prompt_ids, NEWEST, four_conditions(SOURCE)[3:])
    torch.testing.assert_close(next(states)[1].logits, expected)


def test_conditions_agree_without_old_tool_responses(model):
    source = np.repeat([P, S, N], [5, 6, 4])
    ids = np.arange(len(source))
    states = condition_states(model, ids, source == N, four_conditions(source))
    logits = {condition.name: state.logits for condition, state in states}
    assert torch.equal(logits["text"], logits["full"])
    assert torch.equal(logits["kv"], logits["full"])


def test_append_after_truncate(model, prompt_ids):
    state = State(model)
    state.append(prompt_ids[:20], np.arange(20))
    first = state.append(prompt_ids[20:], np.arange(20, len(prompt_ids)), all_logits=True)
    state.truncate(20)
    for i in range(20, len(prompt_ids)):
        state.append(prompt_ids[i : i + 1], [i])
        torch.testing.assert_close(state.logits, first[i - 20])


def test_impossible_conditions_are_rejected(model, prompt_ids):
    everything = np.ones(len(SOURCE), dtype=bool)
    history = ~NEWEST
    for visible, computed_with in [(everything, SOURCE == P), (history, history)]:
        with pytest.raises(ValueError):
            condition = Condition("x", visible, computed_with)
            next(condition_states(model, prompt_ids, NEWEST, [condition]))


def test_four_conditions():
    new, text, kv, full = four_conditions(np.array([P, S, O, N]))
    assert [c.name for c in (new, text, kv, full)] == list(restricted_order())
    assert new.visible.tolist() == [True, False, False, True]
    assert text.visible.tolist() == kv.visible.tolist() == [True, True, False, True]
    assert text.computed_with.tolist() == [True, True, False, False]
    assert kv.computed_with.tolist() == full.computed_with.tolist() == [True, True, True, False]
    assert full.visible.all()


def restricted_order():
    from kv_retention.cache.conditions import ORDER

    return ORDER
