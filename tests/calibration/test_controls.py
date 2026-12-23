import numpy as np
import pytest

from kv_retention.cache.conditions import four_conditions
from tests.context import NEWEST, SOURCE, O, S, controls


def test_control_conditions():
    """Check what each control shows, and that the random one drops as much as Kv."""
    again, random, contiguous = controls()
    full, text = four_conditions(SOURCE)[3], four_conditions(SOURCE)[1]
    np.testing.assert_array_equal(again.visible, full.visible)
    assert again.rerun and again.key != full.key
    dropped = ~random.visible
    assert dropped.sum() == (SOURCE == O).sum()
    assert np.isin(SOURCE[dropped], [S, O]).all() and (SOURCE[dropped] == S).any()
    np.testing.assert_array_equal(random.computed_with, full.computed_with)
    np.testing.assert_array_equal(contiguous.visible, text.visible)
    assert contiguous.positions[contiguous.visible].tolist() == list(range(text.visible.sum()))


def test_contiguous_text_is_the_model_on_the_shorter_text(model, prompt_ids):
    """Compare the control of the positions with the model on the shorter prompt.

    Args:
        model: A small model with random weights.
        prompt_ids: The token ids of the context `SOURCE`.
    """
    torch = pytest.importorskip("torch")
    from tests.reference import condition_states

    kept = SOURCE != O
    with torch.inference_mode():
        ids = torch.as_tensor(prompt_ids[kept], dtype=torch.long)[None]
        expected = model(input_ids=ids).logits[0, -1].float()
    _, state = next(condition_states(model, prompt_ids, NEWEST, controls()[2:]))
    torch.testing.assert_close(state.logits, expected)
