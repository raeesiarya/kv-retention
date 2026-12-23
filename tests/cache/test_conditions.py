import numpy as np

from kv_retention.cache import conditions as c
from kv_retention.cache.conditions import (
    ORDER,
    depth_conditions,
    four_conditions,
    rolling_conditions,
)
from tests.context import SOURCE, TURN, N, O, P, S


def test_four_conditions():
    """Check V and U of the four conditions on one token per source."""
    new, text, kv, full = four_conditions(np.array([P, S, O, N]))
    assert [c.name for c in (new, text, kv, full)] == list(ORDER)
    assert new.visible.tolist() == [True, False, False, True]
    assert text.visible.tolist() == kv.visible.tolist() == [True, True, False, True]
    assert text.computed_with.tolist() == [True, True, False, False]
    assert kv.computed_with.tolist() == full.computed_with.tolist() == [True, True, True, False]
    assert full.visible.all()


def test_rolling_cache_is_known_at_its_ends(monkeypatch):
    """Compare rolling caches with Kv and Full, where they have to be the same.

    Args:
        monkeypatch: Replaces attributes for this test.
    """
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
    """Show the newest of the old responses first, and all of them at the end.

    Args:
        monkeypatch: Replaces attributes for this test.
    """
    monkeypatch.setattr(c, "DEPTHS", (1, 5))
    one, five = depth_conditions(SOURCE, TURN)
    assert set(TURN[one.visible & (SOURCE == O)]) == {1}
    assert five.visible.all()


def test_the_loss_of_the_rolling_cache_has_its_comparison():
    """The policy shows as many old responses as one of the depths."""
    assert {k - 1 for k in c.ROLLING} <= set(c.DEPTHS)
