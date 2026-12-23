"""The requests to AKV, compiled by the code of AKV."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kv_retention.cache import conditions as c
from kv_retention.cache.conditions import depth_conditions, four_conditions, rolling_conditions
from kv_retention.models import NEUTRAL_SAMPLING
from kv_retention.serving.akv import (
    NEVER,
    ServerError,
    compile_program,
    drop_events,
    make_request,
    sampling_params,
    visible_until,
)
from tests.context import INDEX, NEWEST, SOURCE, TURN, controls
from tests.fake_akv import decoded, needs_akv
from tests.reference import condition_states, forward

needs_akv()


def test_programs_give_the_caches_of_the_conditions(model, prompt_ids, monkeypatch):
    """A token attends to those before it that AKV has not dropped yet.

    The model under this mask gives the same next token as the caches of the reference.

    Args:
        model: A small model with random weights.
        prompt_ids: The token ids of the context `SOURCE`.
        monkeypatch: Replaces attributes for this test.
    """
    monkeypatch.setattr(c, "ROLLING", (1, 2, 3))
    conditions = four_conditions(SOURCE) + depth_conditions(SOURCE, TURN)[:2]
    conditions += [*rolling_conditions(SOURCE, TURN), controls()[1]]
    for condition, state in condition_states(model, prompt_ids, NEWEST, conditions):
        program = decoded(make_request(prompt_ids, NEWEST, condition))
        assert program.layout.keep_mask.tolist() == condition.visible.tolist()
        assert program.layout.positions.tolist() == INDEX.tolist()
        until = program.visible_until.numpy()
        allowed = (INDEX[None, :] <= INDEX[:, None]) & (INDEX[:, None] < until[None, :])
        torch.testing.assert_close(state.logits, forward(model, prompt_ids, allowed)[1])


def test_the_program_drops_what_the_visibility_says(prompt_ids):
    """The events, which the server executes, and the visibility are the same information.

    Args:
        prompt_ids: The token ids of the context `SOURCE`.
    """
    for condition in [*four_conditions(SOURCE), controls()[1], *rolling_conditions(SOURCE, TURN)]:
        until = visible_until(condition, NEWEST)
        layout = compile_program(prompt_ids, until).layout
        found = np.full(len(SOURCE), NEVER)
        offsets, ranges = layout.drop_range_offsets.tolist(), layout.drop_ranges.reshape(-1, 2)
        for i, event in enumerate(layout.drop_insert_offsets.tolist()):
            for start, end in ranges[offsets[i] : offsets[i + 1]].tolist():
                assert end <= event  # nothing is dropped before it is processed
                found[start:end] = event
        np.testing.assert_array_equal(found, until)


def test_events_by_hand():
    """Group the tokens that are dropped at the same time into ranges."""
    until = np.array([NEVER, 3, 3, NEVER, 7, 7, 3, 7])
    events, offsets, ranges = drop_events(until)
    assert events.tolist() == [3, 7] and offsets.tolist() == [0, 2, 4]
    assert ranges.tolist() == [1, 3, 6, 7, 4, 6, 7, 8]
    assert [x.tolist() for x in drop_events(np.full(3, NEVER))] == [[], [0], []]


def test_ordinary_requests(prompt_ids):
    """Send the identity check and the control of the positions without a program.

    Args:
        prompt_ids: The token ids of the context `SOURCE`.
    """
    again, _, contiguous = controls()
    assert make_request(prompt_ids, NEWEST, again) == {"input_ids": prompt_ids.tolist()}
    text = make_request(prompt_ids, NEWEST, contiguous)
    assert text == {"input_ids": prompt_ids[four_conditions(SOURCE)[1].visible].tolist()}


def test_sampling_params():
    """Translate the settings, and refuse a repetition penalty."""
    params = sampling_params(NEUTRAL_SAMPLING | {"top_k": 0, "max_tokens": 5}, (1, 2), 9, 4)
    assert (params["top_k"], params["max_new_tokens"], params["n"]) == (-1, 9, 4)
    assert sampling_params(NEUTRAL_SAMPLING | {"top_k": 20}, (1,), 9, 4)["top_k"] == 20
    with pytest.raises(ValueError, match="repetition"):
        sampling_params(NEUTRAL_SAMPLING | {"repetition_penalty": 1.05}, (1,), 9, 4)


def test_outputs(fake):
    """Read complete and cut off outputs, and refuse answers that do not fit.

    Args:
        fake: Creates a stand-in for AKV.
    """
    params = {"n": 1, "stop_token_ids": [0]}
    for reason, expected in (
        ({"type": "stop", "matched": 0}, ([5, 0], True)),
        ({"type": "length", "length": 2}, ([5], False)),
    ):
        meta = {"finish_reason": reason, "output_token_logprobs": [[-1.5, 5, None]]}
        answer = {"output_ids": [5], "meta_info": meta}
        (output,) = fake("m", lambda ids, i, a=answer: a).client.generate(
            {"input_ids": [1]}, params
        )
        assert (output.ids, output.finished) == expected
        # The cut off token has none.
        np.testing.assert_array_equal(output.logprobs, [-1.5, np.nan][: len(output.ids)])
    for entries in (None, [[-1.5, 6, None]]):
        wrong = {"output_ids": [5], "meta_info": meta | {"output_token_logprobs": entries}}
        with pytest.raises(ServerError, match="log probabilities"):
            fake("m", lambda ids, i, a=wrong: a).client.generate({"input_ids": [1]}, params)
    aborted = {"output_ids": [], "meta_info": {"finish_reason": {"type": "abort"}}}
    with pytest.raises(ServerError, match="gave up"):
        fake("m", lambda ids, i: aborted).client.generate({"input_ids": [1]}, params)
