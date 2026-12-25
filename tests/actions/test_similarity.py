import json

import numpy as np
import pytest

from kv_retention.actions.similarity import action_words, identical, word_similarity


def call(name="bash", **arguments):
    """Build a stored action with one call.

    Args:
        name: The name of the tool.
        **arguments: The arguments of the call.

    Returns:
        The action as in the file of a step.
    """
    return ["call", [name, json.dumps(arguments)]]


def test_words_of_an_action():
    """Take words from values only, over all calls, and from text that is no JSON object."""
    found = action_words(call(command='grep -n "Parse_it" a.py'))
    assert found == {"grep", "n", "parse", "it", "a", "py"}
    assert action_words(["call", ["x", '{"q": "one", "n": 5}'], ["y", "not json"]]) == {
        *("one", "5", "not", "json")
    }
    assert action_words(["answer", "Ålesund 1904"]) == {"ålesund", "1904"}
    assert action_words(["malformed"]) == set()


def test_similarity_by_hand():
    """Divide the shared words by all words, and separate the kinds."""
    actions = [call(q="red fox"), call("search", q="fox den"), ["answer", "red fox"], ["malformed"]]
    expected = np.eye(4)
    expected[0, 1] = expected[1, 0] = 1 / 3
    assert word_similarity(actions) == pytest.approx(expected)
    assert np.array_equal(identical(actions), np.eye(4))


def test_actions_without_words():
    """Malformed actions are all the same, and an empty call differs from one with words."""
    actions = [["malformed"], ["malformed"], call(command=""), call(command="ls")]
    assert word_similarity(actions).tolist() == [
        [1, 1, 0, 0],
        [1, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ]


def test_similarity_gives_no_negative_distance():
    """The matrix has no negative eigenvalue, so no true distance is negative."""
    random = np.random.default_rng(0)
    actions = [["answer", " ".join(random.choice(list("abcdef"), 3))] for _ in range(60)]
    assert np.linalg.eigvalsh(word_similarity(actions)).min() > -1e-9
