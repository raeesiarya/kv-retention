"""How similar two actions are, from 0 to 1.

Actions are read as they are stored in the file of a step: the kind, followed by the calls or by
the answer. Needs numpy only.
"""

import json
import re

import numpy as np

WORD = re.compile(r"[^\W_]+")


def identical(actions: list) -> np.ndarray:
    """Compare all pairs of actions exactly.

    Args:
        actions: The actions, or the labels of their tools.

    Returns:
        A square matrix that is 1 where two actions are equal, and 0 elsewhere.
    """
    keys = np.unique([json.dumps(action) for action in actions], return_inverse=True)[1]
    return np.equal.outer(keys, keys).astype(float)


def word_similarity(actions: list) -> np.ndarray:
    """Compare all pairs of actions by their words.

    The similarity is the number of words that both actions have, divided by the number of words
    that at least one of them has (the Jaccard index). It is 0 for actions of different kinds, and
    1 for actions of the same kind that both have no words, such as malformed ones. The name of
    the tool is not compared, because gpt-oss sometimes adds the channel to it.

    Args:
        actions: The actions.

    Returns:
        A square matrix with the similarity of every pair.
    """
    words = [action_words(action) for action in actions]
    column = {word: i for i, word in enumerate(sorted(set().union(*words)))}
    has = np.zeros((len(actions), len(column)))
    for row, found in enumerate(words):
        has[row, [column[word] for word in found]] = 1
    shared = has @ has.T
    count = has.sum(1)
    either = np.add.outer(count, count) - shared
    similarity = np.divide(shared, either, out=np.ones_like(shared), where=either > 0)
    return similarity * identical([action[0] for action in actions])


def action_words(action: list) -> set[str]:
    """Collect the words of an action.

    Args:
        action: The kind, followed by the calls or by the answer.

    Returns:
        The words in the values of the arguments or in the answer, in lower case. Words consist
        of letters and digits. Names of tools and arguments are left out.
    """
    kind, *content = action
    texts = [_values(arguments) for _, arguments in content] if kind == "call" else content
    return set(WORD.findall(" ".join(texts).lower()))


def _values(arguments: str) -> str:
    """Read the values of the arguments of a call.

    Args:
        arguments: The arguments as JSON, or a text that is not valid JSON.

    Returns:
        The values in one text, or the unchanged text if it holds no JSON object.
    """
    try:
        values = json.loads(arguments)
    except ValueError:
        return arguments
    return " ".join(map(str, values.values())) if isinstance(values, dict) else arguments
