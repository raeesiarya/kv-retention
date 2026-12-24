import json
import re

import numpy as np
import pytest

from kv_retention.actions.parse import normalize_answer
from kv_retention.cache.conditions import latest_tool_responses
from kv_retention.calibration.known import RIGHT, as_call, check_known_answers, make_task
from kv_retention.measure.akv import sample_step
from kv_retention.trajectories.partition import Source
from tests.context import N, O, S
from tests.fake_akv import finished
from tests.formats import GPT_OSS, QWEN, QWEN3, TONGYI, settings_of


@pytest.mark.parametrize("name", [QWEN, QWEN3, TONGYI, GPT_OSS])
def test_known_tasks_have_the_code_where_the_design_says(tokenizers, name):
    """Look for the code in every part of the context.

    Args:
        tokenizers: The tokenizers by the name of the model.
        name: The name of the model.
    """
    tokenizer = tokenizers[name]
    expected = {"reflex": {N}, "written": {S, O}, "raw": {O}, "latent": {O}}
    for design in RIGHT:
        task = make_task(design, np.random.default_rng(0))
        call = as_call(task, tokenizer, settings_of(name))
        texts = {s: tokenizer.decode(call.prompt_ids[call.source == s]) for s in Source}
        assert {s for s in Source if task.code in texts[s]} == expected[design]
        assert "Call the tool submit with the code of" in texts[N]
        assert not call.harness.any()


@pytest.mark.parametrize("depth", [1, 2, 4])
def test_known_depth_is_the_place_of_the_table(tokenizers, depth):
    """Find the table only once that many old responses are visible.

    Args:
        tokenizers: The tokenizers by the name of the model.
        depth: The place of the table.
    """
    task = make_task("raw", np.random.default_rng(0), depth=depth)
    call = as_call(task, tokenizers[QWEN], settings_of(QWEN))
    code = tokenizers[QWEN].encode(task.code, add_special_tokens=False)
    for k in range(1, depth + 1):
        ids = call.prompt_ids[latest_tool_responses(call.source, call.turn, k)].tolist()
        found = any(ids[i : i + len(code)] == code for i in range(len(ids)))
        assert found == (k == depth)


@pytest.mark.parametrize("name", [QWEN3, TONGYI, GPT_OSS])
def test_known_answers(fake, tokenizers, name):
    """Measure the known tasks with a stand-in that submits the code if it can see it.

    Args:
        fake: Creates a stand-in for AKV.
        tokenizers: The tokenizers by the name of the model.
        name: The name of the model.
    """
    tokenizer, settings = tokenizers[name], settings_of(name)

    def answer(ids, i):
        """Submit the code that the visible tokens hold.

        Args:
            ids: The visible tokens.
            i: The number of the draw.

        Returns:
            The answer of the server.
        """
        text = tokenizer.decode(ids)
        item = re.search(r"code of this item: (\w+)", text)
        # gpt-oss shows tool responses as JSON, with the line breaks escaped.
        table = rf"(?:\n|\\n){item.group(1)}: (\d+)" if item else r"code of this order is (\d+)"
        found = re.search(table, text)
        code = found.group(1) if found else "unknown"
        call = json.dumps({"code": code})
        if name != GPT_OSS:
            body = f'{{"name": "submit", "arguments": {call}}}'
            opening = "<think>\n" if name == TONGYI else ""
            text = f"{opening}Hm.\n</think>\n\n<tool_call>\n{body}\n</tool_call><|im_end|>"
        else:
            text = f"<|channel|>commentary to=functions.submit <|constrain|>json<|message|>{call}"
            text += "<|call|>"
        ids = tokenizer.encode(text, add_special_tokens=False)
        return finished(ids, ids[-1])

    client = fake(name, answer).client

    def sample(call, conditions, label):
        """Draw the actions of a step from the stand-in.

        Args:
            call: The step.
            conditions: The conditions to measure.
            label: The name of the step.

        Returns:
            The actions of every condition, by its name.
        """
        sampled = sample_step(
            client, tokenizer, settings, call, conditions, 2, normalize_answer, 50
        )
        return {condition: actions for condition, (actions, _) in sampled.items()}

    results = check_known_answers(sample, tokenizer, settings, tasks=2)
    # The same tasks and results, in whatever order they finish
    assert check_known_answers(sample, tokenizer, settings, tasks=2, workers=4) == results
    assert len(results) == 6
    for design, result in results.items():
        for condition, expected in result["expected"].items():
            assert result["right"][condition] == expected, (design, condition)
    assert results["latent"]["right"]["kv"] == 0
