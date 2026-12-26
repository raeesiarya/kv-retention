"""The timing of the restores with a stand-in for the server."""

import json

import pytest

from kv_retention.measure.latency import cache_bytes, cache_size, measure_latency, spread
from kv_retention.serving.akv import ServerError
from tests.fake_akv import SETTINGS, finished, record

CACHE = {"full": 100, "sliding": 10, "window": 4}


def test_timing_of_the_restores(fake, tmp_path):
    """Time both restores of the steps with old tool responses, each on an empty cache.

    Args:
        fake: Creates a stand-in for AKV.
        tmp_path: A directory for this test.
    """
    run = record(tmp_path / "run")  # only the last of three steps has old tool responses
    server = fake("m", lambda ids, i: finished([len(ids), 0], 0))
    arguments = (run, tmp_path / "out", server.client, "m", SETTINGS, CACHE)
    server.failures = 1  # the server is busy and does not empty its cache
    with pytest.raises(ServerError, match=r"HTTP 400.*requests are running"):
        measure_latency(*arguments, count=5, repeats=3)
    assert not server.requests and not list((tmp_path / "out").glob("*/*.json"))
    measure_latency(*arguments, count=5, repeats=3)
    config = json.loads((tmp_path / "out" / "config.json").read_text())
    assert config["cache_bytes"] == CACHE and config["run"] == "../run"
    steps = sorted((tmp_path / "out").glob("*/*.json"))
    assert [f"{path.parent.name}/{path.name}" for path in steps] == ["a/0002.json", "b/0002.json"]
    step = json.loads(steps[0].read_text())
    assert step["tokens"] == {"P": 5, "S": 6, "O": 6, "N": 4}
    exact, prefill = step["cases"]["exact"], step["cases"]["prefill"]
    assert (exact["prompt_tokens"], prefill["prompt_tokens"]) == (21, 15)
    # The cache was emptied before every request, so none of them found anything.
    assert exact["cached_tokens"] == prefill["cached_tokens"] == [0, 0, 0]
    assert len(exact["seconds"]) == 3 and min(exact["seconds"] + prefill["seconds"]) > 0
    sent = server.requests
    assert len(sent) == 2 * 2 * 3
    assert all(
        r["sampling_params"] | {"max_new_tokens": 1, "n": 1} == r["sampling_params"] for r in sent
    )
    # The exact restore drops with a program, the prefill is an ordinary shorter prompt.
    assert "context_program" in sent[0] and len(sent[0]["input_ids"]) == 21
    assert "context_program" not in sent[3] and len(sent[3]["input_ids"]) == 15
    measure_latency(*arguments, count=5, repeats=3)
    assert len(server.requests) == 12  # finished steps are not timed again
    with pytest.raises(ValueError, match="repeats"):
        measure_latency(*arguments, count=5, repeats=2)
    with pytest.raises(ValueError, match="recorded with"):
        measure_latency(run, tmp_path / "other", server.client, "x", SETTINGS, CACHE)


def test_steps_are_spread_over_the_lengths():
    """Choose the shortest, the longest and those evenly between them, each once."""
    assert spread([5, 1, 9, 3, 7], 3) == [1, 0, 2]
    assert spread([5, 1, 9, 3, 7], 5) == [1, 3, 0, 4, 2]
    assert spread([4, 4], 5) == [0, 1]
    assert spread([], 3) == []


def test_cache_bytes_of_a_token():
    """Count the layers with full and with sliding attention, as in gpt-oss and Qwen3."""
    gpt_oss = {"layer_types": ["sliding_attention", "full_attention"] * 2, "sliding_window": 128}
    gpt_oss |= {"num_hidden_layers": 4, "num_key_value_heads": 8, "head_dim": 64}
    gpt_oss |= {"torch_dtype": "bfloat16"}
    cache = cache_bytes(gpt_oss)
    assert cache == {"full": 4096, "sliding": 4096, "window": 128}
    assert cache_size(1000, cache) == 4096 * 1000 + 4096 * 128
    assert cache_size(100, cache) == 4096 * 100 + 4096 * 100
    qwen = {"num_hidden_layers": 48, "hidden_size": 2048, "num_attention_heads": 32}
    qwen |= {"num_key_value_heads": 4, "torch_dtype": "float32"}
    assert cache_bytes(qwen) == {"full": 48 * 2 * 4 * 64 * 4, "sliding": 0, "window": 0}
