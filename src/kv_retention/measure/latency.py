"""Time the restore of a cache after an eviction.

    kv-retention serve akv gpt-oss-20b
    kv-retention latency results/NAME/trajectories/RUN results/NAME/latency/RUN

Once the old tool responses are dropped and the cache is evicted, a server can restore the
cache exactly, for which it reads the whole prompt again and drops as before. Or it reads only
the tokens that are still visible, which is cheaper and gives another cache. This command
measures the time to the first token of both, with one request at a time and an empty cache,
on steps whose prompts are spread from the shortest to the longest.

It also stores how many bytes of cache one token takes, from the files of the model, so that
the summary can say how much memory the old tool responses hold.
"""

import argparse
import logging
import os
import platform
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from kv_retention.cache.conditions import four_conditions
from kv_retention.calibration.controls import POSITIONS, control_conditions
from kv_retention.measure.akv import akv_version
from kv_retention.measure.steps import positive
from kv_retention.models import Model, read_model_file
from kv_retention.progress import bar
from kv_retention.serving.akv import Akv, make_request, sampling_params
from kv_retention.trajectories.partition import Source
from kv_retention.trajectories.recording import read_recording
from kv_retention.trajectories.store import (
    load_trajectory,
    start_results,
    trajectory_directories,
    write_json,
)

# Each case with the condition whose request it sends. The exact restore is the request of Kv,
# which reads everything and drops the old tool responses. The prefill is the prompt without
# them as an ordinary request. Text is not it: there the server still reads what it drops.
CASES = {"exact": "kv", "prefill": POSITIONS}
BYTES = {"bfloat16": 2, "float16": 2, "float32": 4}


def cache_bytes(config: dict) -> dict[str, int]:
    """Compute how much KV cache one token takes, from the config.json of a model.

    Every layer stores a key and a value per token and head. In some models, such as gpt-oss,
    half of the layers attend to the last tokens only, so their cache does not grow with the
    history.

    Args:
        config: The content of config.json.

    Returns:
        `full` and `sliding`, the bytes per token in the layers that attend to all tokens and
        in those that attend to the last `window` tokens.
    """
    head = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    kinds = config.get("layer_types") or ["full_attention"] * config["num_hidden_layers"]
    sliding = sum(kind == "sliding_attention" for kind in kinds)
    number = BYTES.get(config.get("torch_dtype") or config.get("dtype"), 2)
    layer = 2 * config["num_key_value_heads"] * head * number
    return {
        "full": layer * (len(kinds) - sliding),
        "sliding": layer * sliding,
        "window": config.get("sliding_window") or 0,
    }


def cache_size(tokens: int, cache: dict[str, int]) -> int:
    """Compute the size of the cache of a prompt.

    Args:
        tokens: The number of tokens in the cache.
        cache: The bytes per token from `cache_bytes`.

    Returns:
        The size in bytes.
    """
    return cache["full"] * tokens + cache["sliding"] * min(tokens, cache["window"])


def spread(lengths: Sequence[int], count: int) -> list[int]:
    """Choose items whose lengths are spread evenly, by rank, from the shortest to the longest.

    Args:
        lengths: The length of every item.
        count: The number of items to choose.

    Returns:
        The indices of the chosen items, from the shortest to the longest, each one once.
    """
    order = np.argsort(lengths, kind="stable")
    ranks = np.linspace(0, len(order) - 1, min(count, len(order))).round().astype(int)
    return [int(order[rank]) for rank in np.unique(ranks)]


def measure_latency(
    run: Path,
    out: Path,
    server: Akv,
    name: str,
    settings: Model,
    cache: dict[str, int],
    count: int = 30,
    repeats: int = 5,
) -> None:
    """Time both restores on some steps of a recorded run, and write one file per step.

    Args:
        run: Directory of the trajectories.
        out: Directory of the results. Steps that it already has are skipped.
        server: The client of a running AKV that serves nothing else meanwhile.
        name: The model that the run was recorded with, on Hugging Face.
        settings: The settings of the model.
        cache: The bytes of cache per token from `cache_bytes`.
        count: The number of steps, chosen among those with old tool responses.
        repeats: How often every request is timed.

    Raises:
        ValueError: If the server runs another model, or if `out` has results with other
            settings.
    """
    if server.model() != name:
        raise ValueError(f"the server runs {server.model()}, the run was recorded with {name}")
    run = run.resolve()
    config = {
        "run": os.path.relpath(run, out.resolve()),
        "model": name,
        "system": "akv",
        "steps": count,
        "repeats": repeats,
        "cache_bytes": cache,
        "versions": {"akv": akv_version(), "python": platform.python_version()},
    }
    start_results(out, config)
    candidates = [
        (trajectory.task_id, index, call)
        for trajectory in map(load_trajectory, trajectory_directories(run))
        for index, call in enumerate(trajectory.steps)
        if (call.source == Source.OLD_TOOL).any()
    ]
    chosen = [candidates[i] for i in spread([len(c.prompt_ids) for _, _, c in candidates], count)]
    chosen = [(task, i, c) for task, i, c in chosen if not (out / task / f"{i:04d}.json").exists()]
    with bar(total=len(chosen) * len(CASES) * repeats, desc="timing", unit="request") as shown:
        for task, index, call in chosen:
            conditions = [*four_conditions(call.source), *control_conditions(call.source)]
            newest = call.source == Source.NEW_TOOL
            params = sampling_params(call.sampling, settings.stop_ids, 1, 1)
            cases = {}
            for case, condition in CASES.items():
                (chosen_condition,) = (c for c in conditions if c.name == condition)
                request = make_request(call.prompt_ids, newest, chosen_condition)
                timings = []
                for _ in range(repeats):
                    server.flush()  # an empty cache, as after an eviction
                    timings.append(server.first_token(request, params))
                    shown.update()
                cases[case] = {
                    "prompt_tokens": timings[0].prompt_tokens,
                    "seconds": [round(timing.seconds, 4) for timing in timings],
                    "cached_tokens": [timing.cached_tokens for timing in timings],
                }
            counts = [int((call.source == value).sum()) for value in Source]
            step = {"task": task, "step": index, "call": call.index}
            step |= {"tokens": dict(zip("PSON", counts, strict=True)), "cases": cases}
            (out / task).mkdir(exist_ok=True)
            write_json(out / task / f"{index:04d}.json", step)


def main(arguments: list[str] | None = None) -> None:
    """Time the restores of a recorded run with the server at `--server`.

    Args:
        arguments: The options. Those of the process if None.
    """
    parser = argparse.ArgumentParser(
        prog="kv-retention latency",
        description="Time the restore of a cache after an eviction, exactly and by prefill.",
    )
    add = parser.add_argument
    add("run", type=Path, help="directory of the trajectories")
    add("out", type=Path, help="directory for the results")
    add("--steps", type=positive, default=30, help="spread over the prompt lengths (default: 30)")
    add("--repeats", type=positive, default=5, help="of every request (default: 5)")
    add("--server", default="http://localhost:30000", help="of AKV, with nothing else running")
    args = parser.parse_args(arguments)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    recording = read_recording(args.run)
    measure_latency(
        args.run,
        args.out,
        Akv(args.server),
        recording.model,
        recording.settings(),
        cache_bytes(read_model_file(recording.model, "config.json")),
        count=args.steps,
        repeats=args.repeats,
    )
