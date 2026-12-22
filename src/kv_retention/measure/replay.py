"""Replay one recorded step under a set of conditions and compare the actions with Full.

uv run --extra gpu python -m kv_retention.measure.replay TRAJECTORY --step 3 --draws 4
"""

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from kv_retention.actions.parse import Action, parse_action
from kv_retention.cache.attention import NAME
from kv_retention.cache.conditions import Condition, four_conditions
from kv_retention.cache.restricted import condition_states
from kv_retention.generation.coupled import forced_log_probabilities, generate, token_agreement
from kv_retention.generation.sampler import Sampling, SharedNoise
from kv_retention.trajectories.models import MODELS
from kv_retention.trajectories.partition import Source
from kv_retention.trajectories.store import ModelCall, load_trajectory


@dataclass
class Replay:
    """The results of one step, with one entry per draw for every condition."""

    outputs: dict[str, list[list[int]]] = field(default_factory=dict)
    actions: dict[str, list[Action]] = field(default_factory=dict)
    agreement: dict[str, list[bool]] = field(default_factory=dict)  # e_j(t), Eq. 4
    token_agreement: dict[str, list[float]] = field(default_factory=dict)  # α_j(t), Eq. 5


def replay_step(
    model,
    tokenizer,
    call: ModelCall,
    step: str,
    draws: int,
    stop_ids: tuple[int, ...],
    answers: bool,
    max_tokens: int,
    seed: int = 0,
    conditions: list[Condition] | None = None,
) -> Replay:
    """Generate `draws` outputs per condition under shared noise.

    `step` names the step and selects its noise. One of the conditions must be called
    "full". Its output is generated again here and not taken from the recording, which was
    sampled with other noise.
    """
    if len(call.source) == 0:
        raise ValueError("the call has no partition")
    conditions = conditions or four_conditions(call.source)
    names = [condition.name for condition in conditions]
    if "full" not in names or len(set(names)) != len(names):
        raise ValueError("the conditions need distinct names, one of them 'full'")
    newest = call.source == Source.NEW_TOOL
    first_position = len(call.prompt_ids)
    sampling = Sampling.from_recorded(call.sampling)
    noise = SharedNoise(step, seed, model.config.vocab_size)
    result = Replay()

    # Full comes first, because its outputs are forced on the other conditions.
    full = next(c for c in conditions if c.name == "full")
    others = [c for c in conditions if c.name != "full"]
    log_q: dict[str, list[np.ndarray]] = {}
    shared = [c for c in others if np.array_equal(c.computed_with, full.computed_with)]
    rest = [c for c in others if not np.array_equal(c.computed_with, full.computed_with)]
    for group in ([full, *shared], rest):
        for condition, state in condition_states(model, call.prompt_ids, newest, group):
            visible = call.prompt_ids[condition.visible]
            result.outputs[condition.name] = [
                generate(state, visible, first_position, sampling, noise, b, stop_ids, max_tokens)
                for b in range(draws)
            ]
            log_q[condition.name] = [
                forced_log_probabilities(state, visible, first_position, sampling, output)
                for output in result.outputs["full"]
            ]

    for name in names:
        result.actions[name] = [
            parse_action(tokenizer.decode(y), finished=y[-1] in stop_ids, answers=answers)
            for y in result.outputs[name]
        ]
    for name in names:
        pairs = zip(result.actions[name], result.actions["full"], strict=True)
        result.agreement[name] = [action == reference for action, reference in pairs]
        pairs = zip(log_q[name], log_q["full"], strict=True)
        result.token_agreement[name] = [token_agreement(q, reference) for q, reference in pairs]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay one step under the four conditions.")
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--step", type=int, required=True, help="index into the steps")
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    run = args.trajectory.resolve().parent.name
    trajectory = load_trajectory(args.trajectory.resolve())
    call = trajectory.steps[args.step]
    name = call.request["model"]
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype="auto", device_map="auto", attn_implementation=NAME
    )
    result = replay_step(
        model.eval(),
        AutoTokenizer.from_pretrained(name),
        call,
        step=f"{run}/{trajectory.task_id}/{call.index}",
        draws=args.draws,
        stop_ids=MODELS[name].stop_ids,
        answers=not run.startswith("swebench"),
        max_tokens=args.max_tokens,
        seed=args.seed,
    )
    for condition, actions in result.actions.items():
        line = {
            "condition": condition,
            "agreement": result.agreement[condition],
            "token_agreement": result.token_agreement[condition],
            "actions": [[action.kind, *action.content] for action in actions],
        }
        print(json.dumps(line, ensure_ascii=False))


if __name__ == "__main__":
    main()
