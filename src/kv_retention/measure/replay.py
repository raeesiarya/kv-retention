"""Replay one recorded step under a set of conditions and compare the actions with Full.

kv-retention replay data/runs/NAME/trajectories/RUN/TASK --step 3 --draws 4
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
from kv_retention.measure.steps import Answers
from kv_retention.models import Model
from kv_retention.trajectories.partition import Source
from kv_retention.trajectories.recording import read_recording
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
    settings: Model,
    answers: Answers,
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
    sampling = Sampling.from_recorded(call.sampling)
    noise = SharedNoise(step, seed, model.config.vocab_size, model.device)
    result = Replay()

    # Full comes first, because its outputs are forced on the other conditions. Conditions
    # that are the same computation at this step are computed once.
    ordered = sorted(conditions, key=lambda c: c.name != "full")
    distinct = {condition.key: condition for condition in reversed(ordered)}
    computed = [c for c in ordered if distinct[c.key] is c]
    outputs: dict[tuple, list[list[int]]] = {}
    log_q: dict[tuple, list[np.ndarray]] = {}
    for condition, state in condition_states(model, call.prompt_ids, newest, computed):
        visible = call.prompt_ids[condition.visible]
        first = int(condition.token_positions()[-1]) + 1
        size = (draws + 1) // 2 if condition.rerun else draws
        outputs[condition.key] = [
            output
            for start in range(0, draws, size)
            for output in generate(
                state,
                visible,
                first,
                sampling,
                noise,
                range(start, min(start + size, draws)),
                settings.stop_ids,
                max_tokens,
            )
        ]
        log_q[condition.key] = [
            forced_log_probabilities(state, visible, first, sampling, output)
            for output in outputs[ordered[0].key]
        ]
    result.outputs = {c.name: outputs[c.key] for c in conditions}

    for name in names:
        result.actions[name] = [
            parse_action(
                tokenizer.decode(y), y[-1] in settings.stop_ids, settings.chat_format, answers
            )
            for y in result.outputs[name]
        ]
    keys = {condition.name: condition.key for condition in conditions}
    for name in names:
        pairs = zip(result.actions[name], result.actions["full"], strict=True)
        result.agreement[name] = [action == reference for action, reference in pairs]
        pairs = zip(log_q[keys[name]], log_q[keys["full"]], strict=True)
        result.token_agreement[name] = [token_agreement(q, reference) for q, reference in pairs]
    return result


def load_model(name: str):
    """The model and its tokenizer, on the GPUs of the machine."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        name, dtype="auto", device_map="auto", attn_implementation=NAME
    )
    return model.eval(), AutoTokenizer.from_pretrained(name)


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="kv-retention replay", description="Replay one step under the four conditions."
    )
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("--step", type=int, required=True, help="index into the steps")
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(arguments)

    run = args.trajectory.resolve().parent
    recording = read_recording(run)
    trajectory = load_trajectory(args.trajectory.resolve())
    call = trajectory.steps[args.step]
    model, tokenizer = load_model(recording.model)
    result = replay_step(
        model,
        tokenizer,
        call,
        step=f"{run.name}/{trajectory.task_id}/{call.index}",
        draws=args.draws,
        settings=recording.settings(),
        answers=recording.answers,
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
