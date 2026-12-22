# kv-retention

Code for the project *Characterizing KV Cache Retention in Agentic LLM Serving*.

The context of an LLM agent grows with every tool response. To save GPU memory, serving systems remove old tool responses from the text or drop their KV cache entries. The two operations are not equivalent: the cache of the agent's own messages was computed with the dropped responses in view and may still carry information from them. This project measures, for every step of a trajectory, which part of the context the next action depends on.

The proposal is the specification for this repository and is kept in its own repository: [proposal](https://github.com/raeesiarya/Auditing-KV-Cache-Retention-in-Agentic-Large-Language-Model-Serving).

**Status:** repository scaffold. Nothing is implemented yet.

## Measurement

Each step of a recorded trajectory is replayed under four conditions. Consecutive conditions differ in one element.

| Condition | The step attends to | The history cache was computed with |
| --- | --- | --- |
| `New` | instructions, newest tool response | instructions |
| `Text` | instructions, own messages, newest tool response | instructions, own messages |
| `Kv` | same as `Text` | instructions, own messages, old tool responses |
| `Full` | everything | instructions, own messages, old tool responses |

All conditions generate under shared Gumbel noise, so their outputs differ only where their distributions differ. The state of a step is the first condition whose action agrees with `Full`:

| State | The next action needs |
| --- | --- |
| reflex | the instructions and the newest tool response |
| written | the text of the agent's own messages |
| latent | the cache of those messages, computed with the old tool responses in view |
| raw | the old tool responses themselves |

On top of the states, the project measures how many old tool responses a raw action needs (depth), where in the cache the latent information sits (location), and what the result means for serving systems: the error of restoring an evicted cache by causal prefill, a trace-driven replay of the retention policies of Continuum, ThunderAgent and MORI, and the cost of fetching from host memory.

Trajectories come from SWE-bench Verified and BrowseComp-Plus, with Qwen2.5-7B-Instruct-1M and gpt-oss-20b, and gpt-oss-120b where compute allows.

## Layout

```
src/kv_retention/
  trajectories/   recording trajectories and partitioning the context by source
  cache/          KV caches under restricted attention (conditions, rolling, mixed)
  generation/     generation under shared Gumbel noise, token-level agreement
  actions/        normalizing an output to its action
  measure/        agreement, states, depth, location, estimators
  calibration/    the five calibration checks
  serving/        restore error, policy replay, memory tiers
  analysis/       tables and figures
third_party/      external repositories, pinned as git submodules
configs/          experiment configurations
scripts/          entry points for runs
tests/
```

`data/` and `results/` are not tracked.

## External code

This repository does not start from zero. The agents, benchmarks, models and serving systems come from public code, and the measurement itself is written here. External repositories are pinned as git submodules under `third_party/`. Nothing from them is copied into `src/`.

| Path | Upstream | License | Used for |
| --- | --- | --- | --- |
| `third_party/BrowseComp-Plus` | [texttron/BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus) | MIT | The search agent and the retriever over the fixed corpus: `search_agent/qwen_client.py`, `search_agent/oss_client.py`, `searcher/` |
| `third_party/AKV` | [thu-nics/AKV](https://github.com/thu-nics/AKV) | Apache-2.0 | The official code of Cache Engineering. Reference for the drop operation and its policies (`akv/agent/policies/`), token layout per chat message for Qwen and gpt-oss (`akv/agent/policies/utils/`), and the serving system for comparison (`akv/system/`, a patch on SGLang) |
| `third_party/ThunderAgent` | [ThunderAgent-org/ThunderAgent](https://github.com/ThunderAgent-org/ThunderAgent) | MIT | Retention policy for the replay: `ThunderAgent/scheduler/router.py` |
| `third_party/vllm-continuum` | [Hanchenli/vllm-continuum](https://github.com/Hanchenli/vllm-continuum) | Apache-2.0 | Continuum's pin logic for the replay: `vllm/v1/core/estimate_with_func.py`, `vllm/v1/core/sched/request_queue.py`. This preview pins a cache for a fixed 2 s and leaves out the time-to-live estimation of the paper, which is implemented here from the paper |
| `third_party/mori` | [cblmemo/mori](https://github.com/cblmemo/mori) | none | MORI's policy for the replay: `ThunderAgent/ThunderAgent/scheduler/router.py`. The repository has no license, so it is read as a reference and no code is taken from it |

Used without a submodule:

- SWE-bench Verified ([dataset](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified), [harness](https://github.com/SWE-bench/SWE-bench)) with an existing agent harness. The proposal names none; [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) is the candidate and is settled in #1
- The BrowseComp-Plus [dataset](https://huggingface.co/datasets/Tevatron/browsecomp-plus)
- The models [Qwen2.5-7B-Instruct-1M](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-1M) and [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b), run with Hugging Face `transformers`

Written here, because no public code provides it: caches under restricted attention and the four conditions, generation under shared noise, the states, depth and location, the calibration checks, and the simulator that replays the three policies. The three serving systems are not run. Their eviction decisions are ported to the simulator.

## Setup

The repository uses [uv](https://docs.astral.sh/uv/).

```bash
git submodule update --init   # external code in third_party/
uv sync               # measurement code and tests, no GPU needed
uv sync --extra gpu   # adds torch and transformers, for the GPU machines
uv run pytest
uv run ruff check .
```

## Roadmap

The work is tracked in the issues, in this order:

1. Record agent trajectories with existing agents and benchmarks (#1)
2. KV caches under restricted attention and the four conditions (#2)
3. Coupled generation and agreement on the action (#3)
4. Calibration checks (#4)
5. Main measurement: states and estimators (#5)
6. Depth and location of the dependence (#6)
7. Consequences for serving systems: port the three retention policies to a simulator (#7)
8. Figures, tables and paper (#8)
