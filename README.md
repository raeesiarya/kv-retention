# kv-retention

Code for the project *Characterizing KV Cache Retention in Agentic LLM Serving*.

The context of an LLM agent grows with every tool response. To save GPU memory, serving systems remove old tool responses from the text or drop their KV cache entries. The two operations are not equivalent: the cache of the agent's own messages was computed with the dropped responses in view and may still carry information from them. This project measures, for every step of a trajectory, which part of the context the next action depends on.

The proposal is the specification for this repository and is kept in its own repository: [proposal](https://github.com/raeesiarya/Auditing-KV-Cache-Retention-in-Agentic-Large-Language-Model-Serving).

**Status:** the recorder for agent trajectories is implemented and tested without a GPU. No trajectories are recorded yet, since that needs a GPU. A recorded step can be replayed under the four conditions. The measurement runs in AKV, the serving system of Cache Engineering. Its requests are compiled and checked by the code of AKV on the CPU, but no request has been sent to a real server yet, since that needs CUDA. A second implementation with `transformers` is tested with small models. There are no results yet.

## Measurement

Each step of a recorded trajectory is replayed under four conditions. Consecutive conditions differ in one element.

| Condition | The step attends to | The history cache was computed with |
| --- | --- | --- |
| `New` | instructions, newest tool response | instructions |
| `Text` | instructions, own messages, newest tool response | instructions, own messages |
| `Kv` | same as `Text` | instructions, own messages, old tool responses |
| `Full` | everything | instructions, own messages, old tool responses |

The main result compares the distributions of the action under these conditions, from independent draws. The distance of `New` from `Full` is divided into the part that the text of the agent's messages removes, the part that their cache removes, and the part that needs the old tool responses themselves.

The replay with `transformers` also generates under shared Gumbel noise, which gives every single draw a state. The state is the first condition whose action agrees with `Full`:

| State | The next action needs |
| --- | --- |
| reflex | the instructions and the newest tool response |
| written | the text of the agent's own messages |
| latent | the cache of those messages, computed with the old tool responses in view |
| raw | the old tool responses themselves |

On top of the states, the project measures how many old tool responses a raw action needs (depth), where in the cache the latent information sits (location), and what the result means for serving systems: the error of restoring an evicted cache by causal prefill, and its cost on real serving systems.

Trajectories come from SWE-bench Verified and BrowseComp-Plus, with gpt-oss-20b and Qwen3-30B-A3B-Thinking-2507. Both are mixture-of-experts models with about 3.5 billion active parameters that reason before a tool call.

## Layout

```
src/kv_retention/
  trajectories/   recording trajectories and partitioning the context by source
  cache/          KV caches under restricted attention (conditions, rolling, mixed)
  generation/     generation under shared Gumbel noise, token-level agreement
  actions/        normalizing an output to its action
  measure/        agreement, states, depth, location, estimators
  calibration/    the five calibration checks
  serving/        requests to AKV, size of the KV cache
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
| `third_party/AKV` | [thu-nics/AKV](https://github.com/thu-nics/AKV) | Apache-2.0 | The official code of Cache Engineering. Reference for the drop operation and its policies (`akv/agent/policies/`), token layout per chat message for Qwen and gpt-oss (`akv/agent/policies/utils/`), and the serving system for the measurements (`akv/system/`, a patch on SGLang) |
| `third_party/ThunderAgent` | [ThunderAgent-org/ThunderAgent](https://github.com/ThunderAgent-org/ThunderAgent) | MIT | Serving system to be measured after the pilot. Not used yet |

Used without a submodule:

- SWE-bench Verified ([dataset](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified), [harness](https://github.com/SWE-bench/SWE-bench)) with an existing agent harness. The proposal names none; [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) is used
- The BrowseComp-Plus [dataset](https://huggingface.co/datasets/Tevatron/browsecomp-plus)
- The models [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) and [Qwen3-30B-A3B-Thinking-2507](https://huggingface.co/Qwen/Qwen3-30B-A3B-Thinking-2507)

Written here, because no public code provides it: the conditions, the comparison of the actions, and the calibration checks. The caches under restricted attention and the generation under shared noise are only needed to check AKV, and for the states of single draws and the location.

## Setup

The repository uses [uv](https://docs.astral.sh/uv/).

```bash
git submodule update --init   # external code in third_party/
uv sync               # measurement code and tests, no GPU needed
uv sync --extra gpu   # adds torch and transformers, for the GPU machines
uv run pytest                      # skips the replay tests, which need torch
uv run --extra gpu pytest          # all of them, on the CPU
uv run ruff check .
uv run --group agents pytest -m local_model   # real agents with a 0.5B model, no CUDA
```

## Recording trajectories

The agents run unmodified. They use a proxy as their model server, which passes every model call on to vLLM and stores it with the token ids that vLLM returns. The source of every token is read from these ids, at the special tokens that open a message, so the chat template is never rendered a second time.

```bash
scripts/serve.sh openai/gpt-oss-20b                  # vLLM, needs a GPU
scripts/record.sh swebench openai/gpt-oss-20b --slice 0:5
```

BrowseComp-Plus additionally needs its queries and an index (see its README), and for Qwen its retrieval server. The options at the end are passed to the agent:

```bash
scripts/record.sh browsecomp openai/gpt-oss-20b --searcher-type bm25 --index-path INDEX
scripts/record.sh browsecomp Qwen/Qwen3-30B-A3B-Thinking-2507 --mcp-url http://127.0.0.1:8080/mcp
```

A run is written to `data/trajectories/<benchmark>-<model>/<task>/`, and the output of the agent itself to `data/agents/`. After the evaluation of the benchmark, the outcomes are attached:

```bash
uv run python -m kv_retention.trajectories.outcomes browsecomp RUN EVALUATION_DIRECTORY
uv run python -m kv_retention.trajectories.outcomes swebench RUN REPORT.json
uv run python -m kv_retention.trajectories.check RUN
```

`load_trajectory(directory)` in `kv_retention.trajectories.store` returns the steps with their token ids, sources, sampling settings and times. Conventions:

- The tokens that open and close a message have the source of the message. Tool definitions belong to `P`, and the generation prefix that opens the output belongs to `N_t`.
- Error messages of the harness count as tool responses. Their tokens are marked in `harness`, so that results can also be reported without them.
- A call whose output the agent discarded is stored, but it is not a step.
- The time of a tool call is the time between two model calls and includes the overhead of the harness.
- The gpt-oss agent of BrowseComp-Plus uses the Responses API, for which vLLM returns no token ids. The proxy sends its requests as chat completions.
- mini-swe-agent compacts the context by default. `configs/swebench.yaml` turns this off.

## Measuring in AKV

```bash
scripts/serve_akv.sh openai/gpt-oss-20b     # AKV, needs a GPU
uv run --extra gpu python -m kv_retention.calibration.known openai/gpt-oss-20b \
    data/results/known-MODEL.json --server http://localhost:30000
uv run --extra gpu python -m kv_retention.measure.akv data/trajectories/RUN data/results/RUN
uv run python -m kv_retention.analysis.report data/results/RUN --known data/results/known-MODEL.json
```

This is the main measurement. The server runs the unmodified code of AKV. A request holds the recorded token ids and a program that says when tokens are dropped, compiled by AKV's own compiler. No chat template is rendered again. Conventions:

- `Text` drops every old tool response as soon as it is processed, so that no later token attends to it. `Kv` drops them right before the newest tool response. Positions are kept.
- Every condition has 16 independent draws. `self_full` is how often two draws of `Full` agree. `distance_c` is half the squared distance between the distributions of `c` and `Full`: 0 if they are equal, and 1 if each always gives one action and these differ. The estimate has no bias from few draws, so it can be slightly negative.
- `part_text`, `part_cache` and `part_responses` divide `distance_new` as described above. A part can be negative, if more context moves the action away from that of `Full`.
- Distances are small if the actions hardly ever repeat (`self_full` near 0). Then the values for the tool alone (`tool_*`) are the ones to read, or `overlap_*`.
- `distance_depth_k` shows the latest `k` old tool responses. `loss_distance_rolling_k` is what a rolling cache loses against the same visible tokens without earlier drops.
- `distance_full_again` compares `Full` with the ordinary request without a program, and has to be near 0. `control_distance` is how much worse it is to drop random tokens than `O_t`. `position_distance` is the effect of the shorter positions after text is removed.
- The location of the information (mixed caches) cannot be measured in AKV.
- Models with a repetition penalty (Qwen2.5) are refused, since the penalty may count dropped tokens, which would pass information around the cache.
- The known tasks report how often each condition submits the right code. In the `latent` task the agent has read the code and only wrote that it will submit it. Its result is not known in advance: if `Kv` is right more often than `Text`, the model carries the code in the cache of its own message. Qwen2.5-1.5B does not.

## Replaying a step with `transformers`

The rest of the measurement is a second implementation. It checks AKV, and it gives the states of single draws and the location.

```bash
uv run --extra gpu python -m kv_retention.measure.replay data/trajectories/RUN/TASK --step 3 --draws 4
```

This generates the output of a step under `New`, `Text`, `Kv` and `Full` with shared noise, and prints the actions, the agreement with `Full` (Eq. 4) and the token-level agreement (Eq. 5). `replay_step` in `kv_retention.measure.replay` does the same for any set of conditions. Conventions:

- The cache `κ_i(U)` comes from a forward pass over the tokens of `U` alone, at their original positions. `Kv` is the cache of `Full` without the entries of `O_t`.
- The attention window of gpt-oss (128 tokens in every second layer) is measured in original positions, as in AKV.
- `q_j` follows the order of vLLM: penalties, temperature, `min_p`, `top_k`, `top_p`. The repetition penalty sees the visible tokens `V` and the output. Otherwise it would pass information about `O_t` around the cache.
- `Full` is generated again and not taken from the recording, which was sampled with other noise.
- Tool calls are compared by name and arguments, as JSON with sorted keys. White space is removed at the ends of strings only.
- Answers are compared on the field `Exact Answer`, which the prompt of BrowseComp-Plus asks for, normalized as in the evaluation of SQuAD.
- An output without a valid action is the action `malformed`. For mini-swe-agent this includes every output without a tool call.

## Measuring the states

```bash
uv run --extra gpu python -m kv_retention.calibration.known MODEL data/results/known-MODEL.json
uv run --extra gpu python -m kv_retention.measure.run data/trajectories/RUN data/results/RUN
uv run python -m kv_retention.analysis.report data/results/RUN --known data/results/known-MODEL.json
```

The run stores one file per step and continues where it stopped. `--shard 0/4` to `--shard 3/4` divide it among four processes. The report has the shares of the states (Eq. 8), `γ` (Eq. 9), `π_O` (Eq. 10), the calibration, and the breakdowns by tool, step, context length and outcome. Conventions:

- Every step is measured with 16 draws. All draws share the cache of the prompt.
- The main results are over the steps with old tool responses. At the other steps `Text`, `Kv` and `Full` are the same computation. Results over all steps are reported next to them.
- Intervals are 95 % percentile intervals of a bootstrap over trajectories.
- For a shell, the breakdown by tool uses the program that is run, such as `bash:grep`.
- The random control drops `|O_t|` tokens once per step, drawn from the seed.
- The identity check repeats `Full` with the draws in two batches and the prompt in other chunks.
- Two `malformed` actions agree, so the report gives their share. If it is high, the agreement is inflated.
- The known tasks count only the draws in which `Full` submits the right code.
- The deviations of the calibration are shown with their intervals next to the results. Large ones print a warning, which changes no result.
- Every quantity is a share over draws. No threshold turns the agreement of a step into yes or no.
- The agreement compares single draws. Once two outputs diverge, the shared noise couples them only loosely, and two conditions with the same distribution over actions can disagree by chance. This counts as `raw`. The distributions are therefore also compared, over pairs of draws with independent noise. `self_full` is how often two draws of `Full` agree. `distance_c` is half the squared distance between the distributions of `c` and `Full`: 0 if they are equal, and 1 if each always gives one action and these differ. It is also small if the actions hardly ever repeat, so `overlap_c` divides by how often they do: 1 if the distributions are equal, 0 if they share no action. Both are estimated without the bias that few draws would give, so a distance can be slightly negative and an overlap slightly above 1. With few repeats (`self_full` near 0) neither says much, and `tool_*` is the one to read.
- Next to the exact action (Eq. 4), the states are also reported for the same tools with any arguments (`tool_*`). For a shell the tool is the program.
- Results record the versions of torch and transformers. Results of other versions or settings are not added to the same directory.

## Depth and location

The same run measures these at every step with old tool responses. `--analyses` without a value leaves them out, and `--analyses depth` selects one of `depth`, `rolling` and `mixed`. They add up to 25 conditions to the 7 of the states. Conditions that are the same computation at a step are computed once.

- **Depth.** `Kv` with the latest `k` old tool responses visible, for `k` = 1, 2, 4, 8, 11, 16 and 32. The main result is the agreement as a function of `k` (`E_depth_k`) and of the restored tokens (`restored_k`).
- Every draw also has its own depth, as it has its own state: the first `k` that agrees with `Full` (`first`), and the first `k` from which all larger ones agree too (`lasting`). The first can be a chance agreement. `phi_first` and `phi_lasting` are the mean numbers of restored tokens (Eq. 10). This replaces the tolerance `δ` of Eq. 7, which would turn a share over few draws into yes or no.
- Depths between two values of `k` count as the larger one.
- **Rolling cache.** Responses are dropped while the trajectory proceeds, as Cache Engineering does. As in its code, `k` counts the newest response, so `k = 12` shows 11 old ones. `loss_rolling_k` is the agreement that is lost against a cache with the same visible tokens and no earlier drop.
- All responses to one turn of the agent count as one, also as in its code.
- **Mixed caches.** `near_32` keeps the cache of `Kv` for the agent's tokens up to 32 tokens after a tool response and takes the others from `Text`; `far_32` is the opposite. `upper_25` keeps it in the layers above the lowest 25 %, `lower_25` in those below. For gpt-oss, `full_layers` and `window_layers` separate the two kinds of attention. `gain_*` is the agreement above `Text`, and `recovered_*` its share of the gain of `Kv`.

`kv_retention.calibration.known` also checks tasks of known depth, with the needed table in the 1st, 2nd or 4th latest old response.

## Consequences for serving systems

The report above includes the restore error (Eq. 11). `nu` is how often `Text` and `Kv` give different actions, so how often a causal prefill instead of an exact restore changes the action. `nu_distance` compares their distributions, which chance does not inflate.

Everything else about serving is to be measured on real servers, and none of it is implemented yet:

- **AKV:** the time of an exact restore against a causal prefill, and agents that run with and without drops (solved tasks, latency, throughput). It is built on SGLang and supports both gpt-oss and Qwen3 MoE.
- **ThunderAgent:** evictions, latency and throughput, with the code of its authors. It supports SGLang, which AKV is based on. Whether the two run together has not been tested.

## Roadmap

The work is tracked in the issues, in this order:

1. Record agent trajectories (#1)
2. Replay one step under the four conditions (#2)
3. Measure the states (#5)
4. Depth and location (#6)
5. Consequences for serving systems (#7)
