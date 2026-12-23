# The measurement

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

The equations are those of the [proposal](https://github.com/raeesiarya/Auditing-KV-Cache-Retention-in-Agentic-Large-Language-Model-Serving).

## In AKV

```bash
uv run kv-retention serve akv gpt-oss-20b
uv run kv-retention known gpt-oss-20b known.json --server http://localhost:30000
uv run kv-retention measure data/runs/NAME/trajectories/RUN data/runs/NAME/results/RUN
uv run kv-retention report data/runs/NAME/results/RUN --known known.json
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

## One step in transformers

The rest of the measurement is a second implementation. It checks AKV, and it gives the states of single draws and the location.

```bash
uv run kv-retention replay data/runs/NAME/trajectories/RUN/TASK --step 3 --draws 4
```

This generates the output of a step under `New`, `Text`, `Kv` and `Full` with shared noise, and prints the actions, the agreement with `Full` (Eq. 4) and the token-level agreement (Eq. 5). `replay_step` in `kv_retention.measure.replay` does the same for any set of conditions. Conventions:

- The cache `κ_i(U)` comes from a forward pass over the tokens of `U` alone, at their original positions. `Kv` is the cache of `Full` without the entries of `O_t`.
- The attention window of gpt-oss (128 tokens in every second layer) is measured in original positions, as in AKV.
- `q_j` follows the order of vLLM: penalties, temperature, `min_p`, `top_k`, `top_p`. The repetition penalty sees the visible tokens `V` and the output. Otherwise it would pass information about `O_t` around the cache.
- `Full` is generated again and not taken from the recording, which was sampled with other noise.
- Tool calls are compared by name and arguments, as JSON with sorted keys. White space is removed at the ends of strings only.
- Answers are compared on the field `Exact Answer`, which the prompt of BrowseComp-Plus asks for, normalized as in the evaluation of SQuAD.
- An output without a valid action is the action `malformed`. For mini-swe-agent this includes every output without a tool call.

## The states of single draws

```bash
uv run kv-retention known MODEL known.json
uv run kv-retention measure data/runs/NAME/trajectories/RUN OUT --system transformers
uv run kv-retention report OUT --known known.json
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

`kv-retention measure --system transformers` also measures these at every step with old tool responses. `--analyses` without a value leaves them out, and `--analyses depth` selects one of `depth`, `rolling` and `mixed`. They add up to 25 conditions to the 7 of the states. Conditions that are the same computation at a step are computed once.

- **Depth.** `Kv` with the latest `k` old tool responses visible, for `k` = 1, 2, 4, 8, 11, 16 and 32. The main result is the agreement as a function of `k` (`E_depth_k`) and of the restored tokens (`restored_k`).
- Every draw also has its own depth, as it has its own state: the first `k` that agrees with `Full` (`first`), and the first `k` from which all larger ones agree too (`lasting`). The first can be a chance agreement. `phi_first` and `phi_lasting` are the mean numbers of restored tokens (Eq. 10). This replaces the tolerance `δ` of Eq. 7, which would turn a share over few draws into yes or no.
- Depths between two values of `k` count as the larger one.
- **Rolling cache.** Responses are dropped while the trajectory proceeds, as Cache Engineering does. As in its code, `k` counts the newest response, so `k = 12` shows 11 old ones. `loss_rolling_k` is the agreement that is lost against a cache with the same visible tokens and no earlier drop.
- All responses to one turn of the agent count as one, also as in its code.
- **Mixed caches.** `near_32` keeps the cache of `Kv` for the agent's tokens up to 32 tokens after a tool response and takes the others from `Text`; `far_32` is the opposite. `upper_25` keeps it in the layers above the lowest 25 %, `lower_25` in those below. For gpt-oss, `full_layers` and `window_layers` separate the two kinds of attention. `gain_*` is the agreement above `Text`, and `recovered_*` its share of the gain of `Kv`.

`kv-retention known` without `--server` also checks tasks of known depth, with the needed table in the 1st, 2nd or 4th latest old response.

## Consequences for serving systems

The report above includes the restore error (Eq. 11). `nu` is how often `Text` and `Kv` give different actions, so how often a causal prefill instead of an exact restore changes the action. `nu_distance` compares their distributions, which chance does not inflate.

Everything else about serving is to be measured on real servers, and none of it is implemented yet:

- **AKV:** the time of an exact restore against a causal prefill, and agents that run with and without drops (solved tasks, latency, throughput). It is built on SGLang and supports both gpt-oss and Qwen3 MoE.
- **ThunderAgent:** evictions, latency and throughput, with the code of its authors. It supports SGLang, which AKV is based on. Whether the two run together has not been tested.
