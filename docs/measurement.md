# The measurement

Every step of a recorded trajectory is measured under four conditions. Consecutive conditions differ in one element.

| Condition | The step attends to | The history cache was computed with |
| --- | --- | --- |
| `New` | instructions, newest tool response | instructions |
| `Text` | instructions, own messages, newest tool response | instructions, own messages |
| `Kv` | same as `Text` | instructions, own messages, old tool responses |
| `Full` | everything | instructions, own messages, old tool responses |

The result compares the distributions of the action under these conditions, from independent draws. The distance of `New` from `Full` is divided into the part that the text of the agent's messages removes, the part that their cache removes, and the part that needs the old tool responses themselves. The definitions are in the [proposal](https://github.com/raeesiarya/Auditing-KV-Cache-Retention-in-Agentic-Large-Language-Model-Serving).

```bash
uv run kv-retention serve akv gpt-oss-20b
uv run kv-retention known gpt-oss-20b known.json
uv run kv-retention measure results/NAME/trajectories/RUN results/NAME/results/RUN
uv run kv-retention report results/NAME/results/RUN --known known.json
```

The server runs the code of AKV. One small patch, `third_party/akv-gpt-oss-a100.patch`, makes gpt-oss read prompts 13 times faster on an A100 and does not change the outputs. A request holds the recorded token ids and a program that says when tokens are dropped, compiled by AKV's own compiler. No chat template is rendered again. `measure` stores one file per step and continues where it stopped.

## Conditions

- `Text` drops every old tool response as soon as it is processed, so that no later token attends to it. `Kv` drops them right before the newest tool response. Positions are kept.
- `depth_k` is `Kv` with the latest `k` old tool responses visible, for `k` = 1, 4 and 11.
- `rolling_12` drops responses while the trajectory proceeds, as Cache Engineering does. As in its code, `k` counts the newest response, so it shows 11 old ones.
- All responses to one turn of the agent count as one, also as in its code.
- `--analyses` without a value leaves out depth and the rolling cache, and `--analyses depth` selects one of them. Conditions that are the same computation at a step are measured once.
- Models with a repetition penalty are refused, since the penalty may count dropped tokens, which would pass information around the cache.

## Actions

- The similarity of two actions is the share of their words that both have: the number of shared words divided by the number of words in at least one of them (the Jaccard index). Words are the letters and digits in the values of the arguments or in the answer, in lower case. A tool call and an answer have similarity 0.
- Names of tools do not count, because gpt-oss sometimes adds the channel to them (`searchcommentary`).
- Every quantity is also reported for exact actions (`exact_*`). Tool calls are then compared by name and arguments, as JSON with sorted keys. White space is removed at the ends of strings only.
- Of an answer, only the field `Exact Answer`, which the prompt of BrowseComp-Plus asks for, is compared, normalized as in the evaluation of SQuAD.
- An output without a valid action is the action `malformed`. For mini-swe-agent this includes every output without a tool call. Two `malformed` actions have similarity 1, so the report gives their share (`malformed_*`).
- Every quantity is also reported for the tool alone, with any arguments (`tool_*`). For a shell the tool is the program that is run, such as `bash:grep`.

## Quantities

- Every condition has 16 independent draws. `self_c` is the mean similarity of two draws of `c`, and `exact_self_c` is how often they are equal.
- `distance_c` is the mean similarity of two draws within `c` and within `Full`, minus the mean similarity between the two: 0 if the distributions are equal, and 1 if each always gives one action and these share no words. For `exact_*` it is half the squared distance between the distributions. The estimate has no bias from few draws, so it can be slightly negative.
- `part_text`, `part_cache` and `part_responses` divide `distance_new` as described above. A part can be negative, if more context moves the action away from that of `Full`.
- Distances are small if two draws of the same condition share few words (`self_full` near 0). Then `tool_*` is the one to read, or `overlap_c`, which divides the similarity between the conditions by that within them: 1 if the distributions are equal, 0 if they share no words.
- `nu_distance` is the distance between `Text` and `Kv`: the error of restoring a cache by causal prefill instead of exactly.
- `distance_depth_k` and `restored_k` give the distance as a function of the restored tokens. `loss_distance_rolling_12` is what the rolling cache loses against `depth_11`, which shows the same tokens without earlier drops.
- The breakdown `detail` divides the steps by the recorded action. `only in old`: it has a word of at least three characters that an old tool response has, and that is nowhere in what `Text` and `Kv` show (`only_in_old` in the file of the step lists them). There the cache is the only other place the detail could come from. `restore.pdf` compares `nu_distance` between the two groups. The groups do not depend on the measured draws.
- `pi_old` is the share of the context that old tool responses hold.
- The main results are over the steps with old tool responses. At the other steps `Text`, `Kv` and `Full` are the same computation. Results over all steps are reported next to them.
- `--steps-per-task` measures that many random steps with old tool responses in every task. All tasks then count about the same, whereas a long one counts more if all steps are measured.
- Intervals are 95 % percentile intervals of a bootstrap over trajectories.

## Calibration

- `distance_full_again` compares `Full` with the ordinary request without a program, and has to be near 0.
- `position_distance` is the effect of the shorter positions after text is removed.
- The known tasks report how often each condition submits the right code. In the `latent` task the agent has read the code and only wrote that it will submit it. Its result is not known in advance: if `Kv` is right more often than `Text`, the model carries the code in the cache of its own message.

Large deviations print a warning next to the results, which changes no result.

## Restoring a cache

The distances say how much the action changes. `kv-retention latency` measures what a server pays for it, in the case where the old tool responses were dropped and the cache was then evicted:

- `exact`: the server restores the cache of `Kv`. It reads the whole prompt again and drops the old tool responses as before. A copy of the cache on another device would avoid this, and is not measured.
- `prefill`: the server reads the prompt without the old tool responses, as an ordinary request. This gives the cache of `Text` at contiguous positions (`text_contiguous`).

For each case the time to the first token is the time of a request that generates one token. The cache of the server is emptied before every request, one request runs at a time, and every request is timed 5 times. The 30 steps are spread by rank over the prompt lengths of all steps with old tool responses. The server also counts the tokens of the prompt and those it found in a cache, which has to be 0 here.

The summary reports the medians, the times against the prompt length (`latency.*`), and the size of the cache with and without the old tool responses. The size is not measured. It is the number of tokens times the bytes that one token takes, from `config.json` of the model: a key and a value per layer and head, at the number format of the model. Layers with sliding attention, half of those in gpt-oss, only keep their window.

The times are those of one machine. The numbers of tokens and the sizes do not depend on it.
