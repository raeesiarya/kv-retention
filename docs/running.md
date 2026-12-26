# Running an experiment

```bash
uv run --extra gpu kv-retention run --models gpt-oss-20b --tasks 5 --name pilot
```

For every model, `run` does these steps. `--steps` chooses some of them.

1. `known`: AKV runs tasks with a known answer. The run stops if `Full` mostly fails them, or if `New` solves tasks that it cannot solve without the code. `--ignore-known` goes on.
2. `record`: vLLM serves the agents of the benchmarks. The tasks are a random part of each benchmark, always the same one, and more tasks contain the ones of fewer tasks. Data that is missing is downloaded.
3. `measure`: AKV measures every step. `--steps-per-task 10` measures 10 random steps of every task instead, which is much cheaper.
4. `latency`: AKV times the restore of a cache after an eviction, on 30 steps per benchmark. It runs alone on the server, after the measurement. See [the measurement](measurement.md#restoring-a-cache).
5. `evaluate`: the official evaluation of SWE-bench tells which tasks were solved. It needs Docker and no GPU. It can also run later, with `--steps evaluate report`. The answers for BrowseComp-Plus are not evaluated, since its judge is a model that needs a large GPU. Their outcome is `unknown` in the report.
6. `report`: tables for every benchmark and model, and a comparison of all of them.

## Results

```
results/NAME/
  summary/        summary.md, summary.csv and the figures, over all models and benchmarks
  results/        one directory per benchmark and model: report.json, report.csv, one file per step
  latency/        one directory per benchmark and model: one file per timed step
  trajectories/   the recorded model calls
  known-MODEL.json
  agents/ evaluation/   the output of the agents and of the evaluation
  logs/           the output of every program, and times.jsonl
  commands/       the options, the model files and the commit of every start
```

## Progress and costs

The terminal shows one line for what runs now. While the agents work, it is a bar of the finished tasks with the time that is left. Otherwise it is the last line of the log, which often is the bar of the program itself. With `scripts/paper.sh --background`, `tail -f` shows the same.

```bash
uv run kv-retention times results/pilot --price 1.41             # the time and the costs of every part
uv run kv-retention times results/pilot --price 1.41 --tasks 25  # also an estimate for 25 tasks
```

The price is that of the machine per hour. `run` prints the same table at the end, with the costs if it gets `--price`. Time in which the machine runs and `kv-retention` does not is not included.

## Interruptions

The same command continues a run. Finished steps are not repeated, and a step that was interrupted continues with the tasks that are left. A run with other `--tasks`, `--steps-per-task`, `--draws`, `--analyses`, `--seed`, `--max-tokens` or `--context-length` needs another `--name`.

If a server stops, the whole run stops, and so do all programs that it started. The recording also stops the run if a trajectory has problems. Look at the output of `kv-retention check`. `--steps measure evaluate report` goes on without repeating it.

## The outputs

Every generated output is kept as token ids with their log probabilities, in a `.npz` file next to the JSON file of its step, so other analyses need no GPU. `load_outputs(path)` in `kv_retention.trajectories.store` reads them, for the path of the JSON file:

```python
path = Path("results/NAME/results/RUN/TASK/0007.json")
outputs = load_outputs(path)
print(tokenizer.decode(outputs["kv"][0]))  # the first of the 16 draws under Kv
logprobs = load_outputs(path, logprobs=True)  # the same shape
```

The log probabilities are those of the condition that generated the output, with the temperature and before `top_k` and `top_p`.

## The machine

`kv-retention doctor` shows what is missing. With `--steps` and `--benchmarks` it only checks what these need.

- Several GPUs: `--vllm-options="--tensor-parallel-size 2" --akv-options="--tp-size 2"`
- AKV always starts with `--disable-drop-aware-eviction`, and with the check of SGLang on its count of cache pages set to warn. Without them the server stopped during long runs. The reasons are in `serving/serve.py`.
- A GPU that is not busy during the measurement: a higher `--measure-workers`. It does not change the results, and can differ between two starts of the same run. Above 8, the known tasks use it too.
- Another disk: `--data-dir /big/disk` for the downloads, `--results-dir` for the results
- Ports in use: `--vllm-port`, `--akv-port`, `--proxy-port`, `--search-port`
