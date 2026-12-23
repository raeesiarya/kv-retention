# Running an experiment

```bash
uv run --extra gpu kv-retention run --models gpt-oss-20b --tasks 5 --name pilot
```

For every model, `run` does these steps. `--steps` chooses some of them.

1. `known`: AKV runs tasks with a known answer. The run stops if `Full` mostly fails them, or if `New` solves tasks that it cannot solve without the code. `--ignore-known` goes on.
2. `record`: vLLM serves the agents of the benchmarks. The tasks are a random part of each benchmark, always the same one, and more tasks contain the ones of fewer tasks. Data that is missing is downloaded.
3. `measure`: AKV measures every step. `--steps-per-task 10` measures 10 random steps of every task instead, which is much cheaper.
4. `evaluate`: the official evaluation of each benchmark tells which tasks were solved. SWE-bench needs Docker. BrowseComp-Plus uses Qwen3-32B as the judge, which needs a GPU of about 80 GB or several smaller ones. Without it, leave the step out: `--steps known record measure report`.
5. `report`: tables for every benchmark and model, and a comparison of all of them.

## Results

```
data/runs/NAME/
  summary/        summary.md, summary.csv and the figures, over all models and benchmarks
  results/        one directory per benchmark and model: report.json, report.csv, one file per step
  trajectories/   the recorded model calls
  known-MODEL.json
  agents/ evaluation/   the output of the agents and of the evaluation
  logs/           the output of every program
  commands/       the options, the model files and the commit of every start
```

## Interruptions

The same command continues a run. Finished steps are not repeated, and a step that was interrupted continues with the tasks that are left. A run with other `--tasks`, `--steps-per-task`, `--draws`, `--analyses`, `--seed`, `--max-tokens` or `--context-length` needs another `--name`.

If a server stops, the whole run stops, and so do all programs that it started. The recording also stops the run if a trajectory has problems. Look at the output of `kv-retention check`. `--steps measure evaluate report` goes on without repeating it.

## The machine

`kv-retention doctor` shows what is missing. With `--steps` and `--benchmarks` it only checks what these need.

- Several GPUs: `--vllm-options="--tensor-parallel-size 2" --akv-options="--tp-size 2"`
- Another disk: `--data-dir /big/disk`
- Ports in use: `--vllm-port`, `--akv-port`, `--proxy-port`, `--search-port`
