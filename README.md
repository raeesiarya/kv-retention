# kv-retention

[![Tests](https://github.com/raeesiarya/kv-retention/actions/workflows/tests.yml/badge.svg)](https://github.com/raeesiarya/kv-retention/actions/workflows/tests.yml)
[![Coverage](https://raw.githubusercontent.com/raeesiarya/kv-retention/badges/coverage.svg)](https://github.com/raeesiarya/kv-retention/actions/workflows/tests.yml)

Which part of its context does the next action of an LLM agent depend on?

The context of an agent grows with every tool response. To save GPU memory, serving systems remove old tool responses from the text, or drop their entries from the KV cache. The two are not the same: the cache of the agent's own messages was computed while the old responses were visible, and may still carry information from them. `kv-retention` records agents on real benchmarks, repeats every step with parts of the context removed, and measures how much the next action changes.

| Condition | The next action sees |
| --- | --- |
| `New` | instructions, newest tool response |
| `Text` | also the agent's own messages, as if the old responses had never been there |
| `Kv` | the same tokens, with the cache that was computed while the old responses were visible |
| `Full` | everything |

**Status:** tested without a GPU only, with stand-ins for the servers. There are no results yet.

## Requirements

| For | Needed |
| --- | --- |
| Reports, figures and tests | [uv](https://docs.astral.sh/uv/) and git |
| A run | also Linux with an NVIDIA GPU (driver 580 or later), the CUDA 13 toolkit, Rust and a C++20 compiler |
| SWE-bench Verified | also Docker |
| BrowseComp-Plus | also the Java 21 development kit (JDK) |

## Install

```bash
git clone --recurse-submodules https://github.com/raeesiarya/kv-retention.git
cd kv-retention
scripts/setup.sh           # on a GPU machine with Ubuntu: installs everything, also CUDA and the servers
uv sync                    # elsewhere, for reports and figures only
```

`uv run --extra gpu kv-retention doctor` shows what a machine is still missing. After `scripts/setup.sh`, `scripts/paper.sh` runs in the same terminal. For other commands, such as `uv`, open a new terminal or run `source scripts/environment.sh`.

## Run

```bash
uv run kv-retention run --models gpt-oss-20b --tasks 5 --name pilot --dry-run  # only prints the commands
uv run kv-retention run --models gpt-oss-20b --tasks 5 --name pilot
```

This starts the servers, runs the agents, measures every step, times the restore of a cache, evaluates the tasks and writes the reports. The same command continues an interrupted run. The results are in `results/pilot`, and `summary/summary.md` is the place to start.

`scripts/paper.sh` runs the models, benchmarks and tasks of the paper, and with `--background` first it goes on after you log out. A model is a file in `configs/models`, and a benchmark is a file in `src/kv_retention/benchmarks`.

## Copy the results from the GPU machine

Everything that a run writes is in `results/`. On your own computer:

```bash
cp .env.example .env        # once, then fill in the address of the machine
scripts/pull_results.sh     # again at any time, it only copies what is new
```

## More

- [Running an experiment](docs/running.md): the steps, the results, several GPUs
- [The measurement](docs/measurement.md): the conditions, the quantities and their conventions
- [Recording trajectories](docs/recording.md), also with an agent of your own
- [Development](docs/development.md): tests, layout, external code

## License

MIT, see [LICENSE](LICENSE). The code in `third_party/` has its own licenses.
