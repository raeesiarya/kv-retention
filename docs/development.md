# Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest                                  # without torch, skips the tests that need it
uv run --extra gpu pytest                      # all of them, on the CPU
uv run pytest --cov                            # with the coverage
uv run --group agents pytest -m local_model    # real agents with a 0.5B model, no CUDA
```

No test needs a GPU. The servers are replaced by stand-ins, and the programs for AKV are compiled and checked by the code of AKV. `tests/reference.py` computes the same caches with transformers, to check that the programs mean what they should.

```
src/kv_retention/
  cli.py          the command kv-retention, one module per command
  run.py          the whole experiment
  doctor.py       what a machine is missing
  processes.py    programs and servers with logs
  progress.py     progress bars
  times.py        how long a run took, and what it cost
  models/         model files, chat formats
  benchmarks/     one file per benchmark
  trajectories/   recording, and the partition of the context by source
  serving/        starting vLLM and AKV, requests to AKV
  measure/        the measurement in AKV, estimators
  calibration/    tasks with a known answer, control conditions
  cache/          the conditions
  actions/        the action of an output, and how similar two actions are
  analysis/       reports, summary and figures
tests/            one directory per directory of src/kv_retention, with the shared code on top
configs/models/   one file per model
scripts/          setting up a machine, the runs of the paper, copying the results
third_party/      external repositories, pinned as git submodules
```

Every pull request runs the same checks. The settings of ruff are in `ruff.toml`. Every function has a docstring in the Google style, also private and nested ones and the tests, with `Args`, `Returns`, `Yields` and `Raises` where they apply.

## External code

Nothing is copied into `src/`.

| Code | License | Used for |
| --- | --- | --- |
| [AKV](https://github.com/thu-nics/AKV) (submodule) | Apache-2.0 | the official code of Cache Engineering, a patch on SGLang. It serves the measurement |
| [BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus) (submodule) | MIT | its agents and retriever |
| [vLLM](https://github.com/vllm-project/vllm) | Apache-2.0 | serves the agents during the recording |
| [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) | MIT | the agent for SWE-bench Verified |
| [SWE-bench](https://github.com/SWE-bench/SWE-bench) | MIT | its evaluation |

Written here, because no public code provides it: the recorder, the conditions, the comparison of the actions, and the calibration checks.
