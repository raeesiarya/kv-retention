# Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run pytest                                  # without torch, skips the tests that need it
uv run --extra gpu pytest                      # all of them, on the CPU
uv run --group agents pytest -m local_model    # real agents with a 0.5B model, no CUDA
```

No test needs a GPU. The servers are replaced by stand-ins, and the programs for AKV are compiled and checked by the code of AKV.

```
src/kv_retention/
  cli.py          the command kv-retention, one module per command
  run.py          the whole experiment
  doctor.py       what a machine is missing
  processes.py    programs and servers with logs
  models/         model files, chat formats
  benchmarks/     one file per benchmark
  trajectories/   recording, and the partition of the context by source
  serving/        starting vLLM and AKV, requests to AKV, size of the KV cache
  measure/        the measurement in AKV and in transformers, estimators
  calibration/    tasks with a known answer, control conditions
  cache/          KV caches under restricted attention
  generation/     generation under shared noise
  actions/        when two outputs are the same action
  analysis/       reports, summary and figures
configs/models/   one file per model
third_party/      external repositories, pinned as git submodules
```

## External code

Nothing is copied into `src/`.

| Code | License | Used for |
| --- | --- | --- |
| [AKV](https://github.com/thu-nics/AKV) (submodule) | Apache-2.0 | the official code of Cache Engineering, a patch on SGLang. It serves the measurement |
| [BrowseComp-Plus](https://github.com/texttron/BrowseComp-Plus) (submodule) | MIT | its agents, retriever and evaluation |
| [ThunderAgent](https://github.com/ThunderAgent-org/ThunderAgent) (submodule) | MIT | a serving system to be measured after the pilot. Not used yet |
| [vLLM](https://github.com/vllm-project/vllm) | Apache-2.0 | serves the agents during the recording |
| [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent) | MIT | the agent for SWE-bench Verified |
| [SWE-bench](https://github.com/SWE-bench/SWE-bench) | MIT | its evaluation |

Written here, because no public code provides it: the recorder, the conditions, the comparison of the actions, and the calibration checks. The caches under restricted attention and the generation under shared noise are only needed to check AKV, and for the states of single draws and the location.
