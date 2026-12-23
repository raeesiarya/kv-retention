# Adding a benchmark

Add one file to `src/kv_retention/benchmarks` with a subclass of `Benchmark`. It is found by itself, and `kv-retention list` shows it.

```python
"""My benchmark with its own agent."""

from pathlib import Path

from kv_retention.benchmarks.base import Benchmark, Job


class MyBenchmark(Benchmark):
    name = "mybenchmark"
    description = "one line for kv-retention list"
    requirements = ("docker",)  # names in kv_retention/doctor.py

    def prepare(self, job: Job) -> Path:
        tasks = job.downloads / "mybenchmark.jsonl"
        if not tasks.exists():
            job.runner.run("mybenchmark-tasks", ["my-download", str(tasks)])
        return tasks

    def record(self, job: Job, tasks: Path) -> None:
        command = ["my-agent", "--base-url", job.model_url, "--model", job.model.name]
        command += ["--limit", str(job.tasks or 0), "--output", str(job.agent)]
        job.runner.run(f"record-{self.name}-{job.model.label}", command)

    def evaluate(self, job: Job) -> dict[str, dict]:
        job.runner.run(f"evaluate-{self.name}-{job.model.label}", ["my-evaluation", str(job.agent)])
        return {} if job.runner.dry else {"task-1": {"success": True, "status": "resolved"}}
```

- **The agent** needs no change. It must use an OpenAI-compatible server at `job.model_url`, with chat completions or the Responses API without streaming, and it must keep the whole context: no compaction.
- **`prepare`** returns the text of every task as `.jsonl` with `id` and `text`, or as `.tsv`. The text must occur in the first user message of the agent. The ids are those that `evaluate` returns.
- **`answers`** is `None` if the agent has to call a tool in every output. Otherwise it is a function that turns an answer in plain text into what is compared, such as `exact_answer` in `browsecomp.py`. Two answers are the same action if the results are equal.
- **Programs** run with `job.runner`: `run` for one, `run_all` for several at the same time, `server` for one that runs during a `with` block. This gives logs, dry runs, and an end to all of them if something fails.
- **An interrupted run** calls `record` again. The agent should skip the tasks that it has finished.

`swebench.py` is a short example, and `browsecomp.py` one with a server and downloads. `uv run pytest tests/test_configs.py` checks the file.
