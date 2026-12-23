"""SWE-bench Verified with mini-swe-agent. See https://www.swebench.com."""

import json
from pathlib import Path

from kv_retention import paths
from kv_retention.benchmarks.base import Benchmark, Job

AGENT = "mini-swe-agent==3.1.0"
HARNESS = "swebench==5.0.2"
CONFIG = paths.ROOT / "configs" / "mini-swe-agent.yaml"
EXPORT = paths.ROOT / "scripts" / "export_swebench.py"


class SweBench(Benchmark):
    """Fix issues in Python repositories, with a shell."""

    name = "swebench"
    requirements = ("docker",)
    evaluation_requirements = ("docker",)

    def prepare(self, job: Job) -> Path:
        """Export the tasks once, for all runs.

        Args:
            job: The benchmark with one model.

        Returns:
            The file with the text of every task.
        """
        tasks = job.downloads / "swebench-verified.jsonl"
        if not tasks.exists():
            command = ["uv", "run", "--no-project", "--with", "datasets", "python"]
            job.runner.run("swebench-tasks", [*command, str(EXPORT), str(tasks)])
        return tasks

    def record(self, job: Job, tasks: Path) -> None:
        """Run mini-swe-agent, which skips the tasks that are done.

        Args:
            job: The benchmark with one model.
            tasks: The file from `prepare`. The agent loads the tasks itself.
        """
        command = ["uvx", "--from", AGENT, "--with", "datasets", "mini-extra", "swebench"]
        command += ["--subset", "verified", "--split", "test"]
        # The tasks are sorted by repository, so the first ones would be one repository.
        command += ["--shuffle", "--slice", f"0:{job.tasks or ''}"]
        command += ["--workers", str(job.workers), "--output", str(job.agent)]
        command += ["-c", "swebench.yaml", "-c", str(CONFIG)]
        command += ["-c", f"model.model_kwargs.api_base={job.model_url}"]
        command += ["-m", f"hosted_vllm/{job.model.name}"]
        job.runner.run(f"record-{self.name}-{job.model.label}", command)

    def finished(self, job: Job) -> int | None:
        """Count the patches. The agent adds one after every task.

        Args:
            job: The benchmark with one model.

        Returns:
            The number of patches, or None while the file is being written.
        """
        path = job.agent / "preds.json"
        try:
            return len(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else 0
        except ValueError:
            return None

    def evaluate(self, job: Job) -> dict[str, dict]:
        """Run the official evaluation, in Docker.

        Args:
            job: The benchmark with one model.

        Returns:
            The outcome of every task, see `read_report`. Empty in a dry run.
        """
        command = ["uvx", "--from", HARNESS, "python", "-m", "swebench.harness.run_evaluation"]
        command += ["--dataset_name", "SWE-bench/SWE-bench_Verified", "--split", "test"]
        command += ["--predictions_path", str(job.agent / "preds.json")]
        command += ["--max_workers", str(job.workers), "--run_id", "kv-retention"]
        command += ["--report_dir", str(job.evaluation)]
        # The harness keeps its logs in the current directory and continues from them.
        job.runner.run(f"evaluate-{self.name}-{job.model.label}", command, cwd=job.evaluation)
        if job.runner.dry:
            return {}
        (report,) = job.evaluation.glob("*.kv-retention.json")
        return read_report(report)


def read_report(report: Path) -> dict[str, dict]:
    """Read the outcomes from the report of the official evaluation.

    Args:
        report: The JSON file that the evaluation wrote.

    Returns:
        For every task id `success` and `status`. `success` is None if the harness failed to
        evaluate the patch.
    """
    data = json.loads(report.read_text(encoding="utf-8"))
    outcomes = {}
    for key, success in (
        ("unresolved_ids", False),
        ("empty_patch_ids", False),
        ("error_ids", None),
        ("infra_failure_ids", None),
        ("resolved_ids", True),
    ):
        for task_id in data.get(key, []):
            outcomes[task_id] = {"success": success, "status": key.removesuffix("_ids")}
    return outcomes
