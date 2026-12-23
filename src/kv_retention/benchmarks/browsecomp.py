"""BrowseComp-Plus with its own agents and retriever. https://github.com/texttron/BrowseComp-Plus"""

import json
import random
import re
import shutil
from pathlib import Path

from kv_retention import paths
from kv_retention.actions.parse import normalize_answer
from kv_retention.benchmarks.base import Benchmark, Job
from kv_retention.doctor import gpu_count

SOURCE = paths.THIRD_PARTY / "BrowseComp-Plus"
QUERIES = SOURCE / "topics-qrels" / "queries.tsv"
DECRYPTED = SOURCE / "data" / "browsecomp_plus_decrypted.jsonl"
INDEX = SOURCE / "indexes" / "bm25"
SEARCHER = ["--searcher-type", "bm25", "--index-path", str(INDEX)]
PYTHON = ["uv", "run", "--project", str(SOURCE), "python"]

EXACT_ANSWER = re.compile(
    r"Exact Answer\W*?:\**(.*?)(?=\n\W*(?:Confidence|Exact Answer)\W*?:|\Z)", re.DOTALL
)


def exact_answer(text: str) -> str:
    """The field "Exact Answer" that the prompt asks for, or the whole text without it."""
    fields = EXACT_ANSWER.findall(text)
    return normalize_answer(fields[-1] if fields and fields[-1].strip() else text)


def choose_queries(path: Path, out: Path, tasks: int | None) -> None:
    """A random part of the queries. More tasks contain the ones of fewer tasks, as with the
    --shuffle of mini-swe-agent."""
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(42).shuffle(lines)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{line}\n" for line in lines[:tasks]), encoding="utf-8")


class BrowseComp(Benchmark):
    name = "browsecomp"
    description = "BrowseComp-Plus: answer hard questions by searching a fixed corpus"
    requirements = ("java", "submodule:BrowseComp-Plus")
    evaluation_requirements = ("gpu", "submodule:BrowseComp-Plus")
    answers = staticmethod(exact_answer)

    def prepare(self, job: Job) -> Path:
        """The queries and the index, from the sources that BrowseComp-Plus names."""
        if not QUERIES.exists() or not DECRYPTED.exists():
            part = QUERIES.with_suffix(".part")  # an interrupted download leaves no queries
            script = str(SOURCE / "scripts_build_index" / "decrypt_dataset.py")
            command = [*PYTHON, script, "--output", str(DECRYPTED), "--generate-tsv", str(part)]
            job.runner.run("browsecomp-queries", command)
            if not job.runner.dry:
                part.replace(QUERIES)
        # The download continues where it stopped, and does nothing if it is complete.
        command = ["uvx", "--from", "huggingface_hub", "hf", "download"]
        command += ["Tevatron/browsecomp-plus-indexes", "--repo-type", "dataset"]
        command += ["--include", "bm25/*", "--local-dir", str(INDEX.parent)]
        job.runner.run("browsecomp-index", command)
        queries = job.shared / "queries.tsv"
        if not job.runner.dry:
            choose_queries(QUERIES, queries, job.tasks)
        return queries

    def record(self, job: Job, tasks: Path) -> None:
        name = f"record-{self.name}-{job.model.label}"
        if job.model.format == "harmony":
            # The agent for gpt-oss, which searches by itself and uses the Responses API.
            command = [*PYTHON, "search_agent/oss_client.py", "--model", job.model.name]
            command += ["--query", str(tasks), "--model-url", job.model_url]
            command += ["--output-dir", str(job.agent), "--num-threads", str(job.workers)]
            job.runner.run(name, [*command, *SEARCHER], cwd=SOURCE)
            return
        # The agent for all other models. It runs one query at a time and names its files by
        # the second, so every worker gets a part of the queries and a directory of its own.
        lines = [] if job.runner.dry else tasks.read_text(encoding="utf-8").splitlines(True)
        commands = {}
        for worker in range(job.workers if job.runner.dry else min(job.workers, len(lines))):
            part = job.agent / f"part-{worker}"
            if not job.runner.dry:
                part.mkdir(parents=True, exist_ok=True)
                mine = "".join(lines[worker :: job.workers])
                (part / "queries.tsv").write_text(mine, encoding="utf-8")
            command = [*PYTHON, "search_agent/qwen_client.py", "--model", job.model.name]
            command += ["--query", str(part / "queries.tsv"), "--model-server", job.model_url]
            command += ["--mcp-url", f"http://127.0.0.1:{job.search_port}/mcp"]
            commands[f"{name}-{worker}"] = [*command, "--output-dir", str(part)]
        server = [*PYTHON, "searcher/mcp_server.py", *SEARCHER, "--port", str(job.search_port)]
        with job.runner.server(f"search-{job.model.label}", server, job.search_port, cwd=SOURCE):
            job.runner.run_all(commands, cwd=SOURCE)
        # The evaluation reads one directory.
        for file in job.agent.glob("part-*/run_*.json"):
            shutil.copy(file, job.agent / f"{file.parent.name}-{file.name}")

    def evaluate(self, job: Job) -> dict[str, dict]:
        """The judge is the one of BrowseComp-Plus, Qwen3-32B. It uses all GPUs that it can be
        divided among, which is a power of two."""
        gpus = 1 if job.runner.dry else max(gpu_count(), 1)
        command = [*PYTHON, "scripts_evaluation/evaluate_run.py", "--input_dir", str(job.agent)]
        command += ["--eval_dir", str(job.evaluation), "--ground_truth", str(DECRYPTED)]
        command += ["--tensor_parallel_size", str(2 ** (gpus.bit_length() - 1))]
        job.runner.run(f"evaluate-{self.name}-{job.model.label}", command, cwd=SOURCE)
        return {} if job.runner.dry else read_evaluations(job.evaluation)


def read_evaluations(directory: Path) -> dict[str, dict]:
    """`success` is None if the judge gave no verdict on a completed answer."""
    outcomes = {}
    for path in sorted(directory.rglob("*_eval.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        completed = result["is_completed"] and bool(result["response"])
        success = result["judge_result"].get("correct") if completed else False
        status = "completed" if completed else "incomplete"
        outcomes[str(result["query_id"])] = {"success": success, "status": status}
    return outcomes
