"""BrowseComp-Plus with its own agents and retriever.

The answers are not evaluated, since the official judge is a model that needs a large GPU.
See https://github.com/texttron/BrowseComp-Plus.
"""

import random
import re
from pathlib import Path

from kv_retention import paths
from kv_retention.actions.parse import normalize_answer
from kv_retention.benchmarks.base import Benchmark, Job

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
    """Read the field "Exact Answer" that the prompt asks for.

    Args:
        text: The final answer of the agent.

    Returns:
        The last such field, or the whole text without one, normalized.
    """
    fields = EXACT_ANSWER.findall(text)
    return normalize_answer(fields[-1] if fields and fields[-1].strip() else text)


def choose_queries(path: Path, out: Path, tasks: int | None) -> None:
    """Write a random part of the queries to a file.

    More tasks contain the ones of fewer tasks, as with the --shuffle of mini-swe-agent.

    Args:
        path: The file with all queries, one per line.
        out: The file to write.
        tasks: The number of queries, or None for all.
    """
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(42).shuffle(lines)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{line}\n" for line in lines[:tasks]), encoding="utf-8")


class BrowseComp(Benchmark):
    """Answer hard questions by searching a fixed corpus."""

    name = "browsecomp"
    requirements = ("java", "submodule:BrowseComp-Plus")
    answers = staticmethod(exact_answer)

    def prepare(self, job: Job) -> Path:
        """Download the queries and the index, from the sources that BrowseComp-Plus names.

        Args:
            job: The benchmark with one model.

        Returns:
            The file with the chosen queries.
        """
        if not QUERIES.exists():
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
        """Run the agent of BrowseComp-Plus that fits the model.

        Args:
            job: The benchmark with one model.
            tasks: The file from `prepare`.
        """
        name = f"record-{self.name}-{job.model.label}"
        if job.model.format == "harmony":
            # The agent for gpt-oss, which searches by itself and uses the Responses API.
            command = [*PYTHON, "search_agent/oss_client.py", "--model", job.model.name]
            command += ["--query", str(tasks), "--model-url", job.model_url]
            command += ["--output-dir", str(job.agent), "--num-threads", str(job.workers)]
            job.runner.run(name, [*command, *SEARCHER], cwd=SOURCE)
            return
        # The agent for all other models. BrowseComp-Plus has a separate one for Tongyi
        # DeepResearch, with other prompts. It is not used, so that the model differs from Qwen3
        # in its training and not in its agent. This agent runs one query at a time and names its
        # files by the second, so every worker gets a part of the queries and its own directory.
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
            job.runner.run_all(commands, SOURCE, name)

    def finished(self, job: Job) -> int:
        """Count the answers. Both agents write one file per query.

        Args:
            job: The benchmark with one model.

        Returns:
            The number of files.
        """
        return len(list(job.agent.glob("**/run_*.json")))
