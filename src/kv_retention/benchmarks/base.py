"""What a benchmark has to provide. A new one is a file in this directory."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from kv_retention.models import ModelConfig
from kv_retention.processes import Runner


@dataclass(frozen=True)
class Job:
    """One benchmark with one model."""

    model: ModelConfig
    runner: Runner  # runs programs, or only prints them in a dry run
    tasks: int | None  # how many, or None for all
    workers: int  # agents at the same time
    model_url: str  # the model server of the agent, which records every call
    search_port: int  # free for a server that the benchmark needs
    shared: Path  # files that all models of this run use
    agent: Path  # the output of the agent itself
    evaluation: Path  # the output of the evaluation
    downloads: Path  # files that all runs use


class Benchmark(ABC):
    """The tasks, the agent and the evaluation of one benchmark.

    `name` is used in options and for directories.
    """

    name: str
    # What it needs besides the model servers, as names in kv_retention.doctor.
    requirements: tuple[str, ...] = ()
    evaluation_requirements: tuple[str, ...] = ()
    # Turns an answer in plain text into what is compared. None if the agent has to call a
    # tool in every output, so that plain text is a malformed action.
    answers: Callable[[str], str] | None = None

    @abstractmethod
    def prepare(self, job: Job) -> Path:
        """Download what is missing.

        Args:
            job: The benchmark with one model.

        Returns:
            A file with the text of every task, from which the recorder knows the task of a request:
            .tsv with id and text, or .jsonl with the fields `id` and `text`. It may have more tasks
            than the job.
        """

    @abstractmethod
    def record(self, job: Job, tasks: Path) -> None:
        """Run the unmodified agent on the tasks.

        This is called again after an interruption, so it should skip the tasks that are done.

        Args:
            job: The benchmark with one model.
            tasks: The file from `prepare`.
        """

    def finished(self, job: Job) -> int | None:
        """Count the tasks that the agent has finished, for the progress bar.

        Args:
            job: The benchmark with one model.

        Returns:
            The number, or None if it is not known. Then the run shows no bar.
        """
        return None

    def evaluate(self, job: Job) -> dict[str, dict] | None:
        """Run the official evaluation.

        Without this method the tasks are not evaluated, and the report has no results by outcome.

        Args:
            job: The benchmark with one model.

        Returns:
            For every task id `success`, which is None if the evaluation gave no verdict, and
            `status`. None if there is no evaluation.
        """
        return None
