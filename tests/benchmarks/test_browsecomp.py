from types import SimpleNamespace

import pytest

from kv_retention.benchmarks.browsecomp import BrowseComp, choose_queries, exact_answer


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("**Exact Answer:** Ida Holm\n**Confidence:** 80%", "ida holm"),
        ("**Exact Answer**: Ida Holm", "ida holm"),
        ("Exact Answer: first\nExact Answer: second\nConfidence: 1%", "second"),
        ("Exact Answer:\nConfidence: 0%", "exact answer confidence 0"),
        ("Exact Answer: A", "a"),
        ("Exact Answer: ?", "?"),
        ("Exact Answer: Blåbær", "blåbær"),
        ("no field", "no field"),
    ],
)
def test_exact_answer(text, expected):
    """Find the field in the forms that models write it in.

    Args:
        text: The final answer of an agent.
        expected: The normalized answer.
    """
    assert exact_answer(text) == expected


def test_queries_of_fewer_tasks_are_part_of_more(tmp_path):
    """Choose random queries, where a larger choice begins with a smaller one.

    Args:
        tmp_path: A directory for this test.
    """
    source = tmp_path / "queries.tsv"
    source.write_text("".join(f"{i}\tquestion {i}\n" for i in range(100)))
    chosen = {}
    for tasks in (5, 50, None):
        choose_queries(source, tmp_path / "out", tasks)
        chosen[tasks] = (tmp_path / "out").read_text().splitlines()
    assert [len(x) for x in chosen.values()] == [5, 50, 100]
    assert chosen[5] == chosen[50][:5] == chosen[None][:5]
    assert chosen[5] != source.read_text().splitlines()[:5]


def test_finished(tmp_path):
    """Count the answers of one agent, and of several with a directory each.

    Args:
        tmp_path: A directory for this test.
    """
    job = SimpleNamespace(agent=tmp_path)
    assert BrowseComp().finished(job) == 0
    (tmp_path / "part-0").mkdir()
    for name in ("run_1.json", "part-0/run_2.json", "part-0/queries.tsv"):
        (tmp_path / name).touch()
    assert BrowseComp().finished(job) == 2
