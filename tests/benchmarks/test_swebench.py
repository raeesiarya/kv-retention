import json
from types import SimpleNamespace

from kv_retention.benchmarks.swebench import SweBench, read_report


def test_read_report(tmp_path):
    """Read solved tasks and those that could not be evaluated.

    Args:
        tmp_path: A directory for this test.
    """
    report = tmp_path / "report.json"
    report.write_text(json.dumps({"resolved_ids": ["a"], "error_ids": ["b"], "submitted_ids": []}))
    assert read_report(report) == {
        "a": {"success": True, "status": "resolved"},
        "b": {"success": None, "status": "error"},
    }


def test_finished(tmp_path):
    """Count the patches, also while the file is missing or half written.

    Args:
        tmp_path: A directory for this test.
    """
    job = SimpleNamespace(agent=tmp_path)
    assert SweBench().finished(job) == 0
    (tmp_path / "preds.json").write_text('{"a": {}, "b": {}}')
    assert SweBench().finished(job) == 2
    (tmp_path / "preds.json").write_text('{"a": {')
    assert SweBench().finished(job) is None
