import json

from kv_retention.benchmarks.swebench import read_report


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
