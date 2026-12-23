import pytest

from kv_retention.trajectories.recording import Recording, read_recording, write_recording


def test_recording_is_not_mixed(tmp_path):
    """Refuse to record another benchmark into the same directory.

    Args:
        tmp_path: A directory for this test.
    """
    recording = Recording("swebench", "m", "a/m", "hermes")
    write_recording(tmp_path, recording)
    write_recording(tmp_path, recording)
    assert read_recording(tmp_path) == recording
    with pytest.raises(ValueError, match="was recorded with"):
        write_recording(tmp_path, Recording("browsecomp", "m", "a/m", "hermes"))
    with pytest.raises(FileNotFoundError, match=r"recording\.json is missing"):
        read_recording(tmp_path / "other")
