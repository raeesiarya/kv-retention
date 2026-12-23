import json

from kv_retention.cli import main
from kv_retention.trajectories.recording import Recording, write_recording
from tests.fake_akv import finished, record
from tests.formats import QWEN3, settings_of


def test_from_a_recording_to_the_summary(fake, tokenizers, tmp_path, capsys):
    """The commands, one after the other, with everything read from the recording.

    Args:
        fake: Creates a stand-in for AKV.
        tokenizers: The tokenizers by the name of the model.
        tmp_path: A directory for this test.
        capsys: Captures what is printed.
    """
    run = record(tmp_path / "trajectories" / "any-name")
    write_recording(run, Recording("browsecomp", "Qwen3-x", QWEN3, "hermes-thinking"))
    stop = settings_of(QWEN3).stop_ids[0]
    text = "Hm.\n</think>\n\nExact Answer: {}"

    def answer(ids, i):
        """Answer with the number of visible tokens.

        Args:
            ids: The visible tokens.
            i: The number of the draw.

        Returns:
            The answer of the server.
        """
        output = tokenizers[QWEN3].encode(text.format(len(ids)), add_special_tokens=False)
        return finished([*output, stop], stop)

    server, out = fake(QWEN3, answer), tmp_path / "results" / "any-name"
    main(["measure", str(run), str(out), "--server", server.client.url, "--draws", "4"])
    config = json.loads((out / "config.json").read_text())
    assert config["answers"] is True and config["analyses"] == ["depth", "rolling"]
    step = json.loads((out / "a" / "0001.json").read_text())
    assert step["conditions"]["full"]["actions"][0][0] == "answer"
    # The analysis is usually done on another machine than the measurement.
    moved = (tmp_path / "moved").resolve()
    moved.mkdir()
    for part in ("trajectories", "results"):
        (tmp_path / part).rename(moved / part)
    main(["report", str(moved / "results" / "any-name")])
    main(["summary", str(moved)])
    assert "| browsecomp | Qwen3-x | 2 |" in capsys.readouterr().out
