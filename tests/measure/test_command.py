import json

from kv_retention.cli import main
from kv_retention.measure import latency
from kv_retention.trajectories.recording import Recording, write_recording
from tests.fake_akv import finished, record
from tests.formats import QWEN3, settings_of


def test_from_a_recording_to_the_summary(fake, tokenizers, tmp_path, capsys, monkeypatch):
    """The commands, one after the other, with everything read from the recording.

    Args:
        fake: Creates a stand-in for AKV.
        tokenizers: The tokenizers by the name of the model.
        tmp_path: A directory for this test.
        capsys: Captures what is printed.
        monkeypatch: Replaces attributes for this test.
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
    # The size of the cache comes from the files of the model, here 2 * 4 * 64 * 2 bytes.
    files = {"num_hidden_layers": 1, "hidden_size": 128, "num_attention_heads": 2}
    files |= {"num_key_value_heads": 4}
    monkeypatch.setattr(latency, "read_model_file", lambda name, file: files)
    timed = tmp_path / "latency" / "any-name"
    options = ["--server", server.client.url, "--steps", "1", "--repeats", "2"]
    main(["latency", str(run), str(timed), *options])
    stored = json.loads((timed / "config.json").read_text())
    assert stored["cache_bytes"] == {"full": 1024, "sliding": 0, "window": 0}
    assert len(list(timed.glob("*/*.json"))) == 1
    # The analysis is usually done on another machine than the measurement.
    moved = (tmp_path / "moved").resolve()
    moved.mkdir()
    for part in ("trajectories", "results", "latency"):
        (tmp_path / part).rename(moved / part)
    main(["report", str(moved / "results" / "any-name")])
    main(["summary", str(moved)])
    printed = capsys.readouterr().out
    assert "| browsecomp | Qwen3-x | 2 |" in printed
    # One timed step: 21 tokens are read for the exact restore and 15 for the prefill.
    assert "| browsecomp | Qwen3-x | 1 | 21 | 15 |" in printed
    assert (moved / "summary" / "latency.png").exists()
