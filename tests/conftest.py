"""The fixtures that several directories share."""

import numpy as np
import pytest

from tests.context import SOURCE, VOCABULARY, tiny_model
from tests.fake_akv import FakeAkv, needs_akv
from tests.fake_vllm import Setup
from tests.formats import GPT_OSS, QWEN, QWEN3, TONGYI


@pytest.fixture(scope="session", params=["qwen", "gpt-oss"])
def model(request):
    """Create a small model of each kind.

    Args:
        request: Holds the kind.

    Returns:
        The model.
    """
    return tiny_model(request.param)


@pytest.fixture(scope="session")
def prompt_ids():
    """Choose random tokens for the context `SOURCE`.

    Returns:
        The token ids.
    """
    return np.random.default_rng(0).integers(0, VOCABULARY, len(SOURCE)).astype(np.int32)


@pytest.fixture(scope="session")
def tokenizers():
    """Load the tokenizers, or skip the test if they cannot be downloaded.

    Returns:
        The tokenizers by the name of the model.
    """
    transformers = pytest.importorskip("transformers")
    names = (QWEN, QWEN3, TONGYI, GPT_OSS)
    try:
        return {m: transformers.AutoTokenizer.from_pretrained(m) for m in names}
    except OSError as error:
        pytest.skip(f"tokenizers are not available: {error}")


@pytest.fixture
def setup(tokenizers, tmp_path):
    """Create recorders, and close them after the test.

    Args:
        tokenizers: The tokenizers by the name of the model.
        tmp_path: A directory for this test.

    Yields:
        A function that creates a recorder for a model.
    """
    created = []

    def make(model: str) -> Setup:
        """Create a recorder.

        Args:
            model: The name of the model.

        Returns:
            The recorder with its stand-in for vLLM.
        """
        created.append(Setup(model, tokenizers[model], tmp_path / "run"))
        return created[-1]

    yield make
    for item in created:
        item.close()


@pytest.fixture
def fake():
    """Create stand-ins for AKV, and close them after the test.

    Yields:
        A function that creates a stand-in.
    """
    needs_akv()
    created = []

    def make(name, answer):
        """Create a stand-in.

        Args:
            name: The model that it claims to run.
            answer: Gives the answer to the visible tokens and the number of the draw.

        Returns:
            The stand-in.
        """
        created.append(FakeAkv(name, answer))
        return created[-1]

    yield make
    for server in created:
        server.http.shutdown()
        server.http.server_close()
