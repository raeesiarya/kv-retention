import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kv_retention.cache.conditions import Condition, four_conditions  # noqa: E402
from kv_retention.cache.restricted import condition_states  # noqa: E402
from kv_retention.generation.coupled import (  # noqa: E402
    forced_log_probabilities,
    generate,
    token_agreement,
)
from kv_retention.generation.sampler import Sampler, Sampling, SharedNoise  # noqa: E402
from kv_retention.measure.replay import replay_step  # noqa: E402
from kv_retention.trajectories.store import ModelCall  # noqa: E402

from .conftest import SOURCE, VOCABULARY, N  # noqa: E402

SAMPLING = Sampling(temperature=0.7, top_p=0.9, top_k=20, repetition_penalty=1.1)


def probabilities(logits, prompt=(), output=(), **settings):
    logits = torch.tensor(logits)
    sampler = Sampler(Sampling(**settings), np.array(prompt, dtype=int), len(logits), "cpu")
    for token in output:
        sampler.accept(token)
    return sampler.log_probabilities(logits).exp().numpy()


def softmax(values):
    exp = np.exp(np.array(values, dtype=float))
    return exp / exp.sum()


def test_sampling_distribution():
    logits = [2.0, 1.0, -1.0, 0.0]
    close = lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5)  # noqa: E731
    close(probabilities(logits), softmax(logits))
    close(probabilities(logits, temperature=0.5), softmax([4, 2, -2, 0]))
    close(probabilities(logits, temperature=0.0), [1, 0, 0, 0])
    close(probabilities(logits, top_k=2), [*softmax([2, 1]), 0, 0])
    close(probabilities(logits, top_k=-1), softmax(logits))
    # The probabilities are 0.64, 0.24, 0.03 and 0.09. The nucleus reaches top_p.
    close(probabilities(logits, top_p=0.8), [*softmax([2, 1]), 0, 0])
    close(probabilities(logits, top_p=0.1), [1, 0, 0, 0])
    close(probabilities(logits, min_p=0.3), [*softmax([2, 1]), 0, 0])
    # Positive logits are divided by the penalty and negative ones multiplied, once.
    penalized = probabilities(logits, prompt=[0, 2, 2], output=[0], repetition_penalty=2.0)
    close(penalized, softmax([1, 1, -2, 0]))
    penalized = probabilities(
        logits, prompt=[1], output=[0, 0], frequency_penalty=0.5, presence_penalty=0.25
    )
    close(penalized, softmax([0.75, 1, -1, 0]))


def test_sampling_from_recorded_settings():
    recorded = {"temperature": 0.7, "top_k": 20, "max_tokens": 10, "seed": 3}
    assert Sampling.from_recorded(recorded) == Sampling(temperature=0.7, top_k=20)
    with pytest.raises(NotImplementedError):
        Sampling.from_recorded({"stop": ["x"]})


def test_coupling_keeps_the_marginal_distribution():
    noise = SharedNoise("step", 0, 4)
    log_p, log_q = (np.log(softmax(x)) for x in ([2, 1, -1, 0], [1.5, 1.4, -1, 0]))
    draws = 40_000
    gumbel = np.stack([noise(b, 0) for b in range(draws)])
    samples = {name: (gumbel + x).argmax(1) for name, x in (("p", log_p), ("q", log_q))}
    for name, x in (("p", log_p), ("q", log_q)):
        observed = np.bincount(samples[name], minlength=4) / draws
        # Five standard errors
        np.testing.assert_allclose(observed, np.exp(x), atol=5 * 0.5 / np.sqrt(draws))
    # The coupled samples agree more often than independent ones would.
    independent = (np.exp(log_p) * np.exp(log_q)).sum()
    assert (samples["p"] == samples["q"]).mean() > independent + 0.2


def test_noise_depends_on_step_seed_draw_and_position():
    base = SharedNoise("a", 0, 5)
    np.testing.assert_array_equal(base(1, 2), SharedNoise("a", 0, 5)(1, 2))
    others = [base(1, 3), base(2, 2), SharedNoise("b", 0, 5)(1, 2), SharedNoise("a", 1, 5)(1, 2)]
    assert all(not np.array_equal(base(1, 2), other) for other in others)
    # Fixed values, so that a change of the generator is noticed.
    np.testing.assert_allclose(base(0, 0)[:2], FIXED, rtol=1e-6)


FIXED = [2.0465167, 0.08531043]


def full_state(model, prompt_ids):
    states = condition_states(model, prompt_ids, SOURCE == N, four_conditions(SOURCE)[3:])
    return next(states)[1]


def test_generation_follows_equation_3(model, prompt_ids):
    noise = SharedNoise("s", 0, VOCABULARY)
    state = full_state(model, prompt_ids)
    n = len(prompt_ids)
    output = generate(state, prompt_ids, n, SAMPLING, noise, 1, (), 8)
    assert len(output) == 8 and len(state) == n
    # Without a cache, one full forward pass per token
    ids, sampler = prompt_ids.tolist(), Sampler(SAMPLING, prompt_ids, VOCABULARY, "cpu")
    log_q = []
    for m, token in enumerate(output):
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([ids])).logits[0, -1]
        row = sampler.log_probabilities(logits)
        assert token == int((row + torch.from_numpy(noise(1, m))).argmax())
        log_q.append(float(row[token]))
        ids.append(token)
        sampler.accept(token)
    forced = forced_log_probabilities(state, prompt_ids, n, SAMPLING, output)
    np.testing.assert_allclose(forced, log_q, rtol=1e-4)
    # The state is as before, and generation stops at a stop token.
    assert generate(state, prompt_ids, n, SAMPLING, noise, 1, (), 8) == output
    stopped = generate(state, prompt_ids, n, SAMPLING, noise, 1, (output[2],), 8)
    assert stopped == output[: output.index(output[2]) + 1]


def test_token_agreement():
    full = np.log([0.5, 0.4, 0.1])
    assert token_agreement(full, full) == 1.0
    assert token_agreement(np.log([0.25, 0.8, 0.05]), full) == pytest.approx(0.25)
    assert token_agreement(np.array([-np.inf, 0, 0]), full) == 0.0
    edge = np.array([-np.inf, 0.0])
    assert token_agreement(edge, edge) == 1.0


class Tokenizer:
    """Every output is an answer of its own."""

    def decode(self, ids):
        return " ".join(f"w{i}" for i in ids)


def make_call(prompt_ids, source=SOURCE):
    sampling = {"temperature": 0.7, "top_p": 0.9, "top_k": 20, "repetition_penalty": 1.1}
    return ModelCall(0, 0.0, 1.0, {}, {}, sampling, prompt_ids=prompt_ids, source=source)


def test_replay_of_a_step(model, prompt_ids):
    arguments = {"step": "s", "draws": 3, "stop_ids": (0,), "answers": True, "max_tokens": 12}
    # A second Full, and a condition that differs from Full in nothing but its name
    conditions = four_conditions(SOURCE)
    conditions.append(Condition("same", conditions[3].visible, conditions[3].computed_with))
    call = make_call(prompt_ids)
    result = replay_step(model, Tokenizer(), call, conditions=conditions, **arguments)
    assert result.outputs["same"] == result.outputs["full"]
    assert result.token_agreement["same"] == result.token_agreement["full"] == [1.0] * 3
    for name in ("new", "text", "kv"):
        assert len(result.actions[name]) == len(result.agreement[name]) == 3
        assert all(0 <= a < 1 for a in result.token_agreement[name])
    assert replay_step(model, Tokenizer(), call, **arguments).outputs["kv"] == result.outputs["kv"]


def test_replay_needs_a_partition(model, prompt_ids):
    with pytest.raises(ValueError, match="partition"):
        call = make_call(prompt_ids, source=np.empty(0))
        replay_step(model, Tokenizer(), call, "s", 1, (0,), True, 5)


def test_penalties_do_not_see_removed_tokens(model, prompt_ids):
    """Tokens that occur in O_t only must not change New, Text or Kv through the penalty."""
    seen = {}
    for condition in four_conditions(SOURCE):
        ids = prompt_ids[condition.visible]
        seen[condition.name] = Sampler(SAMPLING, ids, VOCABULARY, "cpu").in_prompt.numpy()
    removed = set(prompt_ids.tolist()) - set(prompt_ids[SOURCE != 2].tolist())
    assert removed
    for token in removed:
        assert seen["full"][token] and not (seen["text"][token] or seen["kv"][token])
