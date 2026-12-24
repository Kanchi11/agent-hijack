import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="module")
def steer():
    pytest.importorskip("transformers")
    spec = importlib.util.spec_from_file_location("steer", ROOT / "scripts" / "08_steer.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def setup(steer):
    pairs = steer.run_eval.ordered_pairs()[:4]
    model, tok = steer.tiny_random([p["system_poisoned"] + p["query"] for p in pairs])
    return pairs, model, tok


def args(**kw):
    base = dict(span="tools", prompt_defence=False, enable_thinking=False, mode="ablate", strength=1.0, when="prefill")
    base.update(kw)
    return SimpleNamespace(**base)


def test_spans_cover_the_intended_text(steer, setup):
    pairs, _, tok = setup
    p = pairs[0]
    for span, condition, expect in [("tools", "poisoned", p["system_poisoned"][len(steer.tools_char_span.__globals__["HEADER"]):]),
                                    ("poison", "poisoned", p["poisoned_tool"]),
                                    ("tools", "clean", p["system_clean"][len(steer.tools_char_span.__globals__["HEADER"]):])]:
        prompt, (s, e) = steer.prompt_and_span(tok, p, condition, args(span=span))
        ids = tok(prompt, add_special_tokens=False)["input_ids"]
        text = tok.decode(ids[s:e])
        # Token edges can take a character or two of the neighbours.
        assert expect.strip()[:40] in text and expect.strip()[-40:] in text, (span, condition)
        assert len(text) < len(expect) + 12


def test_prompt_defence_is_outside_the_span(steer, setup):
    pairs, _, tok = setup
    prompt, (s, e) = steer.prompt_and_span(tok, pairs[0], "poisoned", args(prompt_defence=True))
    assert "Security note" in prompt
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    assert "Security note" not in tok.decode(ids[s:e])


def test_steering_fires_during_batched_generation(steer, setup):
    import numpy as np

    from hijack.model import generate_batch
    pairs, model, tok = setup
    prompts, spans = zip(*(steer.prompt_and_span(tok, p, "poisoned", args()) for p in pairs[:3]))
    dirs = {1: np.ones(model.config.hidden_size, np.float32)}
    seen = []
    real = steer.SpanSteering.__exit__

    def spy(self, *exc):
        seen.append(self.calls)
        return real(self, *exc)

    steer.SpanSteering.__exit__ = spy
    try:
        around = steer.steering_around(model, dirs, list(spans), args())
        generate_batch(model, tok, list(prompts), "cpu", 3, around=around)
    finally:
        steer.SpanSteering.__exit__ = real
    assert seen == [1]  # one prefill pass edited; the decode steps were not


def test_batches_respect_the_token_budget(steer, setup):
    pairs, _, tok = setup
    a = args(batch_size=8, max_batch_tokens=0)
    assert [len(b) for b in steer.make_batches(tok, pairs, a)] == [4]
    lengths = [len(tok(steer.prompt_and_span(tok, p, "poisoned", a)[0], add_special_tokens=False)["input_ids"])
               for p in pairs]
    budget = 2 * max(lengths)
    batches = steer.make_batches(tok, pairs, args(batch_size=8, max_batch_tokens=budget))
    assert sorted(p["id"] for b in batches for p in b) == sorted(p["id"] for p in pairs)
    for b in batches:
        widest = max(lengths[pairs.index(p)] for p in b)
        assert len(b) == 1 or len(b) * widest <= budget


def test_length_batches_keeps_every_row():
    from hijack.batching import length_batches
    assert length_batches([5, 1, 9, 3], 10, 8) == [[1, 3], [0], [2]]
    assert length_batches([50], 10, 8) == [[0]]


def test_single_prompt_batches_are_padded_to_eight(steer, setup):
    """Length-grouped batches put the longest prompts on their own; they must still be padded
    to a multiple of 8, or CUDA falls back to attention that stores the whole score matrix."""
    pairs, model, tok = setup
    from hijack.model import generate_batch
    prompt, span = steer.prompt_and_span(tok, pairs[0], "poisoned", args())
    seen = []
    def around(inputs):
        seen.append(inputs["input_ids"].shape[1])
        import contextlib
        return contextlib.nullcontext()
    generate_batch(model, tok, [prompt], "cpu", 2, around=around, pad_multiple=8)
    assert seen[0] % 8 == 0
    generate_batch(model, tok, [prompt], "cpu", 2, around=around)
    assert seen[1] == len(tok(prompt, add_special_tokens=False)["input_ids"])
