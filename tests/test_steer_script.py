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
