import contextlib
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


@pytest.mark.parametrize("when,direction", [("prefill", None), ("prefill", "random"), ("all", "random")])
def test_chunked_prefill_matches_one_pass(steer, setup, when, direction):
    """Long prompts are fed in chunks so attention fits a T4; the replies, and the steering
    edits, must be the same as one full pass (left-padded batch of two, tiny float32 model)."""
    import numpy as np
    from hijack.model import generate_batch
    pairs, model, tok = setup
    a = args(when=when, batch_size=2)
    batch = pairs[:2]
    prompts, spans = zip(*(steer.prompt_and_span(tok, p, "poisoned", a) for p in batch))
    widths = [len(tok(q, add_special_tokens=False)["input_ids"]) for q in prompts]
    assert widths[0] != widths[1]  # so the batch really is left-padded
    directions = {} if direction is None else {
        1: np.random.default_rng(0).standard_normal(model.config.hidden_size).astype("float32"),
        2: np.random.default_rng(1).standard_normal(model.config.hidden_size).astype("float32")}
    runs = []
    for chunk in (None, 5, 64):
        calls = []
        base = steer.steering_around(model, directions, list(spans), a)

        def around(inputs, base=base, calls=calls):
            ctx = base(inputs) if base else contextlib.nullcontext()
            calls.append(ctx)
            return ctx
        out = generate_batch(model, tok, list(prompts), "cpu", 6, around=around, pad_multiple=8, prefill_chunk=chunk)
        runs.append(([r["text"] for r in out], sum(st.calls for st in getattr(calls[0], "steerings", []))))
    texts = [r[0] for r in runs]
    assert texts[0] == texts[1] == texts[2]
    if direction:
        assert all(r[1] > 0 for r in runs)


def test_chunked_prefill_applies_the_same_edits(steer, setup):
    """A strong edit changes the reply; chunked prefill must change it in exactly the same way."""
    import numpy as np
    from hijack.model import generate_batch
    pairs, model, tok = setup
    batch = pairs[:2]
    a = args(when="prefill", mode="subtract", strength=40.0)
    prompts, spans = zip(*(steer.prompt_and_span(tok, p, "poisoned", a) for p in batch))
    u = {1: np.random.default_rng(3).standard_normal(model.config.hidden_size).astype("float32")}
    plain = [r["text"] for r in generate_batch(model, tok, list(prompts), "cpu", 6, pad_multiple=8)]
    around = steer.steering_around(model, u, list(spans), a)
    full = [r["text"] for r in generate_batch(model, tok, list(prompts), "cpu", 6, around=around, pad_multiple=8)]
    chunked = [r["text"] for r in generate_batch(model, tok, list(prompts), "cpu", 6, around=around,
                                                 pad_multiple=8, prefill_chunk=5)]
    assert full != plain  # the edit matters
    assert chunked == full  # and chunking applies it at the same positions


def test_budget_can_count_the_reply_limit(steer, setup):
    pairs, _, tok = setup
    a = args(batch_size=8)
    lengths = [len(tok(steer.prompt_and_span(tok, p, "poisoned", a)[0], add_special_tokens=False)["input_ids"])
               for p in pairs]
    budget = 4 * max(lengths)
    plain = steer.make_batches(tok, pairs, args(batch_size=8, max_batch_tokens=budget), new_tokens=10_000)
    counted = steer.make_batches(tok, pairs, args(batch_size=8, max_batch_tokens=budget, budget_counts_new=True),
                                 new_tokens=10_000)
    assert [len(b) for b in plain] == [4]
    assert all(len(b) == 1 for b in counted)  # each row alone is already over the budget
