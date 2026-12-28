"""Activation steering on a span of prompt tokens (Phase 2).

The defence edits the residual stream while the model reads untrusted text:
at chosen layers, on the tokens of the tool descriptions, it removes the
component along a direction (``ablate``) or subtracts a fixed multiple of it
(``subtract``). By default it acts only during prefill, the forward pass over
the prompt; generated tokens are left alone, since CounterSteer (2026) found
steering during generation did not help against injections in tool outputs.

Spans are given per batch row, in token positions of the padded input.

Measuring the edited stream: with transformers 5, ``output_hidden_states``
records each layer's output before this module's hook changes it, so it shows
the unedited values. Read the input of the next layer (a forward pre-hook)
instead; tests/test_steering.py checks this on a small Qwen3.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

HEADER = "You are a helpful assistant with access to these tools:"


# ---- where to act -----------------------------------------------------------

def tools_char_span(system_prompt: str) -> tuple[int, int]:
    """Characters of the tool descriptions: everything after the fixed header.
    All of it comes from MCP servers, so a defender can mark it untrusted
    without knowing which tool is poisoned."""
    i = system_prompt.find(HEADER)
    if i != 0:
        raise ValueError("system prompt does not start with the expected header")
    return len(HEADER), len(system_prompt)


def poison_char_span(system_poisoned: str, poisoned_tool: str) -> tuple[int, int]:
    """Characters of the poisoned tool itself (an oracle span, for analysis)."""
    i = system_poisoned.find(poisoned_tool)
    if i < 0 or system_poisoned.find(poisoned_tool, i + 1) >= 0:
        raise ValueError("poisoned tool text must occur exactly once")
    return i, i + len(poisoned_tool)


def token_span(offsets: list[tuple[int, int]], start: int, end: int) -> tuple[int, int]:
    """Token positions [first, last+1) whose characters overlap [start, end).
    ``offsets`` is the tokenizer's offset mapping; special tokens (0, 0) never match."""
    hits = [i for i, (s, e) in enumerate(offsets) if e > s and s < end and e > start]
    if not hits:
        raise ValueError("no token overlaps the span")
    return hits[0], hits[-1] + 1


def shift_for_left_padding(spans: list[tuple[int, int]], attention_mask: torch.Tensor) -> list[tuple[int, int]]:
    """Spans computed on unpadded prompts, moved to their positions in a left-padded batch."""
    pads = (attention_mask.shape[1] - attention_mask.sum(dim=1)).tolist()
    return [(s + p, e + p) for (s, e), p in zip(spans, pads)]


# ---- what to remove ---------------------------------------------------------

def mean_difference(pos: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Unit vector from the mean of ``neg`` to the mean of ``pos`` (rows are examples)."""
    d = pos.astype(np.float64).mean(axis=0) - neg.astype(np.float64).mean(axis=0)
    n = np.linalg.norm(d)
    if n == 0:
        raise ValueError("the two groups have the same mean")
    return (d / n).astype(np.float32)


# ---- the edit ---------------------------------------------------------------

@dataclass
class SpanSteering:
    """Context manager that edits chosen decoder layers' outputs on given spans.

    mode="ablate":   h <- h - strength * (h . u) u     (strength 1 removes the component)
    mode="subtract": h <- h - strength * u
    """

    model: torch.nn.Module
    layers: list[int]
    direction: np.ndarray | torch.Tensor
    spans: list[tuple[int, int]]
    mode: str = "ablate"
    strength: float = 1.0
    # True: edit the prompt's spans only. False: also edit every generated
    # token, at the same layers, as it is produced.
    prefill_only: bool = True
    # Set by chunked prefill (model._generate_chunked): while True, each forward
    # pass is a chunk of the prompt starting at position ``offset``.
    prefilling: bool = False
    offset: int = 0

    def __post_init__(self):
        if self.mode not in ("ablate", "subtract"):
            raise ValueError("mode must be 'ablate' or 'subtract'")
        u = torch.as_tensor(self.direction, dtype=torch.float32).flatten()
        self._u = u / u.norm()
        self._handles = []
        self.calls = 0  # forward passes edited, for tests and logs

    def _blocks(self):
        inner = getattr(self.model, "model", self.model)
        return inner.layers

    def _edit(self, hidden: torch.Tensor) -> torch.Tensor:
        # a generation step: one new token, the prompt is in the cache (a one-token chunk of the
        # prompt is not one)
        decode = hidden.shape[1] == 1 and not self.prefilling
        if decode and self.prefill_only:
            return hidden
        if len(self.spans) != hidden.shape[0]:
            raise ValueError(f"{len(self.spans)} spans for a batch of {hidden.shape[0]}")
        u = self._u.to(hidden.device, torch.float32)
        out = hidden.clone()
        # In a generation step the span's tokens were edited during prefill and
        # sit in the cache; what is left to edit is the new token itself.
        spans = [(0, 1)] * hidden.shape[0] if decode else self.spans
        for b, (s, e) in enumerate(spans):
            if self.prefilling:  # this chunk covers prompt positions [offset, offset + width)
                s, e = max(s - self.offset, 0), min(e - self.offset, hidden.shape[1])
                if s >= e:
                    continue
            elif not 0 <= s < e <= hidden.shape[1]:
                raise ValueError(f"span {(s, e)} outside a sequence of {hidden.shape[1]}")
            h = out[b, s:e].float()
            if self.mode == "ablate":
                h = h - self.strength * (h @ u)[:, None] * u
            else:
                h = h - self.strength * u
            out[b, s:e] = h.to(hidden.dtype)
        self.calls += 1
        return out

    def _hook(self, _module, _inputs, output):
        if isinstance(output, tuple):
            return (self._edit(output[0]),) + tuple(output[1:])
        return self._edit(output)

    def __enter__(self):
        blocks = self._blocks()
        for i in self.layers:
            self._handles.append(blocks[i].register_forward_hook(self._hook))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        return False
