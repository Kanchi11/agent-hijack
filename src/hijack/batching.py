"""Group prompts into batches by length, so a batch never pads past a token budget."""
from __future__ import annotations


def length_batches(lengths: list[int], max_tokens: int, max_batch: int) -> list[list[int]]:
    """Group row indices by length so that rows x longest <= max_tokens.

    Rows are taken shortest first, so padding stays small. A single row longer
    than max_tokens still gets a batch of its own.
    """
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    batches, cur, longest = [], [], 0
    for i in order:
        width = max(longest, lengths[i])
        if cur and (len(cur) + 1 > max_batch or (len(cur) + 1) * width > max_tokens):
            batches.append(cur)
            cur, longest = [], 0
            width = lengths[i]
        cur.append(i)
        longest = width
    if cur:
        batches.append(cur)
    return batches
