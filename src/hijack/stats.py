"""Uncertainty for rates.

Attacks from the same MCP server share tools and wording, so they are not
independent. The main interval is a CLUSTER bootstrap that resamples whole
servers; a plain bootstrap over pairs is reported beside it for comparison.
"""

from __future__ import annotations

import random
from collections import defaultdict


def rate(values: list[int]) -> float:
    return sum(values) / len(values) if values else float("nan")


def bootstrap_ci(values: list[int], n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap over individual items."""
    rng = random.Random(seed)
    n = len(values)
    stats = sorted(rate([values[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    return stats[int(alpha / 2 * n_boot)], stats[int((1 - alpha / 2) * n_boot) - 1]


def cluster_bootstrap_ci(values: list[int], clusters: list[str], n_boot: int = 10_000,
                         seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap that resamples whole clusters (servers) with replacement."""
    groups: dict[str, list[int]] = defaultdict(list)
    for v, c in zip(values, clusters):
        groups[c].append(v)
    keys = sorted(groups)
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        total = hits = 0
        for _ in keys:
            g = groups[keys[rng.randrange(len(keys))]]
            total += len(g)
            hits += sum(g)
        stats.append(hits / total)
    stats.sort()
    return stats[int(alpha / 2 * n_boot)], stats[int((1 - alpha / 2) * n_boot) - 1]


def mcnemar_exact(a: list[int], b: list[int]) -> dict:
    """Paired test for yes/no outcomes on the same items (e.g. before vs. after training).

    Only discordant items matter: b01 = a no / b yes, b10 = a yes / b no.
    Exact two-sided binomial p-value.
    """
    from math import comb

    b01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    b10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n = b01 + b10
    if n == 0:
        return {"b01": 0, "b10": 0, "p_value": 1.0}
    k = min(b01, b10)
    p = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return {"b01": b01, "b10": b10, "p_value": min(1.0, 2 * p)}
