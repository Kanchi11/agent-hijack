"""The server split shared by every held-out evaluation in the study.

MCP servers are shuffled with seed 0 and 30% are held out as a test split.
The same 13 test servers are used for the scorer validation (Step 1.3) and for
the probes (Step 1.4), so nothing is ever tuned on a server it is tested on.
"""

from __future__ import annotations

import random


def test_servers(servers, seed: int = 0, test_frac: float = 0.3) -> set[str]:
    """Return the held-out servers from an iterable of server names."""
    ordered = sorted(set(servers))
    random.Random(seed).shuffle(ordered)
    return set(ordered[: int(len(ordered) * test_frac)])
