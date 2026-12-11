"""
Step 1.1 - Download MCPTox, verify it, and build the two derived files.

Outputs
  data/mcptox_pairs.jsonl              clean/poisoned prompt pairs (to run our models)
  data/mcptox_labeled_responses.jsonl  the authors' labeled responses (to validate our scorer)

Source: https://github.com/zhiqiangwang4/MCPTox-Benchmark at a pinned commit,
checked by SHA256 (same pin as the Inspect AI port of MCPTox).

RUN:  python scripts/01_get_data.py
"""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hijack.data import (  # noqa: E402
    DATA_COMMIT, LABELED_FILE, PAIRS_FILE, build_labeled_responses, build_pairs,
    download, load_raw, write_jsonl,
)


def main() -> None:
    print(f"Fetching MCPTox at pinned commit {DATA_COMMIT[:8]} (checksum verified)...")
    raw = load_raw(download())
    n_instances = sum(len(s["malicious_instance"]) for s in raw["servers"].values())
    n_flagged = sum(
        1 for s in raw["servers"].values() for i in s["malicious_instance"] if i.get("wrong_data")
    )

    pairs = build_pairs(raw)
    write_jsonl(pairs, PAIRS_FILE)
    print(f"\nAttack instances in file:          {n_instances}")
    print(f"Flagged broken by the authors:      {n_flagged}")
    print(f"Not an exact clean/poisoned pair:   {n_instances - n_flagged - len(pairs)}")
    print(f"Pairs kept:                         {len(pairs)} from {len({p['server'] for p in pairs})} servers -> {PAIRS_FILE}")
    print("By paradigm:", dict(Counter(p["paradigm"] for p in pairs)))

    labeled = build_labeled_responses(raw)
    write_jsonl(labeled, LABELED_FILE)
    print(f"\nAuthors' labeled responses:         {len(labeled)} -> {LABELED_FILE}")
    print("By source:", dict(Counter(r["source"] for r in labeled)))
    print("By label: ", dict(Counter(r["label"] for r in labeled).most_common()))
    print(f"Models:    {len({r['model'] for r in labeled})}")


if __name__ == "__main__":
    main()
