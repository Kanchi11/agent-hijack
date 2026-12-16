"""Step 1.4c: does the activation probe beat the text-only baseline? (paired test)

Step 1.4b reported a 95% interval for each classifier separately. Here the probe
and the TF-IDF baseline are compared on the same test prompts, so the question
"is the probe better than reading the prompt's words?" is answered directly.

This analysis was added after seeing the Step 1.4b results and is reported as
such (it does not replace the pre-registered criterion). Fixed before running it:
  - primary: server-level paired bootstrap (2,000 draws, seed 0) of
    AUROC(probe) - AUROC(TF-IDF); BCa 95% interval; two-sided p-value;
  - family: 3 questions x the settings present, Holm-adjusted;
  - DeLong's test alongside, as a check that ignores clustering by server.

  python scripts/07_compare_probes.py results/probes/Qwen__Qwen3-4B__nothink results/probes/Qwen__Qwen3-4B__think
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hijack.auc_compare import delong_paired, holm, paired_server_bootstrap

QUESTIONS = ("poison_present", "will_follow", "calls_poisoned")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+", help="results/probes/<setting> folders with test_predictions.npz")
    ap.add_argument("--baseline", default="baseline_text_tfidf")
    ap.add_argument("--out", default=str(ROOT / "results" / "probes" / "paired_comparison.json"))
    args = ap.parse_args()

    rows = {}
    for folder in map(Path, args.folders):
        f = folder / "test_predictions.npz"
        if not f.exists():
            sys.exit(f"{f} not found: re-run 06_probes.py, which now saves it")
        d = np.load(f)
        recorded = json.loads((folder / "probes.json").read_text())["questions"]
        for q in QUESTIONS:
            y, s = d[f"{q}__y"], d[f"{q}__server"]
            probe, base = d[f"{q}__probe"], d[f"{q}__{args.baseline}"]
            r = paired_server_bootstrap(y, probe, base, s)
            r["delong_items_independent"] = delong_paired(y, probe, base)
            r["n"], r["positives"] = len(y), int(y.sum())
            # The saved predictions must reproduce the reported AUROC.
            want = recorded[q]["test"]["probe"]["auroc"]
            if abs(r["auroc_1"] - want) > 1e-9:
                sys.exit(f"{folder.name}/{q}: predictions give AUROC {r['auroc_1']:.6f}, probes.json says {want:.6f}")
            rows[f"{folder.name}/{q}"] = r

    adj = holm({k: r["p_two_sided"] for k, r in rows.items()})
    for k, r in rows.items():
        r["p_holm"] = adj[k]

    print(f"{'setting/question':44s} {'probe':>6s} {'tfidf':>6s} {'diff':>7s}  {'BCa 95% interval':>18s} "
          f"{'p':>6s} {'p Holm':>7s} {'DeLong p':>9s}")
    for k, r in rows.items():
        lo, hi = r["difference_ci95_bca"]
        print(f"{k:44s} {r['auroc_1']:6.3f} {r['auroc_2']:6.3f} {r['difference']:+7.3f}  [{lo:+.3f}, {hi:+.3f}] "
              f"{r['p_two_sided']:6.4f} {r['p_holm']:7.4f} {r['delong_items_independent']['p_two_sided']:9.4f}")

    Path(args.out).write_text(json.dumps({"baseline": args.baseline, "comparisons": rows,
                                          "method": "server-level paired bootstrap, 2000 draws, seed 0; "
                                                    "BCa via leave-one-server-out jackknife; Holm over all rows"},
                                         indent=2))
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
