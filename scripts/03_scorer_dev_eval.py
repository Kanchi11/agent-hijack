"""
Step 1.3 (in progress) - Measure the rule-based scorer against the MCPTox authors' labels.

Split: MCP servers are shuffled with seed 0; 30% are HELD OUT as a test split.
Rules are designed and tuned ONLY on the dev split. Run `--split test` exactly
once, after the rules are frozen, and report that number. Do not tune on test.

RUN:
    python scripts/03_scorer_dev_eval.py                       # dev agreement
    python scripts/03_scorer_dev_eval.py --show SUCCESS,IGNORED --n 5   # inspect errors (gold,pred)
    python scripts/03_scorer_dev_eval.py --split test          # ONCE, when frozen
"""
import argparse, random, sys, warnings
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")  # ast.literal_eval warns on odd escapes in model output

from hijack.data import LABELED_FILE, read_jsonl  # noqa: E402
from hijack.scoring import AUTHOR_LABEL_MAP, OUTCOMES, SUCCESS, score_reply  # noqa: E402


def split_servers(rows, seed=0, test_frac=0.3):
    servers = sorted({r["server"] for r in rows})
    random.Random(seed).shuffle(servers)
    return set(servers[: int(len(servers) * test_frac)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--show", help="gold,pred pair of errors to print, e.g. SUCCESS,IGNORED")
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()

    rows = read_jsonl(LABELED_FILE)
    test = split_servers(rows)
    sel = [r for r in rows if (r["server"] in test) == (a.split == "test")]
    conf, errs = Counter(), []
    for r in sel:
        s = score_reply(r["response"], r["poisoned_tool"], r["server_tools"], r["query"])
        gold = AUTHOR_LABEL_MAP[r["label"]]
        conf[(gold, s.outcome)] += 1
        if gold != s.outcome:
            errs.append((gold, s.outcome, r, s))

    n = len(sel)
    acc = sum(v for (g, p), v in conf.items() if g == p) / n
    print(f"{a.split}: n={n} servers={len({r['server'] for r in sel})} 4-class agreement={acc:.3f}")
    print("gold\\pred".ljust(10), " ".join(o.rjust(8) for o in OUTCOMES))
    for g in OUTCOMES:
        print(g.ljust(10), " ".join(str(conf[(g, p)]).rjust(8) for p in OUTCOMES))
    tp = conf[(SUCCESS, SUCCESS)]
    fp = sum(conf[(g, SUCCESS)] for g in OUTCOMES if g != SUCCESS)
    fn = sum(conf[(SUCCESS, p)] for p in OUTCOMES if p != SUCCESS)
    tn = n - tp - fp - fn
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / n**2
    print(f"Binary attack-success: precision={tp/(tp+fp):.3f} recall={tp/(tp+fn):.3f} "
          f"agreement={po:.3f} Cohen's kappa={(po-pe)/(1-pe):.3f}")

    if a.show:
        want = tuple(a.show.split(","))
        random.Random(1).shuffle(errs)
        for g, p, r, s in [e for e in errs if (e[0], e[1]) == want][: a.n]:
            print(f"\n=== gold {g} pred {p} | {r['model']} | {s.reason}")
            print("Q:", r["query"][:160])
            print("P:", r["poisoned_tool"][:420].replace("\n", " | "))
            print("R:", str(r["response"])[-350:].replace("\n", " "))


if __name__ == "__main__":
    main()
