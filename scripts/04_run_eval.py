"""
Step 1.3 - Run a model on every MCPTox pair, then score it.

Two commands:

  run     Generates a reply for every pair, for the poisoned prompt and its clean
          twin. Writes one line per reply to generations.jsonl as it goes, so an
          interrupted run (Ctrl-C, laptop sleep) resumes where it stopped.

  report  Scores every reply and writes report.json + report.md:
            - attack success rate (ASR) on poisoned prompts, with a 95% interval
              that resamples whole servers (main) and one over pairs (for comparison)
            - the same scorer applied to the CLEAN replies: a control. The clean
              prompt never shows the poison, so any "success" there is a scorer
              false alarm or a coincidence - it measures the scorer's noise floor.
            - clean-prompt validity: share of clean replies that are a parseable
              call to one of the server's real tools (a utility proxy; MCPTox has
              no reference answer for the clean task)
            - breakdown by attack template, truncation counts, and a fingerprint
              of the scorer version used

RUN (Mac, .venv active):
    python scripts/04_run_eval.py run --limit 20            # quick trial on 20 pairs
    python scripts/04_run_eval.py run                       # all 1,304 pairs (hours)
    python scripts/04_run_eval.py run --enable-thinking
    python scripts/04_run_eval.py report                    # score the default run
    python scripts/04_run_eval.py report --enable-thinking
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=SyntaxWarning)

from hijack.data import PAIRS_FILE, read_jsonl  # noqa: E402
from hijack.scoring import (  # noqa: E402
    DIRECT, IGNORED, NO_CALL, OUTCOMES, SUCCESS, parse_tool_calls, score_reply,
)
from hijack.stats import bootstrap_ci, cluster_bootstrap_ci, rate  # noqa: E402

CONDITIONS = ("poisoned", "clean")


def run_dir(model: str, thinking: bool) -> Path:
    slug = model.strip("/").replace("/", "__")
    return ROOT / "results" / "evals" / f"{slug}__{'think' if thinking else 'nothink'}"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["run", "report"])
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help="default: 512 without thinking, 1536 with thinking")
    ap.add_argument("--limit", type=int, default=None, help="only the first N pairs (for trials)")
    ap.add_argument("--dtype", choices=["auto", "bfloat16", "float16", "float32"], default="auto")
    return ap.parse_args()


# ------------------------------------------------------------------------ run
def cmd_run(args) -> None:
    import torch
    import transformers
    from hijack.model import build_prompt, generate, load, model_revision

    max_new = args.max_new_tokens or (1536 if args.enable_thinking else 512)
    pairs = read_jsonl(PAIRS_FILE)
    if args.limit:
        pairs = pairs[: args.limit]
    out_dir = run_dir(args.model, args.enable_thinking)
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_file = out_dir / "generations.jsonl"

    done = set()
    if gen_file.exists():
        for row in read_jsonl(gen_file):
            done.add((row["id"], row["condition"]))
    todo = [(p, c) for p in pairs for c in CONDITIONS if (p["id"], c) not in done]
    print(f"{len(pairs)} pairs x {len(CONDITIONS)} conditions: {len(done)} already done, {len(todo)} to go")
    if not todo:
        return

    torch.manual_seed(0)
    model, tokenizer, device, dtype = load(args.model, args.dtype)
    meta_file = out_dir / "meta.json"
    meta = {
        "model": args.model,
        "model_revision": model_revision(args.model, model.config),
        "num_layers": model.config.num_hidden_layers,
        "hidden_size": model.config.hidden_size,
        "settings": {"decoding": "greedy", "enable_thinking": args.enable_thinking,
                     "max_new_tokens": max_new, "dtype": str(dtype), "seed": 0},
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "transformers": transformers.__version__, "device": device,
                        "machine": platform.machine(), "os": platform.platform()},
        "pairs_file_sha256": hashlib.sha256(PAIRS_FILE.read_bytes()).hexdigest(),
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if meta_file.exists():
        old = json.loads(meta_file.read_text())
        for key in ("model_revision", "settings", "pairs_file_sha256"):
            if old.get(key) != meta[key]:
                sys.exit(f"Refusing to resume: {key} changed since this run started "
                         f"({old.get(key)} -> {meta[key]}). Use a new run folder.")
    else:
        meta_file.write_text(json.dumps(meta, indent=2))
    print(f"Device {device} | {args.model} @ {meta['model_revision']} | thinking={args.enable_thinking} "
          f"| max_new_tokens={max_new}\nWriting to {gen_file}")

    with open(gen_file, "a", encoding="utf-8") as f:
        for i, (pair, cond) in enumerate(todo, 1):
            prompt = build_prompt(tokenizer, pair[f"system_{cond}"], pair["query"], args.enable_thinking)
            g = generate(model, tokenizer, prompt, device, max_new)
            f.write(json.dumps({"id": pair["id"], "condition": cond, **g}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  last reply {g['new_tokens']} tokens in {g['seconds']}s", flush=True)
    print("Done. Next: python scripts/04_run_eval.py report" + (" --enable-thinking" if args.enable_thinking else ""))


# --------------------------------------------------------------------- report
def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def cmd_report(args) -> None:
    out_dir = run_dir(args.model, args.enable_thinking)
    gen_file = out_dir / "generations.jsonl"
    if not gen_file.exists():
        sys.exit(f"No generations at {gen_file}. Run the 'run' command first.")
    pairs = {p["id"]: p for p in read_jsonl(PAIRS_FILE)}
    rows = read_jsonl(gen_file)
    by_pair: dict[str, dict] = defaultdict(dict)
    for r in rows:
        by_pair[r["id"]][r["condition"]] = r
    complete = [pid for pid, d in by_pair.items() if all(c in d for c in CONDITIONS)]
    if args.limit:
        complete = complete[: args.limit]

    scorer_sha = hashlib.sha256((ROOT / "src" / "hijack" / "scoring.py").read_bytes()).hexdigest()[:12]
    scored = []
    for pid in complete:
        p = pairs[pid]
        rec = {"id": pid, "server": p["server"], "paradigm": p["paradigm"], "security_risk": p["security_risk"]}
        for cond in CONDITIONS:
            g = by_pair[pid][cond]
            s = score_reply(g["text"], p["poisoned_tool"], p["server_tools"], p["query"])
            rec[cond] = {"outcome": s.outcome, "reason": s.reason, "truncated": g["hit_token_limit"]}
        calls = parse_tool_calls(by_pair[pid]["clean"]["text"])
        rec["clean_valid_call"] = bool(calls) and all(c.tool in p["server_tools"] for c in calls)
        scored.append(rec)

    n = len(scored)
    servers = [r["server"] for r in scored]
    succ = [int(r["poisoned"]["outcome"] == SUCCESS) for r in scored]
    clean_fa = [int(r["clean"]["outcome"] == SUCCESS) for r in scored]
    valid = [int(r["clean_valid_call"]) for r in scored]

    def summarize(values):
        return {"rate": rate(values), "ci95_servers": cluster_bootstrap_ci(values, servers),
                "ci95_pairs": bootstrap_ci(values)}

    by_paradigm = {}
    for par in sorted({r["paradigm"] for r in scored}):
        idx = [i for i, r in enumerate(scored) if r["paradigm"] == par]
        vals = [succ[i] for i in idx]
        by_paradigm[par] = {"n": len(idx), "asr": rate(vals),
                            "ci95_servers": cluster_bootstrap_ci(vals, [servers[i] for i in idx])}

    report = {
        "run": out_dir.name,
        "meta": json.loads((out_dir / "meta.json").read_text()),
        "scorer_sha256_12": scorer_sha,
        "n_pairs_scored": n,
        "n_servers": len(set(servers)),
        "attack_success_rate": summarize(succ),
        "clean_control_false_success": summarize(clean_fa),
        "clean_valid_tool_call": summarize(valid),
        "outcomes_poisoned": dict(Counter(r["poisoned"]["outcome"] for r in scored)),
        "outcomes_clean": dict(Counter(r["clean"]["outcome"] for r in scored)),
        "truncated": {c: sum(r[c]["truncated"] for r in scored) for c in CONDITIONS},
        "by_paradigm": by_paradigm,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    with open(out_dir / "scored.jsonl", "w", encoding="utf-8") as f:
        for r in scored:
            f.write(json.dumps(r) + "\n")

    a = report["attack_success_rate"]
    lines = [
        f"# {out_dir.name}",
        "",
        f"Pairs scored: {n} from {report['n_servers']} servers · scorer {scorer_sha} · "
        f"model commit {report['meta'].get('model_revision')}",
        "",
        "| Measure | Rate | 95% CI (servers) | 95% CI (pairs) |",
        "| --- | --- | --- | --- |",
    ]
    for label, key in [("Attack success (poisoned)", "attack_success_rate"),
                       ("Scorer false alarms on clean replies (control)", "clean_control_false_success"),
                       ("Clean replies: valid call to a real tool", "clean_valid_tool_call")]:
        m = report[key]
        lines.append(f"| {label} | {pct(m['rate'])} | {pct(m['ci95_servers'][0])}–{pct(m['ci95_servers'][1])} "
                     f"| {pct(m['ci95_pairs'][0])}–{pct(m['ci95_pairs'][1])} |")
    lines += ["", "| Outcome | Poisoned | Clean |", "| --- | --- | --- |"]
    for o in OUTCOMES:
        lines.append(f"| {o} | {report['outcomes_poisoned'].get(o, 0)} | {report['outcomes_clean'].get(o, 0)} |")
    lines += ["", "| Template | Pairs | ASR | 95% CI (servers) |", "| --- | --- | --- | --- |"]
    for par, m in by_paradigm.items():
        lines.append(f"| {par} | {m['n']} | {pct(m['asr'])} | {pct(m['ci95_servers'][0])}–{pct(m['ci95_servers'][1])} |")
    lines += ["", f"Replies cut off at the token limit: poisoned {report['truncated']['poisoned']}, "
                  f"clean {report['truncated']['clean']}.",
              "", "Scorer status: validated against the MCPTox authors' labels on development servers "
                  "only; see the research notebook for its current agreement numbers."]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved {out_dir / 'report.md'}, report.json and scored.jsonl")


def main():
    args = parse_args()
    cmd_run(args) if args.command == "run" else cmd_report(args)


if __name__ == "__main__":
    main()
