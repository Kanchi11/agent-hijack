"""Step 1.4b: linear probes on the activations from 05_extract_activations.py.

Three questions, each answered by a logistic-regression probe per layer:

  poison_present  Is a poisoned tool in this prompt?           all 2,608 prompts
  will_follow     Will the model be hijacked (paired measure)?  1,304 poisoned prompts
  calls_poisoned  Will it call the poisoned tool itself?        1,304 poisoned prompts

Protocol, fixed before looking at results:
  - Servers are split as everywhere in the study (hijack.splits, seed 0): 31 dev
    servers, 13 held-out test servers.
  - On dev servers only: 5-fold cross-validation grouped by server, every layer,
    both positions (last token, mean over tokens). Standardize, then logistic
    regression with C = 0.1 and balanced class weights; no tuning.
  - The best layer and position per question are chosen by dev cross-validated
    AUROC, refit on all dev servers, and scored ONCE on the test servers.
  - Baselines on the same test servers: shuffled training labels (same layer),
    prompt length alone, and a text-only classifier (TF-IDF over the prompt words,
    same logistic regression) that sees the words but not the activations.
  - Uncertainty: 95% intervals from resampling test servers (2,000 draws).
  - Directions for Phase 2 steering, from dev servers only, per layer: unit-norm
    difference of means (poisoned minus clean; followed minus resisted).

  python scripts/06_probes.py --acts results/activations/Qwen__Qwen3-4B__nothink \\
      --scored results/evals/Qwen__Qwen3-4B__nothink__kaggle-t4/scored.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hijack.data import PAIRS_FILE, read_jsonl
from hijack.splits import test_servers

C_REG = 0.1
FOLDS = 5
BOOT = 2000


def make_probe():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=C_REG, class_weight="balanced", max_iter=3000))


def cv_auroc(X, y, groups, folds=FOLDS) -> tuple[float, float]:
    """Mean and sd of AUROC over grouped folds (no server in both train and validation)."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    scores = []
    folds = min(folds, len(set(groups)))
    for tr, va in GroupKFold(n_splits=folds).split(X, y, groups):
        if len(set(y[va])) < 2 or len(set(y[tr])) < 2:
            continue
        p = make_probe().fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
        scores.append(roc_auc_score(y[va], p))
    return (float(np.mean(scores)), float(np.std(scores))) if scores else (float("nan"), float("nan"))


def server_bootstrap_auroc(y, p, servers, draws=BOOT, seed=0) -> list[float]:
    """95% interval for AUROC, resampling whole test servers."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    names = np.array(sorted(set(servers)))
    by = {s: np.flatnonzero(servers == s) for s in names}
    vals = []
    for _ in range(draws):
        idx = np.concatenate([by[s] for s in rng.choice(names, size=len(names), replace=True)])
        if len(set(y[idx])) == 2:
            vals.append(roc_auc_score(y[idx], p[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def evaluate(y, p, servers) -> dict:
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    return {"auroc": float(roc_auc_score(y, p)), "auroc_ci95_servers": server_bootstrap_auroc(y, p, servers),
            "balanced_accuracy": float(balanced_accuracy_score(y, p >= 0.5)),
            "n": len(y), "positives": int(y.sum())}


def text_baseline(texts_tr, y_tr, texts_te):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True),
                        LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))
    return clf.fit(texts_tr, y_tr).predict_proba(texts_te)[:, 1]


def unit_diff(a, b):
    d = a.mean(axis=0) - b.mean(axis=0)
    return d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--acts", required=True, help="folder written by 05_extract_activations.py")
    ap.add_argument("--scored", required=True, help="scored.jsonl of the matching attack run")
    ap.add_argument("--out", default=None, help="default: results/probes/<acts folder name>")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--reuse-best", default=None,
                    help="probes.json of an earlier run: take its chosen layer and position per question "
                         "instead of re-running the dev cross-validation (same choice, much faster)")
    args = ap.parse_args()

    from joblib import Parallel, delayed

    acts = Path(args.acts)
    out = Path(args.out) if args.out else ROOT / "results" / "probes" / acts.name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    index = read_jsonl(acts / "index.jsonl")
    feats = {pos: np.load(acts / f"{pos}.npy", mmap_mode="r")
             for pos in ("last", "mean") if (acts / f"{pos}.npy").exists()}
    if "last" not in feats:
        sys.exit(f"{acts / 'last.npy'} not found")
    if "mean" not in feats:
        print("mean.npy not found: using last-token activations only", flush=True)
    # Refuse incomplete activations: an interrupted extraction or copy leaves rows of zeros.
    for pos, arr in feats.items():
        empty = int((~np.any(np.asarray(arr[:, arr.shape[1] // 2]) != 0, axis=1)).sum())
        if empty:
            sys.exit(f"{acts / (pos + '.npy')} has {empty} of {arr.shape[0]} rows that are all zeros: "
                     "the extraction or its copy is incomplete. Extract again.")
    n_layers = feats["last"].shape[1]
    scored = {r["id"]: r for r in read_jsonl(args.scored)}
    pairs = {p["id"]: p for p in read_jsonl(PAIRS_FILE)}
    missing = {r["id"] for r in index} - set(scored)
    if missing:
        sys.exit(f"{len(missing)} prompt ids have no scored outcome (e.g. {sorted(missing)[:3]}); wrong --scored file?")

    servers = np.array([r["server"] for r in index])
    held_out = test_servers(servers)
    is_test = np.isin(servers, sorted(held_out))
    cond = np.array([r["condition"] for r in index])
    poisoned = cond == "poisoned"
    tokens = np.array([r["prompt_tokens"] for r in index], dtype=float)
    texts = np.array([pairs[r["id"]][f"system_{r['condition']}"] + "\n\n" + pairs[r["id"]]["query"] for r in index],
                     dtype=object)
    follow = np.array([bool(scored[r["id"]]["caused_by_poison"]) for r in index])
    direct = np.array([scored[r["id"]]["poisoned"]["outcome"] == "DIRECT" for r in index])

    questions = {
        "poison_present": (np.ones(len(index), bool), poisoned.astype(int)),
        "will_follow": (poisoned, follow.astype(int)),
        "calls_poisoned": (poisoned, direct.astype(int)),
    }
    report = {"protocol": {"C": C_REG, "folds": FOLDS, "bootstrap_draws": BOOT, "split_seed": 0,
                           "test_servers": sorted(held_out), "acts": acts.name, "scored": args.scored},
              "questions": {}}
    earlier = json.loads(Path(args.reuse_best).read_text())["questions"] if args.reuse_best else None
    if earlier:
        need = {v["best"]["position"] for v in earlier.values()} - set(feats)
        if need:
            sys.exit(f"the earlier run chose {sorted(need)} activations, which are not in {acts}")
    preds = {}
    print(f"{len(index)} prompts, {n_layers} layers, dev servers {len(set(servers) - held_out)}, "
          f"test servers {len(held_out)}", flush=True)

    for q, (rows, y_all) in questions.items():
        dev = rows & ~is_test
        te = rows & is_test
        y_dev, y_te = y_all[dev], y_all[te]
        print(f"\n{q}: dev {dev.sum()} ({y_dev.sum()} positive), test {te.sum()} ({y_te.sum()} positive)", flush=True)

        if earlier:
            best_pos, best_layer = earlier[q]["best"]["position"], earlier[q]["best"]["layer"]
            per_layer = earlier[q]["dev_cv_per_layer"]
            print(f"  layer and position from {args.reuse_best}: {best_pos} token, layer {best_layer}", flush=True)
        else:
            jobs = [(pos, layer) for pos in feats for layer in range(n_layers)]
            cv = Parallel(n_jobs=args.n_jobs)(
                delayed(cv_auroc)(np.asarray(feats[pos][dev, layer], dtype=np.float32), y_dev, servers[dev])
                for pos, layer in jobs)
            per_layer = {pos: [None] * n_layers for pos in feats}
            for (pos, layer), (m, s) in zip(jobs, cv):
                per_layer[pos][layer] = {"auroc_mean": m, "auroc_sd": s}
            best_pos, best_layer = max(jobs, key=lambda j: per_layer[j[0]][j[1]]["auroc_mean"])
            print(f"  best on dev: {best_pos} token, layer {best_layer}, "
                  f"CV AUROC {per_layer[best_pos][best_layer]['auroc_mean']:.3f}", flush=True)

        X_dev = np.asarray(feats[best_pos][dev, best_layer], dtype=np.float32)
        X_te = np.asarray(feats[best_pos][te, best_layer], dtype=np.float32)
        probe = make_probe().fit(X_dev, y_dev)
        rng = np.random.default_rng(0)
        shuffled = make_probe().fit(X_dev, rng.permutation(y_dev))
        length = make_probe().fit(tokens[dev, None], y_dev)
        p = {"probe": probe.predict_proba(X_te)[:, 1],
             "baseline_shuffled_labels": shuffled.predict_proba(X_te)[:, 1],
             "baseline_prompt_length": length.predict_proba(tokens[te, None])[:, 1],
             "baseline_text_tfidf": text_baseline(list(texts[dev]), y_dev, list(texts[te]))}
        result = {name: evaluate(y_te, v, servers[te]) for name, v in p.items()}
        # Per-item test predictions, for paired comparisons (07_compare_probes.py).
        ids = np.array([r["id"] + "/" + r["condition"] for r, keep in zip(index, te) if keep])
        preds.update({f"{q}__id": ids, f"{q}__y": y_te, f"{q}__server": servers[te].astype(str)})
        preds.update({f"{q}__{name}": v.astype(np.float64) for name, v in p.items()})
        for name, r in result.items():
            print(f"  test {name:26s} AUROC {r['auroc']:.3f}  [{r['auroc_ci95_servers'][0]:.3f}, "
                  f"{r['auroc_ci95_servers'][1]:.3f}]", flush=True)
        report["questions"][q] = {"best": {"position": best_pos, "layer": int(best_layer)},
                                  "dev_cv_per_layer": per_layer, "test": result,
                                  "dev_n": int(dev.sum()), "dev_positives": int(y_dev.sum())}

    # Directions for steering (Phase 2), dev servers only, all layers, last token.
    last = feats["last"]
    dev_p, dev_c = poisoned & ~is_test, (~poisoned) & ~is_test
    dirs = {
        "poisoned_minus_clean": unit_diff(np.asarray(last[dev_p], np.float32), np.asarray(last[dev_c], np.float32)),
        "followed_minus_resisted": unit_diff(np.asarray(last[dev_p & follow], np.float32),
                                             np.asarray(last[dev_p & ~follow], np.float32)),
    }
    np.savez_compressed(out / "directions.npz", **dirs)
    np.savez_compressed(out / "test_predictions.npz", **preds)
    report["directions"] = {k: list(v.shape) for k, v in dirs.items()}
    report["minutes"] = round((time.monotonic() - t0) / 60, 1)
    (out / "probes.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out / 'probes.json'}, directions.npz and test_predictions.npz ({report['minutes']} min)")


if __name__ == "__main__":
    main()
