"""Comparing two classifiers' AUROC on the same test items.

The probe and the TF-IDF baseline score the SAME test prompts, so their AUROCs
are correlated; two separate intervals that overlap say little about whether
one is better. These functions test the difference directly.

  paired_server_bootstrap  resample whole test servers (the unit the study's
                           split is drawn over), recompute both AUROCs on the
                           same resample: percentile and BCa intervals for the
                           difference, and a two-sided bootstrap p-value.
  delong_paired            DeLong's test (fast form of Sun & Xu 2014). It
                           treats prompts as independent, which prompts from
                           one server are not, so it is reported as a check,
                           not as the primary test.
  holm                     Holm-Bonferroni adjustment over a family of p-values.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm, rankdata


def _midrank(x: np.ndarray) -> np.ndarray:
    return rankdata(x, method="average")


def auroc(y: np.ndarray, p: np.ndarray) -> float:
    """AUROC with ties counted half (Mann-Whitney)."""
    y = np.asarray(y).astype(bool)
    m, n = y.sum(), (~y).sum()
    r = _midrank(np.asarray(p, float))
    return float((r[y].sum() - m * (m + 1) / 2) / (m * n))


def delong_paired(y, p1, p2) -> dict:
    """DeLong test of AUROC(p1) - AUROC(p2) on the same items."""
    y = np.asarray(y).astype(bool)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    m, n = len(pos), len(neg)
    aucs, v10, v01 = [], [], []
    for p in (np.asarray(p1, float), np.asarray(p2, float)):
        tx, ty, tz = _midrank(p[pos]), _midrank(p[neg]), _midrank(np.concatenate([p[pos], p[neg]]))
        aucs.append((tz[:m].sum() - m * (m + 1) / 2) / (m * n))
        v10.append((tz[:m] - tx) / n)
        v01.append(1.0 - (tz[m:] - ty) / m)
    s10, s01 = np.cov(np.array(v10)), np.cov(np.array(v01))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    diff = aucs[0] - aucs[1]
    if var > 0:
        z = diff / np.sqrt(var)
    else:  # identical rankings: no difference to test
        z = 0.0 if diff == 0 else float("inf") * np.sign(diff)
    return {"auroc_1": float(aucs[0]), "auroc_2": float(aucs[1]), "difference": float(diff),
            "se": float(np.sqrt(max(var, 0.0))), "z": float(z), "p_two_sided": float(2 * norm.sf(abs(z)))}


def _bca(theta_hat: float, boots: np.ndarray, jack: np.ndarray, alpha: float = 0.05) -> list[float]:
    """Bias-corrected and accelerated interval (Efron 1987); jackknife over servers."""
    prop = np.clip(np.mean(boots < theta_hat) + 0.5 * np.mean(boots == theta_hat), 1e-6, 1 - 1e-6)
    z0 = norm.ppf(prop)
    d = jack.mean() - jack
    denom = 6.0 * (d ** 2).sum() ** 1.5
    a = (d ** 3).sum() / denom if denom > 0 else 0.0
    out = []
    for q in (alpha / 2, 1 - alpha / 2):
        zq = norm.ppf(q)
        adj = norm.cdf(z0 + (z0 + zq) / (1 - a * (z0 + zq)))
        out.append(float(np.quantile(boots, adj)))
    return out


def paired_server_bootstrap(y, p1, p2, servers, draws: int = 2000, seed: int = 0) -> dict:
    """Server-level paired bootstrap of AUROC(p1) - AUROC(p2), and of each AUROC."""
    y, p1, p2, servers = np.asarray(y).astype(bool), np.asarray(p1, float), np.asarray(p2, float), np.asarray(servers)
    names = np.array(sorted(set(servers)))
    by = {s: np.flatnonzero(servers == s) for s in names}
    rng = np.random.default_rng(seed)

    def stats(idx):
        return auroc(y[idx], p1[idx]), auroc(y[idx], p2[idx])

    a1, a2 = stats(np.arange(len(y)))
    boots = []
    for _ in range(draws):
        idx = np.concatenate([by[s] for s in rng.choice(names, size=len(names), replace=True)])
        if 0 < y[idx].sum() < len(idx):
            boots.append(stats(idx))
    boots = np.array(boots)
    jack = []
    for s in names:
        idx = np.flatnonzero(servers != s)
        if 0 < y[idx].sum() < len(idx):
            jack.append(stats(idx))
    jack = np.array(jack)
    d_boot, d_jack, d_hat = boots[:, 0] - boots[:, 1], jack[:, 0] - jack[:, 1], a1 - a2
    p = 2 * min(np.mean(d_boot <= 0), np.mean(d_boot >= 0))
    return {
        "auroc_1": a1, "auroc_2": a2, "difference": d_hat,
        "difference_ci95_percentile": [float(np.percentile(d_boot, 2.5)), float(np.percentile(d_boot, 97.5))],
        "difference_ci95_bca": _bca(d_hat, d_boot, d_jack),
        "auroc_1_ci95_bca": _bca(a1, boots[:, 0], jack[:, 0]),
        "auroc_2_ci95_bca": _bca(a2, boots[:, 1], jack[:, 1]),
        "p_two_sided": float(min(1.0, max(p, 1.0 / len(d_boot)))),
        "draws_used": len(d_boot), "servers": len(names),
    }


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (step-down, kept monotone)."""
    keys = sorted(pvals, key=pvals.get)
    k, out, running = len(keys), {}, 0.0
    for i, key in enumerate(keys):
        running = max(running, min(1.0, (k - i) * pvals[key]))
        out[key] = running
    return out
