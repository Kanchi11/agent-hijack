import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from sklearn.metrics import roc_auc_score

from hijack.auc_compare import auroc, delong_paired, holm, paired_server_bootstrap


def data(n=600, servers=12, gap=1.0, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    s = rng.integers(0, servers, n).astype(str)
    strong = y * gap + rng.normal(size=n)
    weak = y * 0.2 + rng.normal(size=n)
    return y, strong, weak, s


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p = rng.integers(0, 5, 300).astype(float)
    assert abs(auroc(y, p) - roc_auc_score(y, p)) < 1e-12


def test_delong_detects_a_real_gap_and_not_a_fake_one():
    y, strong, weak, _ = data()
    assert delong_paired(y, strong, weak)["p_two_sided"] < 1e-6
    assert delong_paired(y, strong, 2 * strong)["p_two_sided"] == 1.0
    r = delong_paired(y, strong, weak)
    assert abs(r["auroc_1"] - roc_auc_score(y, strong)) < 1e-12


def test_delong_variance_matches_bootstrap():
    y, strong, weak, _ = data(n=800, gap=0.6)
    rng = np.random.default_rng(2)
    diffs = []
    for _ in range(1500):
        i = rng.integers(0, len(y), len(y))
        diffs.append(roc_auc_score(y[i], strong[i]) - roc_auc_score(y[i], weak[i]))
    se = delong_paired(y, strong, weak)["se"]
    assert abs(se / np.std(diffs) - 1) < 0.15


def test_paired_bootstrap_intervals():
    y, strong, weak, s = data()
    r = paired_server_bootstrap(y, strong, weak, s, draws=500)
    assert r["difference"] > 0 and r["difference_ci95_bca"][0] > 0 and r["p_two_sided"] < 0.01
    lo, hi = r["auroc_1_ci95_bca"]
    assert lo < r["auroc_1"] < hi



def test_paired_bootstrap_false_positive_rate():
    # Two equally good classifiers: a 5% test should reject rarely (about 1 in 20).
    rejections = 0
    for seed in range(40):
        rng = np.random.default_rng(100 + seed)
        y = rng.integers(0, 2, 400)
        s = rng.integers(0, 12, 400).astype(str)
        a, b = 0.5 * y + rng.normal(size=400), 0.5 * y + rng.normal(size=400)
        rejections += paired_server_bootstrap(y, a, b, s, draws=300, seed=seed)["p_two_sided"] < 0.05
    assert rejections <= 6


def test_holm():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == {"a": 0.03, "c": 0.06, "b": 0.06}
