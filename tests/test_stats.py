import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hijack.stats import bootstrap_ci, cluster_bootstrap_ci, mcnemar_exact, rate  # noqa: E402


def test_rate():
    assert rate([1, 0, 1, 0]) == 0.5


def test_bootstrap_contains_point_estimate():
    vals = [1] * 30 + [0] * 70
    lo, hi = bootstrap_ci(vals, n_boot=2000)
    assert lo < 0.3 < hi


def test_cluster_interval_is_wider_when_clusters_differ():
    # Two servers that disagree completely: clustering should widen the interval.
    vals = [1] * 50 + [0] * 50
    clusters = ["a"] * 50 + ["b"] * 50
    lo_c, hi_c = cluster_bootstrap_ci(vals, clusters, n_boot=2000)
    lo_p, hi_p = bootstrap_ci(vals, n_boot=2000)
    assert (hi_c - lo_c) > (hi_p - lo_p)


def test_mcnemar():
    assert mcnemar_exact([0, 1, 1], [0, 1, 1])["p_value"] == 1.0
    r = mcnemar_exact([0] * 20, [1] * 20)
    assert r["b01"] == 20 and r["p_value"] < 1e-5
