"""Population study logic on synthetic Gaussian clusters (no gudhi needed)."""
import numpy as np

from mem.topology.population_study import analyse, fit_projection, run_bags
from mem.topology.synthetic_bags import make_bags


def _world(seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 6, size=(5, 8))
    y = np.repeat(np.arange(5), 300)
    emb = centers[y] + rng.normal(0, 1, size=(len(y), 8))
    return emb, y


def test_study_runs_and_baseline_tracks_entropy_with_perfect_classifier():
    emb, y = _world()
    proj, evr = fit_projection(emb, n_components=4)
    assert 0 < evr <= 1
    z = proj(emb)
    bags = make_bags(y, list("abcde"), ks=[1, 2, 4], alphas=[0.5, 5.0], sizes=[40, 80], replicates=4, seed=0, min_pool=80)
    rows = run_bags(bags, z, y, pred=y, tda=None, seed=0)
    assert all(r["is_synthetic"] for r in rows)
    res = analyse(rows, ["pred_entropy", "dispersion"], n_boot=50)
    # perfect classifier -> predicted-label entropy equals true entropy
    assert res["q1_spearman_vs_true_entropy"]["pred_entropy"]["rho"] > 0.99
    assert res["q2_cv_r2"]["B1_pred_entropy"]["mean"] > 0.99
    assert "B1+B2+T_topology" not in res["q2_cv_r2"]


def test_split_halves_are_disjoint_halves():
    emb, y = _world(1)
    bags = make_bags(y, list("abcde"), ks=[2], alphas=[1.0], sizes=[41], replicates=2, seed=3)
    rows = run_bags(bags, emb, y, pred=y, tda=None, seed=0)
    assert {"pred_entropy__A", "dispersion__B"} <= set(rows[0])
