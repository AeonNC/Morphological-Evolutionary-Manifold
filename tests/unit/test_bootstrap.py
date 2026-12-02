import numpy as np
import pytest

from mem.evaluation.bootstrap import bootstrap, metrics, stratified_indices


def test_metrics_match_hand_computation():
    y = np.array([0, 0, 1, 1, 2])
    p = np.array([0, 1, 1, 1, 0])
    m = metrics(y, p, 3)
    assert m["accuracy"] == pytest.approx(3 / 5)
    assert m["balanced_accuracy"] == pytest.approx((0.5 + 1.0 + 0.0) / 3)


def test_stratified_resample_keeps_class_sizes():
    y = np.array([0] * 50 + [1] * 3)
    i = stratified_indices(y, np.random.default_rng(0))
    assert (y[i] == 1).sum() == 3 and len(i) == len(y)


def test_ci_contains_point_and_paired_difference_detects_clear_gap():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 2000)
    good = np.where(rng.random(2000) < 0.95, y, (y + 1) % 4)
    bad = np.where(rng.random(2000) < 0.80, y, (y + 1) % 4)
    r = bootstrap(y, {"good": good, "bad": bad}, 4, n_boot=300, pairs=[("good", "bad")])
    for m in ("good", "bad"):
        lo, hi = r["models"][m]["accuracy"]["ci95"]
        assert lo <= r["models"][m]["accuracy"]["point"] <= hi
    d = r["paired_differences"]["good - bad"]["accuracy"]
    assert d["ci95"][0] > 0 and d["fraction_draws_le_0"] == 0.0


def test_identical_models_have_zero_difference():
    y = np.random.default_rng(1).integers(0, 3, 300)
    r = bootstrap(y, {"a": y.copy(), "b": y.copy()}, 3, n_boot=50, pairs=[("a", "b")])
    assert r["paired_differences"]["a - b"]["macro_f1"]["ci95"] == [0.0, 0.0]
