import numpy as np
import pytest

from mem.anomaly.rare_cell_benchmark import (apply_threshold, bag_alert_probability, cell_level_metrics,
                                             screening_table, tpr_at_fpr)


def _scores(seed=0):
    rng = np.random.default_rng(seed)
    s = np.concatenate([rng.normal(0, 1, 5000), rng.normal(3, 1, 200)])
    y = np.concatenate([np.zeros(5000, bool), np.ones(200, bool)])
    return s, y


def test_threshold_respects_fpr_and_flags_resolution():
    s, y = _scores()
    r = tpr_at_fpr(s, y, 0.01)
    assert r["achieved_fpr"] <= 0.01 and r["fpr_resolvable"]
    assert 0.5 < r["tpr"] < 1.0
    assert not tpr_at_fpr(s, y, 1e-5)["fpr_resolvable"]


def test_apply_threshold_on_other_half():
    s, y = _scores(1)
    s2, y2 = _scores(2)
    thr = tpr_at_fpr(s, y, 0.05)["threshold"]
    r = apply_threshold(s2, y2, thr)
    assert abs(r["fpr"] - 0.05) < 0.02
    assert r["false_positives_per_10k_reference"] == pytest.approx(1e4 * r["fpr"])


def test_cell_metrics_ranges():
    s, y = _scores()
    m = cell_level_metrics(s, y)
    assert 0.95 < m["auroc"] <= 1 and m["auprc"] > m["auprc_chance"]


def test_bag_alert_probability_exact_small_case():
    # no targets, fpr 0.1, N=10, need >=1 flag: 1 - 0.9**10
    assert bag_alert_probability(10, 0.0, 0.9, 0.1, 1) == pytest.approx(1 - 0.9 ** 10, rel=1e-9)
    # perfect detector, prevalence 0.01 of 1000 -> 10 targets, need 10
    assert bag_alert_probability(1000, 0.01, 1.0, 0.0, 10) == pytest.approx(1.0)
    assert bag_alert_probability(1000, 0.01, 1.0, 0.0, 11) == pytest.approx(0.0)


def test_screening_table_monotone_in_prevalence():
    t = screening_table(0.8, 0.001, n_cells=10000, prevalences=[1e-4, 1e-3, 1e-2], min_flagged=20)
    ps = [t[k]["p_alert"] for k in ("0", "0.0001", "0.001", "0.01")]
    assert ps == sorted(ps)
