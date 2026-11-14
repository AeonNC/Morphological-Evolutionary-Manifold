"""Calibration protocol: membership, out-of-sample split, positive temperature."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("torch")
from mem.detection.membership_lock import MembershipLock, MembershipLockError  # noqa: E402
from mem.evaluation.calibration_protocol import (calibration_metrics, fit_temperature,  # noqa: E402
                                                 run_calibration, split_for_calibration)


def _lock(n_val=200):
    m = {f"x:{i}": {"split": "val", "file_sha256": "h", "member": "m", "label": "a"} for i in range(n_val)}
    m["x:t"] = {"split": "test", "file_sha256": "h", "member": "m", "label": "a"}
    lock = MembershipLock("x", "a", m, {}, [], {}).seal()
    lock.record_approval(approved_by="T", approved_membership_hash=lock.membership_hash, evidence="test")
    return lock


def _overconfident(n=200, k=3, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k, n)
    logits = rng.normal(size=(n, k))
    logits[np.arange(n), y] += 1.0
    return logits * 5.0, y  # x5 = strongly overconfident


def test_split_is_disjoint_stratified_and_order_independent():
    ids = [f"r{i}" for i in range(100)]
    y = [i % 4 for i in range(100)]
    a, b = split_for_calibration(ids, y)
    assert not set(a) & set(b) and len(a) + len(b) == 100
    assert all(abs(sum(y[i] == c for i in a) - sum(y[i] == c for i in b)) <= 1 for c in range(4))
    perm = list(reversed(range(100)))
    a2, _ = split_for_calibration([ids[i] for i in perm], [y[i] for i in perm])
    assert {ids[perm[i]] for i in a2} == {ids[i] for i in a}


def test_temperature_positive_and_reduces_overconfidence():
    z, y = _overconfident()
    t = fit_temperature(z, y)
    assert t > 1.0
    assert calibration_metrics(z, y, t)["nll"] < calibration_metrics(z, y, 1.0)["nll"]


def test_run_calibration_rejects_non_val_records_and_reports_out_of_sample():
    lock = _lock()
    z, y = _overconfident()
    ids = [f"x:{i}" for i in range(200)]
    rep = run_calibration(ids, z, y, lock)
    assert rep["n_fit"] + rep["n_eval"] == 200 and rep["temperature"] > 1.0
    assert rep["calib_eval_after"]["ece_top_label_15bin"] < rep["calib_eval_before"]["ece_top_label_15bin"]
    with pytest.raises(MembershipLockError):
        run_calibration(ids[:-1] + ["x:t"], z, y, lock)  # a test record cannot be used, whatever it is called
