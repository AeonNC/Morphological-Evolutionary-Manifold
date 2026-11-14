"""Linear probe: train-only fitting, val-only reporting."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("sklearn")
from mem.training.linear_probe import fit_and_evaluate  # noqa: E402


def test_probe_separable_classes_and_train_only_scaling():
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [6, 0], [0, 6]], float)
    ytr = np.repeat([0, 1, 2], 50)
    yva = np.repeat([0, 1, 2], 20)
    Xtr = centers[ytr] + rng.normal(size=(150, 2))
    # val shifted by a constant: a scaler fitted on val would hide the shift
    Xva = centers[yva] + rng.normal(size=(60, 2)) + 100.0
    rep_shift = fit_and_evaluate(Xtr, ytr, Xva, yva, ["a", "b", "c"], C=1.0, max_iter=500, seed=0)
    Xva_ok = centers[yva] + rng.normal(size=(60, 2))
    rep_ok = fit_and_evaluate(Xtr, ytr, Xva_ok, yva, ["a", "b", "c"], C=1.0, max_iter=500, seed=0)
    assert rep_ok["accuracy"] > 0.95
    assert rep_shift["accuracy"] < rep_ok["accuracy"]  # proves val statistics were not used for scaling
    assert rep_ok["n"] == 60 and set(rep_ok["per_class"]) == {"a", "b", "c"}
