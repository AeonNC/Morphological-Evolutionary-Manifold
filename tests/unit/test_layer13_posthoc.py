"""Tests for the Layer 13 follow-up helpers and the test-note provenance fix (torch-free where possible)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("layer13_posthoc", ROOT / "scripts/layer13_posthoc.py")
ph = importlib.util.module_from_spec(spec); spec.loader.exec_module(ph)


def test_choose_threshold_keeps_training_sensitivity():
    f = np.array([0.0, 0.01, 0.02, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70] + [0.8] * 10)
    y = np.array([0, 0, 0] + [1] * 17)
    t = ph.choose_threshold(f, y, 0.95)
    assert ((f[y == 1] >= t).mean()) >= 0.95
    assert t == pytest.approx(0.10)  # floor(0.05*17)=0 misses allowed -> smallest positive


def test_choose_threshold_requires_positive():
    with pytest.raises(ValueError):
        ph.choose_threshold(np.array([0.1, 0.2]), np.array([0, 0]))


def test_suspicious_mask_matches_13a_definition():
    names = ["lymphocyte", "myeloblast"]
    p = np.array([[0.4, 0.6], [0.55, 0.45], [0.5, 0.5]])
    m = ph.suspicious_mask(p, names, ["myeloblast"])
    assert m.tolist() == [True, False, False]  # argmax tie -> index 0 (lymphocyte)


def test_suspicious_classes_match_app():
    from mem.app.case_analysis import SUSPICIOUS
    assert set(ph.SUSPICIOUS) == set(SUSPICIOUS)


def test_test_note_is_dataset_aware():
    torch = pytest.importorskip("torch")  # noqa: F841 - module imports torch
    from mem.evaluation.locked_test_classifier import DEFAULT_TEST_NOTE, test_note
    assert test_note({"data_root": "/content/mll23_data"}) == DEFAULT_TEST_NOTE
    n = test_note({"data_root": "/content/l13_data/cnmc", "lock_path": "/x/cnmc_patient_lock.json"})
    assert "MLL23" not in n and "cnmc_patient_lock.json" in n
    assert test_note({"test_note": "custom"}) == "custom"
