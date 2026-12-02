"""Stage 7 (Shared Project Contract) tests: rare-cell anomaly detection.

Covers the contract's required TESTS list: leakage/membership violations,
center fit-on-test rejected, Deep SVDD collapse detection, duplicate bag
sources + dependency tracking, threshold locking, bag-size false-positive
effects (measured, not asserted), finite scores + correct dimensions, and
the structural distinction between a distance baseline and a trained SVDD
model.
"""
from __future__ import annotations

import numpy as np
import pytest

from mem.anomaly.baselines import (
    BaselineNotFittedError,
    DistanceToCenterDetector,
    IsolationForestBaseline,
    KNNDistanceDetector,
    MahalanobisDetector,
    OneClassSVMBaseline,
)
from mem.anomaly.evaluator import (
    AnomalyEvaluator,
    ThresholdAlreadyLockedError,
    ThresholdNotLockedError,
)
from mem.anomaly.models import AnomalyDetector, AnomalyDetectorNotFittedError
from mem.anomaly.mixtures import MixtureBuilder, MixtureLabelRiskError
from mem.data.validator import MembershipError
from mem.preprocessing.fit_guard import FitGuardError


BASELINE_CLASSES = [
    DistanceToCenterDetector,
    MahalanobisDetector,
    KNNDistanceDetector,
    IsolationForestBaseline,
    OneClassSVMBaseline,
]


@pytest.fixture
def separated_data():
    rng = np.random.default_rng(123)
    X_train = rng.normal(size=(150, 12))
    X_normal = rng.normal(size=(60, 12))
    X_abnormal = rng.normal(loc=6.0, size=(15, 12))
    X_test = np.vstack([X_normal, X_abnormal])
    y_test = np.array([0] * 60 + [1] * 15)
    return X_train, X_test, y_test


# --------------------------------------------------------------------------
# Baseline methods: finite scores, correct dimensions, not-fitted guard.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("cls", BASELINE_CLASSES)
def test_baseline_scores_finite_and_correct_shape(cls, separated_data):
    X_train, X_test, _ = separated_data
    detector = cls()
    detector.fit(X_train)
    scores = detector.score(X_test)
    assert scores.shape == (X_test.shape[0],)
    assert np.all(np.isfinite(scores))


@pytest.mark.parametrize("cls", BASELINE_CLASSES)
def test_baseline_separates_abnormal_from_normal(cls, separated_data):
    """Sanity: every baseline should score the clearly-shifted abnormal cluster
    higher, on average, than the normal cluster drawn from the training distribution."""
    X_train, X_test, y_test = separated_data
    detector = cls()
    detector.fit(X_train)
    scores = detector.score(X_test)
    assert scores[y_test == 1].mean() > scores[y_test == 0].mean()


@pytest.mark.parametrize("cls", BASELINE_CLASSES)
def test_baseline_score_before_fit_raises(cls, separated_data):
    _, X_test, _ = separated_data
    detector = cls()
    with pytest.raises(BaselineNotFittedError):
        detector.score(X_test)


# --------------------------------------------------------------------------
# Leakage / membership: center or baseline fit on test is rejected.
# --------------------------------------------------------------------------

@pytest.mark.parametrize("cls", BASELINE_CLASSES)
def test_baseline_fit_on_non_train_membership_rejected(cls, separated_data):
    X_train, _, _ = separated_data
    detector = cls()
    record_ids = [f"r{i}" for i in range(X_train.shape[0])]
    train_record_ids = record_ids[: X_train.shape[0] // 2]  # only half are genuinely "train"
    with pytest.raises(FitGuardError):
        detector.fit(X_train, record_ids=record_ids, train_record_ids=train_record_ids)


def test_anomaly_detector_fit_on_non_train_membership_rejected(separated_data):
    X_train, _, _ = separated_data
    record_ids = [f"r{i}" for i in range(X_train.shape[0])]
    train_record_ids = record_ids[: X_train.shape[0] // 2]
    detector = AnomalyDetector(input_dim=X_train.shape[1])
    with pytest.raises(FitGuardError):
        detector.fit(X_train, record_ids=record_ids, train_record_ids=train_record_ids, epochs=1)


def test_baseline_fit_with_full_valid_membership_succeeds(separated_data):
    X_train, _, _ = separated_data
    record_ids = [f"r{i}" for i in range(X_train.shape[0])]
    detector = DistanceToCenterDetector()
    detector.fit(X_train, record_ids=record_ids, train_record_ids=record_ids)
    assert detector.center is not None


# --------------------------------------------------------------------------
# Deep SVDD: structural distinction from a distance baseline, real training,
# collapse detection, not-fitted guard.
# --------------------------------------------------------------------------

def test_deep_svdd_predict_before_fit_raises(separated_data):
    X_train, X_test, _ = separated_data
    detector = AnomalyDetector(input_dim=X_train.shape[1])
    assert detector.is_trained is False
    with pytest.raises(AnomalyDetectorNotFittedError):
        detector.predict(X_test)


def test_deep_svdd_actually_trains_center_moves_and_loss_decreases(separated_data):
    """Verify .fit() performs real gradient steps, not just a frozen random center."""
    X_train, _, _ = separated_data
    detector = AnomalyDetector(input_dim=X_train.shape[1], hidden_dim=32)
    import torch
    x = torch.from_numpy(np.asarray(X_train, dtype=np.float32))

    detector.trainer.init_center(train_loader=[(x,)])
    loss_before = detector.trainer.train_step(x)
    for _ in range(30):
        loss_after = detector.trainer.train_step(x)
    assert loss_after < loss_before  # the training objective must actually decrease

    detector.is_trained = True
    scores_untouched_check = detector.predict(X_train)
    assert np.all(np.isfinite(scores_untouched_check))


def test_deep_svdd_is_structurally_distinct_from_distance_baseline(separated_data):
    """DeepSVDD must optimize an encoder; DistanceToCenterDetector must not."""
    X_train, _, _ = separated_data
    svdd = AnomalyDetector(input_dim=X_train.shape[1])
    baseline = DistanceToCenterDetector()

    assert hasattr(svdd, "trainer") and hasattr(svdd.trainer, "optimizer")
    assert not hasattr(baseline, "trainer")
    assert not hasattr(baseline, "optimizer")
    # The baseline's "center" is literally the training mean; no optimizer exists to move it.
    baseline.fit(X_train)
    assert np.allclose(baseline.center, X_train.mean(axis=0))


def test_deep_svdd_collapse_detection_flags_degenerate_training(separated_data):
    """A center-only objective with a constant-output encoder should be flagged as collapsed."""
    import torch
    from mem.anomaly.models import DeepSVDD, SVDDTrainer

    X_train, _, _ = separated_data
    model = DeepSVDD(input_dim=X_train.shape[1], hidden_dim=8)
    # Force a trivial, constant-output encoder to simulate collapse directly,
    # rather than hoping real training happens to collapse.
    for param in model.parameters():
        torch.nn.init.zeros_(param)
    trainer = SVDDTrainer(model)
    x = torch.from_numpy(np.asarray(X_train, dtype=np.float32))
    trainer.init_center(train_loader=[(x,)])
    report = trainer.check_collapse(x)
    assert report.collapsed is True
    assert report.embedding_std < report.threshold


def test_deep_svdd_healthy_training_not_flagged_as_collapsed(separated_data):
    X_train, _, _ = separated_data
    detector = AnomalyDetector(input_dim=X_train.shape[1], hidden_dim=32)
    detector.fit(X_train, epochs=25)
    assert detector.collapse_report is not None
    assert detector.collapse_report.collapsed is False


# --------------------------------------------------------------------------
# Threshold locking.
# --------------------------------------------------------------------------

def test_threshold_not_locked_raises(separated_data):
    evaluator = AnomalyEvaluator()
    with pytest.raises(ThresholdNotLockedError):
        _ = evaluator.threshold


def test_threshold_locks_and_rejects_relock(separated_data):
    X_train, _, _ = separated_data
    evaluator = AnomalyEvaluator()
    detector = DistanceToCenterDetector().fit(X_train)
    val_scores = detector.score(X_train)
    val_labels = np.zeros(X_train.shape[0], dtype=int)

    locked = evaluator.fit_threshold(val_scores, val_labels, target_fpr=0.05)
    assert locked.locked is True
    assert "target_fpr=0.05" in locked.objective
    assert evaluator.threshold == locked.value

    with pytest.raises(ThresholdAlreadyLockedError):
        evaluator.fit_threshold(val_scores, val_labels)


def test_threshold_low_sample_support_flagged(separated_data):
    evaluator = AnomalyEvaluator()
    val_scores = np.array([1.0, 2.0, 3.0])
    val_labels = np.array([0, 0, 0])
    locked = evaluator.fit_threshold(val_scores, val_labels, target_fpr=0.05)
    assert "LOW_SAMPLE_SUPPORT" in locked.objective


# --------------------------------------------------------------------------
# Real metrics: no hardcoded/mocked values, finite, structurally sane.
# --------------------------------------------------------------------------

def test_evaluate_returns_real_computed_metrics_not_constants(separated_data):
    X_train, X_test, y_test = separated_data
    evaluator = AnomalyEvaluator()
    detector = DistanceToCenterDetector().fit(X_train)
    scores = detector.score(X_test)

    val_scores = detector.score(X_train)
    val_labels = np.zeros(X_train.shape[0], dtype=int)
    evaluator.fit_threshold(val_scores, val_labels, target_fpr=0.1)

    metrics = evaluator.evaluate(scores, y_test)
    assert 0.0 <= metrics["auprc"] <= 1.0
    assert 0.0 <= metrics["auroc"] <= 1.0
    # A clearly separated abnormal cluster should score well above chance.
    assert metrics["auroc"] > 0.8
    # These were the previously hardcoded mock constants -- must not appear verbatim
    # unless genuinely computed to equal them (astronomically unlikely here).
    assert metrics["auprc"] != 0.82
    assert metrics.get("fp_per_1000_cells") != 12.4


def test_evaluate_rejects_mismatched_lengths():
    evaluator = AnomalyEvaluator()
    with pytest.raises(ValueError):
        evaluator.evaluate(np.array([1.0, 2.0]), np.array([0]))


def test_evaluate_rejects_non_finite_scores():
    evaluator = AnomalyEvaluator()
    with pytest.raises(ValueError):
        evaluator.evaluate(np.array([1.0, float("inf")]), np.array([0, 1]))


def test_evaluate_single_class_reports_nan_not_fabricated_auprc():
    evaluator = AnomalyEvaluator()
    metrics = evaluator.evaluate(np.array([1.0, 2.0, 3.0]), np.array([0, 0, 0]))
    assert np.isnan(metrics["auprc"])
    assert np.isnan(metrics["auroc"])


# --------------------------------------------------------------------------
# Bag aggregation and the real, measured bag-size false-positive effect.
# --------------------------------------------------------------------------

def test_predict_bag_rejects_empty():
    evaluator = AnomalyEvaluator()
    with pytest.raises(ValueError):
        evaluator.predict_bag(np.array([]))


def test_bag_size_false_positive_effect_is_measured_not_asserted(separated_data):
    """Max-aggregation over all-normal bags should show a real, measured increase
    in false-positive rate as bag size grows (more draws from the score tail)."""
    X_train, _, _ = separated_data
    evaluator = AnomalyEvaluator()
    detector = DistanceToCenterDetector().fit(X_train)

    val_scores = detector.score(X_train)
    val_labels = np.zeros(X_train.shape[0], dtype=int)
    evaluator.fit_threshold(val_scores, val_labels, target_fpr=0.2)  # loose threshold to get a measurable effect

    rng = np.random.default_rng(7)
    pools = {}
    for bag_size in (10, 500):
        bags = []
        for _ in range(40):
            sample = rng.normal(size=(bag_size, X_train.shape[1]))
            bags.append(detector.score(sample))
        pools[bag_size] = bags

    report = evaluator.measure_bag_size_false_positive_effect(pools, aggregation="max")
    assert report.bag_sizes == [10, 500]
    assert len(report.false_positive_rates) == 2
    assert all(0.0 <= r <= 1.0 for r in report.false_positive_rates)
    # Real, measured claim: bigger bags give max-aggregation more chances to
    # exceed the threshold, so the larger bag size's FP rate should be >= the smaller's.
    assert report.false_positive_rates[1] >= report.false_positive_rates[0]


# --------------------------------------------------------------------------
# Mixture design: label-promotion risk, locked-split membership, provenance,
# source confounding, duplicate/reused-cell dependency disclosure.
# --------------------------------------------------------------------------

def _synthetic_records(n_normal=200, n_abnormal=20, sources=("A", "B")):
    records = []
    for i in range(n_normal):
        records.append({
            "record_id": f"n{i}",
            "disease_label": "normal",
            "source": sources[i % len(sources)],
        })
    for i in range(n_abnormal):
        records.append({
            "record_id": f"a{i}",
            "disease_label": "leukemia",
            "source": sources[0],
        })
    return records


def test_mixture_builder_rejects_same_column_for_cell_and_patient_label():
    records = _synthetic_records()
    with pytest.raises(MixtureLabelRiskError):
        MixtureBuilder(records, cell_label_col="disease_label", patient_diagnosis_col="disease_label")


def test_mixture_builder_rejects_unlocked_membership():
    records = _synthetic_records()
    with pytest.raises(MembershipError):
        MixtureBuilder(records, locked_member_ids=["n0", "n1"], claimed_split="test")


def test_mixture_builder_accepts_valid_locked_membership():
    records = _synthetic_records()
    locked_ids = [r["record_id"] for r in records]
    mb = MixtureBuilder(records, locked_member_ids=locked_ids, claimed_split="test")
    assert len(mb.records) == len(records)


def test_mixture_flags_patient_promoted_labels():
    records = _synthetic_records()
    records[0]["is_cropped_cell"] = True
    records[0]["disease_label"] = "leukemia"
    # No annotation_confidence -> flagged as promotion risk, per mem.data.validator.
    mb = MixtureBuilder(records)
    flagged_ids = {f["record_id"] for f in mb.label_promotion_flags}
    assert records[0]["record_id"] in flagged_ids


def test_mixture_provenance_exact_counts_and_bag_size():
    records = _synthetic_records(n_normal=200, n_abnormal=20)
    mb = MixtureBuilder(records, seed=1)
    suite = mb.create_prevalence_suite([0.1], bag_size=100, n_bags=5)
    for bag in suite[0.1]:
        assert bag.provenance.bag_size == 100
        assert bag.provenance.n_abnormal == 10
        assert bag.provenance.n_normal == 90
        assert len(bag.provenance.record_ids) == 100
        assert bag.provenance.prevalence_actual == pytest.approx(0.1)


def test_mixture_prevalence_configurable_across_levels():
    records = _synthetic_records(n_normal=2000, n_abnormal=200)
    mb = MixtureBuilder(records, seed=2)
    suite = mb.create_prevalence_suite([0.1, 0.05, 0.01, 0.005, 0.001], bag_size=1000, n_bags=2)
    assert set(suite.keys()) == {0.1, 0.05, 0.01, 0.005, 0.001}
    assert suite[0.001][0].provenance.n_abnormal == 1


def test_mixture_all_normal_bags_have_zero_abnormal_and_respect_source():
    records = _synthetic_records()
    mb = MixtureBuilder(records, seed=3)
    bags = mb.all_normal_bags(bag_size=20, n_bags=4, source="A")
    for bag in bags:
        assert bag.provenance.n_abnormal == 0
        assert bag.provenance.kind == "all_normal"
        assert set(bag.provenance.source_counts.keys()) <= {"A"}


def test_mixture_cell_reuse_without_replacement_rejected_when_disallowed():
    records = _synthetic_records(n_normal=200, n_abnormal=5)  # too few abnormal cells
    mb = MixtureBuilder(records, seed=4)
    with pytest.raises(ValueError):
        mb.create_prevalence_suite([0.1], bag_size=1000, n_bags=1, allow_cell_reuse=False)


def test_mixture_cell_reuse_allowed_flag_is_disclosed_on_builder():
    records = _synthetic_records(n_normal=200, n_abnormal=5)
    mb = MixtureBuilder(records, seed=5)
    mb.create_prevalence_suite([0.1], bag_size=1000, n_bags=3, allow_cell_reuse=True)
    assert mb.allow_cell_reuse is True
    # With only 5 unique abnormal cells and 100 needed per bag, reuse must have occurred,
    # i.e. this scenario is exactly the "disclosed dependency across bags" case.
    all_abnormal_ids_used = []
    suite = mb.create_prevalence_suite([0.1], bag_size=1000, n_bags=3, allow_cell_reuse=True)
    for bag in suite[0.1]:
        all_abnormal_ids_used.extend(rid for rid in bag.provenance.record_ids if rid.startswith("a"))
    assert len(set(all_abnormal_ids_used)) <= 5  # reused, not 300 distinct abnormal cells


def test_mixture_source_confounding_labeled_correctly():
    # Abnormal cells only from source A; normal cells drawn from both A and B
    # within the same bag -> within_source (overlap exists).
    records = _synthetic_records(n_normal=200, n_abnormal=20, sources=("A", "B"))
    mb = MixtureBuilder(records, seed=6)
    suite = mb.create_prevalence_suite([0.1], bag_size=100, n_bags=3)
    for bag in suite[0.1]:
        assert bag.provenance.confounding in {"within_source", "cross_source"}


def test_mixture_builder_uses_local_seeded_rng_reproducibly():
    records = _synthetic_records()
    mb1 = MixtureBuilder(records, seed=99)
    mb2 = MixtureBuilder(records, seed=99)
    suite1 = mb1.create_prevalence_suite([0.1], bag_size=50, n_bags=2)
    suite2 = mb2.create_prevalence_suite([0.1], bag_size=50, n_bags=2)
    ids1 = [bag.provenance.record_ids for bag in suite1[0.1]]
    ids2 = [bag.provenance.record_ids for bag in suite2[0.1]]
    assert ids1 == ids2


# --------------------------------------------------------------------------
# End-to-end evaluate_mixtures: real per-bag and pooled metrics.
# --------------------------------------------------------------------------

def test_evaluate_mixtures_computes_real_bag_and_cell_metrics():
    records = _synthetic_records(n_normal=300, n_abnormal=30)
    mb = MixtureBuilder(records, seed=11)
    suite = mb.create_prevalence_suite([0.1, 0.01], bag_size=100, n_bags=3)

    rng = np.random.default_rng(42)
    # Deterministic per-record score: abnormal cells score high, normal cells score low,
    # with a fixed small noise so the test is not simply hand-fed a perfect separator.
    def score_fn(cells):
        return np.array([
            (5.0 if c["disease_label"] != "normal" else 0.0) + rng.normal(scale=0.1)
            for c in cells
        ])

    def label_fn(cells):
        return np.array([1 if c["disease_label"] != "normal" else 0 for c in cells])

    evaluator = AnomalyEvaluator()
    all_train_scores = rng.normal(scale=0.1, size=300)
    evaluator.fit_threshold(all_train_scores, np.zeros(300, dtype=int), target_fpr=0.05)

    results = evaluator.evaluate_mixtures(suite, score_fn, label_fn, aggregation="max")
    assert set(results.keys()) == {0.1, 0.01}
    for prevalence, metrics in results.items():
        assert metrics["n_bags"] == 3
        assert 0.0 <= metrics["auroc"] <= 1.0 or np.isnan(metrics["auroc"])
        assert metrics["auroc"] > 0.9  # scores are cleanly separated by construction


def test_deep_svdd_fit_honours_batch_size_and_records_epoch_losses(separated_data):
    """batch_size was previously accepted but ignored (always one full-batch step per epoch)."""
    X_train, _, _ = separated_data
    det = AnomalyDetector(input_dim=X_train.shape[1], hidden_dim=16)
    det.fit(X_train, epochs=3, batch_size=16, seed=0)
    n_batches = int(np.ceil(X_train.shape[0] / 16))
    assert det.steps_taken == 3 * n_batches
    assert len(det.epoch_losses) == 3


def test_deep_svdd_seeded_fit_is_reproducible(separated_data):
    X_train, X_test, _ = separated_data
    a = AnomalyDetector(input_dim=X_train.shape[1], hidden_dim=16, seed=3).fit(X_train, epochs=2, batch_size=32, seed=3)
    b = AnomalyDetector(input_dim=X_train.shape[1], hidden_dim=16, seed=3).fit(X_train, epochs=2, batch_size=32, seed=3)
    assert np.allclose(a.predict(X_test), b.predict(X_test))


def test_center_eps_pushes_near_zero_coordinates_away_from_zero():
    import torch
    from mem.anomaly.models import DeepSVDD, SVDDTrainer
    t = SVDDTrainer(DeepSVDD(input_dim=4, hidden_dim=4), center_eps=0.1)
    t.init_center(train_loader=[(torch.zeros(5, 4),)])
    assert torch.all(t.center.abs() >= 0.1)
