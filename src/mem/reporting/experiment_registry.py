"""Pre-specified experiment registry (Stage 9).

Implements the contract's PRE-SPECIFY requirement: every comparison this
project intends to run is declared *before* any result exists, with its
question, primary endpoint, data/split references, seed plan, comparator,
compute budget, stopping rule, threshold policy, and required artifacts
all fixed in advance. ``evaluation_status`` tracks what has actually been
executed using the project-wide status model
(``NOT_STARTED`` / ``IMPLEMENTED_UNVERIFIED`` / ``SYNTHETIC_VALIDATED`` /
``REAL_DATA_VALIDATED`` / ``SCIENTIFICALLY_EVALUATED`` / ``BLOCKED``) — never
"complete". Declaring an entry does not claim it was run; ``run_log``
records what was actually executed, honestly, including empty.

Research Use Only. MEM is not validated for clinical diagnosis, treatment
selection, molecular profiling, clonal lineage reconstruction, or clinical
minimal/measurable residual disease reporting.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Dict, List, Optional


class EvaluationStatus(str, Enum):
    """The project-wide status model. Never use a bare string "complete"."""

    NOT_STARTED = "NOT_STARTED"
    IMPLEMENTED_UNVERIFIED = "IMPLEMENTED_UNVERIFIED"
    SYNTHETIC_VALIDATED = "SYNTHETIC_VALIDATED"
    REAL_DATA_VALIDATED = "REAL_DATA_VALIDATED"
    SCIENTIFICALLY_EVALUATED = "SCIENTIFICALLY_EVALUATED"
    BLOCKED = "BLOCKED"


class RegistryError(ValueError):
    """Raised when an experiment entry is missing a required field."""


_REQUIRED_FIELDS = (
    "experiment_id",
    "question",
    "primary_endpoint",
    "datasets_labels",
    "split_lock_ref",
    "model_config",
    "seed_plan",
    "comparator",
    "compute_budget",
    "stopping_rule",
    "threshold_policy",
    "required_artifacts",
)


@dataclass
class ExperimentEntry:
    """One pre-specified comparison. All fields below are required by the
    contract's PRE-SPECIFY section; none may be filled in after results
    exist — this dataclass intentionally has no "results" field of its own.
    """

    experiment_id: str
    question: str
    primary_endpoint: str
    datasets_labels: str
    split_lock_ref: str
    model_config: str
    seed_plan: str
    comparator: str
    compute_budget: str
    stopping_rule: str
    threshold_policy: str
    required_artifacts: List[str] = field(default_factory=list)
    evaluation_status: EvaluationStatus = EvaluationStatus.NOT_STARTED
    run_log: List[str] = field(default_factory=list)
    unit_of_independence: str = "unspecified"

    def validate(self) -> None:
        for name in _REQUIRED_FIELDS:
            value = getattr(self, name)
            if value is None or value == "" or value == []:
                raise RegistryError(
                    f"ExperimentEntry {self.experiment_id!r} missing required field {name!r}"
                )

    def record_run(self, note: str, new_status: EvaluationStatus) -> None:
        """Honestly record what was actually executed. Never silently
        promote status without a corresponding log entry."""
        self.run_log.append(note)
        self.evaluation_status = new_status

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["evaluation_status"] = self.evaluation_status.value
        return d


class ExperimentRegistry:
    """Holds the pre-specified set of experiments. Entries are added before
    any run; ``record_run`` on the returned entry is the only way status
    moves off NOT_STARTED, and only in response to a real executed step.
    """

    def __init__(self) -> None:
        self._entries: Dict[str, ExperimentEntry] = {}

    def register(self, entry: ExperimentEntry) -> ExperimentEntry:
        entry.validate()
        if entry.experiment_id in self._entries:
            raise RegistryError(f"Duplicate experiment_id: {entry.experiment_id}")
        self._entries[entry.experiment_id] = entry
        return entry

    def get(self, experiment_id: str) -> ExperimentEntry:
        return self._entries[experiment_id]

    def all(self) -> List[ExperimentEntry]:
        return list(self._entries.values())

    def to_dict(self) -> Dict[str, Any]:
        return {eid: e.to_dict() for eid, e in self._entries.items()}


def build_core_comparison_registry() -> ExperimentRegistry:
    """The contract's seven named CORE COMPARISONS, pre-specified.

    None of these entries claims a result. Each starts NOT_STARTED;
    ``record_run`` must be called with an honest note describing what
    was actually executed (e.g. "ran smoke-test mechanics on synthetic
    fixtures; no real data; no scientific conclusion") before status can
    move anywhere else.
    """
    registry = ExperimentRegistry()

    comparisons = [
        dict(
            experiment_id="cnn_vs_vit",
            question="Does a ViT-Small backbone change downstream embedding quality vs a CNN (ResNet-50/EfficientNet) backbone?",
            primary_endpoint="Representation-learning task metric (Stage 5 trainer) on a held-out validation split.",
            datasets_labels="Synthetic fixtures only (Stage 5); real dataset role: TXL-PBC/AML-Cytomorphology per Stage 2 adapters, not yet acquired.",
            split_lock_ref="mem.governance.split_lock.SplitLock (patient/slide-aware, Stage 2)",
            model_config="mem.representation.backbones.{ResNet50Backbone,EfficientNetBackbone,ViTSmallBackbone}",
            seed_plan="Fixed seed per repeated run; repeat count TBD when real data is available (contract: 'where feasible').",
            comparator="Same trainer/optimizer/schedule, backbone swapped only.",
            compute_budget="CPU smoke/pilot only in this environment; no GPU budget allocated yet.",
            stopping_rule="Fixed epoch budget for smoke runs; no early-stopping-on-test.",
            threshold_policy="Not applicable to this comparison (no classification threshold).",
            required_artifacts=["run_manifest.json", "trainer_metrics.json"],
        ),
        dict(
            experiment_id="vit_vs_vit_gla",
            question="Does enabling GLA (global+local attention pooling) change representation quality over plain ViT-Small pooling?",
            primary_endpoint="Representation-learning task metric with use_gla=False vs use_gla=True, same backbone/seed.",
            datasets_labels="Synthetic fixtures only (Stage 5).",
            split_lock_ref="mem.governance.split_lock.SplitLock",
            model_config="mem.representation.backbones.ViTSmallBackbone(use_gla={True,False})",
            seed_plan="Fixed seed; same initialization for both arms where architecture permits.",
            comparator="Identical trainer config; only GLA on/off differs.",
            compute_budget="CPU smoke only.",
            stopping_rule="Fixed epoch budget.",
            threshold_policy="Not applicable.",
            required_artifacts=["run_manifest.json", "trainer_metrics.json"],
        ),
        dict(
            experiment_id="ce_vs_ce_supcon",
            question="Does adding SupCon loss to cross-entropy change embedding separability over CE alone?",
            primary_endpoint="SupCon loss value (Stage 5, verified non-negative by construction) plus downstream clustering/kNN quality on synthetic fixtures.",
            datasets_labels="Synthetic fixtures only (Stage 5).",
            split_lock_ref="mem.governance.split_lock.SplitLock",
            model_config="mem.representation.losses.supcon_loss toggled on/off in the trainer loss term.",
            seed_plan="Fixed seed per arm.",
            comparator="Identical backbone/trainer; loss term differs.",
            compute_budget="CPU smoke only.",
            stopping_rule="Fixed epoch budget.",
            threshold_policy="Not applicable.",
            required_artifacts=["run_manifest.json", "trainer_metrics.json"],
        ),
        dict(
            experiment_id="raw_vs_norm_vs_aug",
            question="How do raw, stain-normalized (Macenko/Reinhard), and augmentation-only preprocessing branches compare for downstream QC pass rate and embedding stability?",
            primary_endpoint="QCResult pass rate (Stage 3 perform_qc) and StainNormalizationResult success rate, per branch.",
            datasets_labels="Synthetic fixtures only (Stage 3/9 — small PIL-generated images).",
            split_lock_ref="Not applicable at preprocessing stage (no train/test split needed for QC-rate comparison).",
            model_config="mem.preprocessing.stain.get_stain_normalizer({'raw','macenko','reinhard','augmentation_only'})",
            seed_plan="Fixed seed for augmentation branch (mem.preprocessing.augmentation.Augmenter).",
            comparator="Same input images, branch swapped only.",
            compute_budget="CPU, negligible (no model forward pass required).",
            stopping_rule="Not applicable (deterministic single pass per branch).",
            threshold_policy="QC critical-flag set (Stage 3 qc.py) decides pass/fail; not re-tuned here.",
            required_artifacts=["preprocessing_qc.csv"],
        ),
        dict(
            experiment_id="gt_crops_vs_detected_crops",
            question="Does end-to-end detector-crop extraction lose rare-cell sensitivity relative to ground-truth-box/direct-cell crops (the contract's named 'detector selection bias' concern)?",
            primary_endpoint="Detection recall and missed-cell count (mem.detection.selection_bias, Stage 4) comparing ground-truth-crop vs detector-crop experiment kinds.",
            datasets_labels="Synthetic/mock detector outputs only (Stage 4 — no real weights, no real images).",
            split_lock_ref="mem.governance.split_lock.SplitLock",
            model_config="mem.detection.backend.MockDetector (real Ultralytics backend requires authorized real weights, not acquired)",
            seed_plan="Fixed seed for mock-detector synthetic box generation.",
            comparator="Same synthetic image set; crop source (GT boxes vs detector output) differs.",
            compute_budget="CPU, mock backend only.",
            stopping_rule="Not applicable (single deterministic pass).",
            threshold_policy="Detector confidence threshold fixed by mock config, not tuned on any held-out set.",
            required_artifacts=["selection_bias_report.json"],
        ),
        dict(
            experiment_id="topology_vs_simple_diversity",
            question="Does the topology-derived Morphological Diversity Index add information beyond simple baselines (cell-type proportions, embedding dispersion, naive clustering)?",
            primary_endpoint="MDI value vs dispersion/clustering-baseline value, both computed on the same synthetic embedding sets (Stage 6).",
            datasets_labels="Synthetic fixtures only (Stage 6 validation battery: single cluster, separated clusters, circle, noisy, unequal sizes).",
            split_lock_ref="Not applicable (unsupervised descriptor comparison, no train/test split).",
            model_config="mem.topology.pipeline.TopologyPipeline vs mem.topology.population baseline dispersion/clustering functions.",
            seed_plan="Fixed seed for synthetic embedding generation.",
            comparator="Same embedding set, descriptor swapped.",
            compute_budget="CPU, small point counts (Stage 6's max_points subsampling budget).",
            stopping_rule="Not applicable (deterministic single pass per descriptor).",
            threshold_policy="Not applicable (no classification threshold in this comparison).",
            required_artifacts=["topology_metrics.csv"],
        ),
        dict(
            experiment_id="deepsvdd_vs_anomaly_baselines",
            question="Does a genuinely trained Deep SVDD outperform the frozen distance/Mahalanobis/kNN/IsolationForest/OneClassSVM baselines on synthetic rare-cell mixtures?",
            primary_endpoint="AUPRC/AUROC/sensitivity-at-fixed-FPR (mem.anomaly.evaluator.AnomalyEvaluator.evaluate, Stage 7) per method, same mixture.",
            datasets_labels="Synthetic mixtures only (Stage 7 MixtureBuilder, locked synthetic splits, explicitly labeled synthetic — never called real patients).",
            split_lock_ref="mem.governance.split_lock.SplitLock (mixture construction requires locked splits per Stage 7).",
            model_config="mem.anomaly.models.{DistanceToCenterDetector,MahalanobisDetector,KNNDistanceDetector,IsolationForestBaseline,OneClassSVMBaseline,AnomalyDetector(DeepSVDD)}",
            seed_plan="Fixed seed for mixture construction (Stage 7 seeded local RNG) and SVDD training init.",
            comparator="Same mixture bags across all methods; method swapped only.",
            compute_budget="CPU smoke only; DeepSVDD trained for a small fixed step budget.",
            stopping_rule="Fixed training-step budget for DeepSVDD (contract: no unbounded sweep required).",
            threshold_policy="Locked on a validation split only (Stage 7 LockedThreshold), never on test.",
            required_artifacts=["anomaly_performance.csv", "anomaly_roc_curve.png"],
        ),
    ]

    for spec in comparisons:
        registry.register(ExperimentEntry(**spec))

    return registry
