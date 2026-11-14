"""Typed schema for the MEM evidence-backed morphology-biology knowledge graph.

Contract distinctions enforced here (not just documented in prose):

- Literature association is not causal evidence: ``EdgeType`` has no
  "causes"/"produces" variant, only association/inclusion/support/hypothesis
  relations.
- A genetic entity is not an arbitrary mutation: ``NodeType.MUTATION`` and
  ``NodeType.GENETIC_ENTITY`` are kept as distinct node kinds.
- An image cluster does not inherit every molecular feature of its nearest
  class: any edge from a ``MODEL_CLUSTER`` node to a molecular node
  (``GENETIC_ENTITY``/``GENE``/``MUTATION``/``FUSION``) must be marked
  ``AssociationType.INFERRED`` and must not claim ``is_patient_linked``.
  Both are enforced by validators below, not left to caller discipline.
- No automatic patient-specific mutation output: an edge cannot claim
  ``is_patient_linked=True`` while its source is a ``MODEL_CLUSTER`` — a
  per-cell image cluster is never, by construction, a patient-specific
  molecular finding.
- No fabricated confidence number: ``confidence`` has no numeric default.
  A caller must supply it explicitly, or leave it ``None`` to mean
  "no quantitative confidence assigned" rather than silently claiming
  certainty.
- AI-proposed edges stay unreviewed until a genuine human/source review:
  ``review_status`` can only be ``HUMAN_REVIEWED`` if a ``human_review``
  record is attached, naming a real reviewer (not an AI/model identity)
  and a timestamp — mirroring the governance-gate fix in Stage 1
  (status cannot flip to "approved" by constructing a bare JSON field).

"Research Use Only. MEM is not validated for clinical diagnosis, treatment
selection, molecular profiling, clonal lineage reconstruction, or clinical
minimal/measurable residual disease reporting."
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field, PrivateAttr, field_validator, model_validator

KG_SCHEMA_VERSION = 1
_AI_REVIEWER_MARKERS = ("ai", "model", "claude", "gpt", "llm", "assistant", "auto")


class NodeType(str, Enum):
    DISEASE = "disease"
    SUBTYPE = "subtype"
    GENETIC_ENTITY = "genetic_entity"
    GENE = "gene"
    MUTATION = "mutation"
    FUSION = "fusion"
    PATHWAY = "pathway"
    MORPHOLOGY_ATTRIBUTE = "morphology_attribute"
    MODEL_CLUSTER = "model_cluster"
    TOPOLOGY_SIGNATURE = "topology_signature"
    DATASET = "dataset"
    EVIDENCE_SOURCE = "evidence_source"
    SOURCE = "source"


# Node kinds that represent molecular/genetic claims. An edge from a
# MODEL_CLUSTER (an image-derived cluster, not a molecular measurement)
# into one of these can only ever be an inferred hypothesis, never a
# direct, patient-linked molecular finding.
_MOLECULAR_NODE_TYPES = frozenset(
    {NodeType.GENETIC_ENTITY, NodeType.GENE, NodeType.MUTATION, NodeType.FUSION}
)


class EdgeType(str, Enum):
    """None of these relation types assert causation. A literature
    association recorded here is evidence of a reported association,
    not a causal or mechanistic claim."""

    HAS_SUBTYPE = "has_subtype"
    ASSOCIATED_WITH = "associated_with"
    INCLUDES = "includes"
    PARTICIPATES_IN = "participates_in"
    OBSERVED_IN = "observed_in"
    HYPOTHESIS_LINK = "hypothesis_link"
    SUPPORTS = "supports"


class EvidenceType(str, Enum):
    """What kind of source backs an edge's claim."""

    LITERATURE = "literature"
    PATHWAY_DATABASE = "pathway_database"
    COHORT_SUMMARY = "cohort_summary"
    CURATED_DATASET = "curated_dataset"
    EXPERT_HYPOTHESIS = "expert_hypothesis"


class AssociationType(str, Enum):
    """Whether an edge's relation is directly reported by its source, or
    inferred by a curator/model connecting two separately-reported facts."""

    DIRECT = "direct"
    INFERRED = "inferred"


class ReviewStatus(str, Enum):
    AI_PROPOSED = "ai_proposed"
    HUMAN_REVIEWED = "human_reviewed"
    REJECTED = "rejected"


class HumanReview(BaseModel):
    """A genuine recorded human-reviewer decision. This is the only
    mechanism that can promote an edge's ``review_status`` to
    ``HUMAN_REVIEWED`` — constructing the enum value alone is not enough,
    matching the governance-gate pattern fixed in Stage 1."""

    reviewer_id: str
    reviewed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    decision: str = Field(description="e.g. 'approved', 'needs_more_evidence'")

    @field_validator("reviewer_id")
    @classmethod
    def _reject_ai_named_reviewer(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("human_review.reviewer_id must not be empty")
        lowered = v.lower()
        if any(marker in lowered for marker in _AI_REVIEWER_MARKERS):
            raise ValueError(
                f"human_review.reviewer_id={v!r} looks like an AI/model identity, "
                "not a human reviewer; a human review record must name a real person"
            )
        return v


class Node(BaseModel):
    schema_version: int = KG_SCHEMA_VERSION
    node_id: str
    node_type: NodeType
    label: str
    properties: Dict[str, Any] = Field(default_factory=dict)


class Edge(BaseModel):
    schema_version: int = KG_SCHEMA_VERSION
    source_id: str
    target_id: str
    edge_type: EdgeType

    # Required provenance (contract SCHEMA section).
    evidence_source: str = Field(description="Source identifier, e.g. a database name or citation key")
    evidence_locator: str = Field(
        description="Exact supporting statement or locator (quote, section, row id, DOI#anchor)"
    )
    evidence_type: EvidenceType
    resource_version: str = Field(description="Version of the publication/resource the evidence came from")
    curator: str = Field(description="Who/what entered this edge, e.g. 'manual:jdoe' or 'ai_proposed:stage8_pipeline'")
    review_status: ReviewStatus = ReviewStatus.AI_PROPOSED
    association_type: AssociationType
    uncertainty: str = Field(description="Known limitations/uncertainty of this claim; never empty")

    # Optional / caller-controlled.
    confidence: Optional[float] = Field(
        default=None,
        description="Curator-assigned confidence if any; None means no quantitative confidence was assigned",
    )
    is_patient_linked: bool = False
    citation: Optional[str] = None
    notes: Optional[str] = None
    human_review: Optional[HumanReview] = None

    # Filled in by the builder once node types are known, so validators
    # can enforce the MODEL_CLUSTER-to-molecular-node distinction.
    _source_node_type: Optional[NodeType] = PrivateAttr(default=None)
    _target_node_type: Optional[NodeType] = PrivateAttr(default=None)

    @field_validator("uncertainty")
    @classmethod
    def _uncertainty_not_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError(
                "edge.uncertainty must not be empty; every edge must record its known limitations"
            )
        return v

    @field_validator("confidence")
    @classmethod
    def _confidence_range(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError(f"edge.confidence must be in [0, 1] if set, got {v}")
        return v

    @model_validator(mode="after")
    def _review_status_requires_real_human_review(self) -> "Edge":
        if self.review_status == ReviewStatus.HUMAN_REVIEWED:
            if self.human_review is None:
                raise ValueError(
                    "edge.review_status=human_reviewed requires a human_review record; "
                    "a bare status field cannot promote an edge to reviewed"
                )
            if self.human_review.decision.lower() not in {"approved", "confirmed"}:
                raise ValueError(
                    "edge.review_status=human_reviewed requires human_review.decision to be "
                    f"an approval, got {self.human_review.decision!r}"
                )
        return self

    @model_validator(mode="after")
    def _model_cluster_molecular_edges_must_be_inferred(self) -> "Edge":
        if self._source_node_type == NodeType.MODEL_CLUSTER and (
            self._target_node_type in _MOLECULAR_NODE_TYPES
        ):
            if self.association_type != AssociationType.INFERRED:
                raise ValueError(
                    "an edge from a MODEL_CLUSTER to a molecular node "
                    f"({self._target_node_type}) must have association_type=inferred: "
                    "an image cluster does not inherit the molecular features of its "
                    "nearest class"
                )
            if self.is_patient_linked:
                raise ValueError(
                    "an edge from a MODEL_CLUSTER cannot be is_patient_linked=True: "
                    "a per-image cluster is never, by construction, a patient-specific "
                    "molecular finding (no automatic patient-specific mutation output)"
                )
        return self

    def with_node_types(self, source_type: NodeType, target_type: NodeType) -> "Edge":
        """Return a copy with endpoint node types attached, so the
        MODEL_CLUSTER-to-molecular validator above can run. Called by the
        builder at add_edge() time, when both endpoints are known."""
        clone = self.model_copy()
        clone._source_node_type = source_type
        clone._target_node_type = target_type
        # model_validator(mode="after") does not re-run on model_copy();
        # re-validate explicitly against the now-known endpoint types.
        clone._model_cluster_molecular_edges_must_be_inferred()
        return clone
