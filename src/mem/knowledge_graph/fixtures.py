"""An explicitly fictional fixture graph for tests and demonstrations.

Every entity name below is invented and could not be mistaken for a real
biomedical claim (no real gene/disease/pathway names are used anywhere in
this module). This is the only knowledge graph content this project ships
with test coverage against — real biomedical content requires a genuine,
versioned, access-checked external resource, which this module explicitly
does not provide or simulate.
"""
from __future__ import annotations

from mem.knowledge_graph.builder import PriorKnowledgeGraph
from mem.knowledge_graph.schema import (
    AssociationType,
    Edge,
    EdgeType,
    EvidenceType,
    HumanReview,
    Node,
    NodeType,
    ReviewStatus,
)


def build_fictional_fixture_graph() -> PriorKnowledgeGraph:
    """A small, fully fictional graph covering every required node/edge
    shape: a disease, a fictional genetic entity, a fictional gene, a
    fictional pathway, a morphology attribute, a model cluster, a dataset,
    and a source node — plus one AI-proposed and one human-reviewed edge."""
    kg = PriorKnowledgeGraph()

    kg.add_node(Node(node_id="disease:zeta", node_type=NodeType.DISEASE, label="Fictional Disease Zeta"))
    kg.add_node(
        Node(node_id="genetic_entity:xq1", node_type=NodeType.GENETIC_ENTITY, label="Fictional Genetic Entity XQ1")
    )
    kg.add_node(Node(node_id="gene:fab9", node_type=NodeType.GENE, label="Fictional Gene FAB9"))
    kg.add_node(Node(node_id="pathway:omega7", node_type=NodeType.PATHWAY, label="Fictional Pathway Omega-7"))
    kg.add_node(
        Node(
            node_id="morph_attr:nuc_irregular",
            node_type=NodeType.MORPHOLOGY_ATTRIBUTE,
            label="Fictional morphology attribute: irregular nuclear contour",
        )
    )
    kg.add_node(Node(node_id="cluster:c7", node_type=NodeType.MODEL_CLUSTER, label="Model cluster C7 (synthetic run)"))
    kg.add_node(Node(node_id="dataset:synth_v1", node_type=NodeType.DATASET, label="Synthetic fixture dataset v1"))
    kg.add_node(Node(node_id="source:fictional_journal", node_type=NodeType.SOURCE, label="Fictional Journal of Imaginary Hematology"))

    # Disease -> genetic entity, literature-backed, AI-proposed (default).
    kg.add_edge(
        Edge(
            source_id="disease:zeta",
            target_id="genetic_entity:xq1",
            edge_type=EdgeType.ASSOCIATED_WITH,
            evidence_source="source:fictional_journal",
            evidence_locator="Fictional Journal of Imaginary Hematology, Vol. 0, 'XQ1 is associated with Zeta in a fictional cohort of 12 invented patients.'",
            evidence_type=EvidenceType.LITERATURE,
            resource_version="fictional-v1",
            curator="ai_proposed:fixture_builder",
            association_type=AssociationType.DIRECT,
            uncertainty="Fictional single-cohort finding; not independently replicated even within this fiction.",
            confidence=0.4,
            is_patient_linked=False,
        )
    )

    # Genetic entity -> gene, human-reviewed.
    kg.add_edge(
        Edge(
            source_id="genetic_entity:xq1",
            target_id="gene:fab9",
            edge_type=EdgeType.INCLUDES,
            evidence_source="source:fictional_journal",
            evidence_locator="Fictional Journal of Imaginary Hematology, Vol. 1, Table 2 (fictional gene panel).",
            evidence_type=EvidenceType.CURATED_DATASET,
            resource_version="fictional-v1",
            curator="manual:fixture_reviewer",
            association_type=AssociationType.DIRECT,
            uncertainty="None noted in this fictional source.",
            confidence=0.9,
            review_status=ReviewStatus.HUMAN_REVIEWED,
            human_review=HumanReview(reviewer_id="fixture_reviewer_jane_doe", decision="approved"),
        )
    )

    # Gene -> pathway participation.
    kg.add_edge(
        Edge(
            source_id="gene:fab9",
            target_id="pathway:omega7",
            edge_type=EdgeType.PARTICIPATES_IN,
            evidence_source="source:fictional_journal",
            evidence_locator="Fictional Journal of Imaginary Hematology, Vol. 1, Fig. 4 (fictional pathway diagram).",
            evidence_type=EvidenceType.PATHWAY_DATABASE,
            resource_version="fictional-pathwaydb-v2",
            curator="manual:fixture_reviewer",
            association_type=AssociationType.DIRECT,
            uncertainty="Fictional pathway membership, illustrative only.",
            confidence=None,
        )
    )

    # Model cluster -> genetic entity: must be INFERRED, never patient-linked.
    kg.add_edge(
        Edge(
            source_id="cluster:c7",
            target_id="genetic_entity:xq1",
            edge_type=EdgeType.HYPOTHESIS_LINK,
            evidence_source="dataset:synth_v1",
            evidence_locator="Synthetic run manifest cluster_c7_summary.json (invented numbers, no real data)",
            evidence_type=EvidenceType.EXPERT_HYPOTHESIS,
            resource_version="fixture-run-1",
            curator="ai_proposed:topology_pipeline",
            association_type=AssociationType.INFERRED,
            uncertainty=(
                "Hypothesis only: morphological cluster membership does not establish "
                "a molecular finding for any specific patient or cell."
            ),
            confidence=None,
            is_patient_linked=False,
        )
    )

    # Model cluster -> morphology attribute (not molecular, no restriction).
    kg.add_edge(
        Edge(
            source_id="cluster:c7",
            target_id="morph_attr:nuc_irregular",
            edge_type=EdgeType.OBSERVED_IN,
            evidence_source="dataset:synth_v1",
            evidence_locator="Synthetic QC summary for cluster C7 (fixture data)",
            evidence_type=EvidenceType.CURATED_DATASET,
            resource_version="fixture-run-1",
            curator="ai_proposed:topology_pipeline",
            association_type=AssociationType.DIRECT,
            uncertainty="Descriptive observation on synthetic fixture data only.",
            confidence=1.0,
        )
    )

    return kg
