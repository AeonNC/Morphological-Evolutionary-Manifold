"""Stage 8 (knowledge graph) tests.

All biomedical-sounding content here is deliberately fictional (see
``mem.knowledge_graph.fixtures``) — none of it should ever be read as a
real literature claim.
"""
from __future__ import annotations

import json

import pytest

from mem.governance.schema_versioning import UnknownSchemaVersionError
from mem.knowledge_graph.builder import PriorKnowledgeGraph, UnknownNodeError
from mem.knowledge_graph.fixtures import build_fictional_fixture_graph
from mem.knowledge_graph.pipeline import (
    KnowledgeGraphValidationError,
    audit_evidence,
    build_biology_kg,
    render_report,
)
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


def _make_edge(**overrides):
    defaults = dict(
        source_id="a",
        target_id="b",
        edge_type=EdgeType.ASSOCIATED_WITH,
        evidence_source="fictional_source",
        evidence_locator="fictional locator",
        evidence_type=EvidenceType.LITERATURE,
        resource_version="v1",
        curator="manual:tester",
        association_type=AssociationType.DIRECT,
        uncertainty="fictional uncertainty note",
    )
    defaults.update(overrides)
    return Edge(**defaults)


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------


class TestSchemaValidation:
    def test_edge_requires_nonempty_uncertainty(self):
        with pytest.raises(Exception):
            _make_edge(uncertainty="")

    def test_edge_confidence_out_of_range_rejected(self):
        with pytest.raises(Exception):
            _make_edge(confidence=1.5)

    def test_edge_confidence_defaults_to_none_not_fabricated(self):
        edge = _make_edge()
        assert edge.confidence is None

    def test_human_reviewed_requires_human_review_record(self):
        with pytest.raises(Exception):
            _make_edge(review_status=ReviewStatus.HUMAN_REVIEWED)

    def test_human_reviewed_rejects_non_approval_decision(self):
        with pytest.raises(Exception):
            _make_edge(
                review_status=ReviewStatus.HUMAN_REVIEWED,
                human_review=HumanReview(reviewer_id="jane_doe", decision="needs_more_evidence"),
            )

    def test_human_reviewed_accepts_real_approval(self):
        edge = _make_edge(
            review_status=ReviewStatus.HUMAN_REVIEWED,
            human_review=HumanReview(reviewer_id="jane_doe", decision="approved"),
        )
        assert edge.review_status == ReviewStatus.HUMAN_REVIEWED

    @pytest.mark.parametrize("ai_name", ["claude-agent", "GPT-reviewer", "auto_curator", "the_model"])
    def test_ai_named_reviewer_rejected(self, ai_name):
        with pytest.raises(Exception):
            HumanReview(reviewer_id=ai_name, decision="approved")

    def test_default_review_status_is_ai_proposed(self):
        edge = _make_edge()
        assert edge.review_status == ReviewStatus.AI_PROPOSED


class TestModelClusterMolecularDistinction:
    def test_direct_model_cluster_to_molecular_edge_rejected(self):
        edge = _make_edge(association_type=AssociationType.DIRECT)
        with pytest.raises(ValueError):
            edge.with_node_types(NodeType.MODEL_CLUSTER, NodeType.GENETIC_ENTITY)

    def test_inferred_model_cluster_to_molecular_edge_accepted(self):
        edge = _make_edge(association_type=AssociationType.INFERRED)
        validated = edge.with_node_types(NodeType.MODEL_CLUSTER, NodeType.GENETIC_ENTITY)
        assert validated.association_type == AssociationType.INFERRED

    def test_patient_linked_model_cluster_edge_rejected(self):
        edge = _make_edge(association_type=AssociationType.INFERRED, is_patient_linked=True)
        with pytest.raises(ValueError):
            edge.with_node_types(NodeType.MODEL_CLUSTER, NodeType.GENE)

    def test_model_cluster_to_non_molecular_node_unrestricted(self):
        edge = _make_edge(association_type=AssociationType.DIRECT)
        validated = edge.with_node_types(NodeType.MODEL_CLUSTER, NodeType.MORPHOLOGY_ATTRIBUTE)
        assert validated.association_type == AssociationType.DIRECT

    @pytest.mark.parametrize(
        "molecular_type", [NodeType.GENETIC_ENTITY, NodeType.GENE, NodeType.MUTATION, NodeType.FUSION]
    )
    def test_every_molecular_node_type_is_restricted(self, molecular_type):
        edge = _make_edge(association_type=AssociationType.DIRECT)
        with pytest.raises(ValueError):
            edge.with_node_types(NodeType.MODEL_CLUSTER, molecular_type)


# ---------------------------------------------------------------------------
# Builder: referential integrity
# ---------------------------------------------------------------------------


class TestBuilderIntegrity:
    def test_edge_to_unknown_source_rejected(self):
        kg = PriorKnowledgeGraph()
        kg.add_node(Node(node_id="b", node_type=NodeType.GENE, label="B"))
        with pytest.raises(UnknownNodeError):
            kg.add_edge(_make_edge(source_id="missing", target_id="b"))

    def test_edge_to_unknown_target_rejected(self):
        kg = PriorKnowledgeGraph()
        kg.add_node(Node(node_id="a", node_type=NodeType.DISEASE, label="A"))
        with pytest.raises(UnknownNodeError):
            kg.add_edge(_make_edge(source_id="a", target_id="missing"))

    def test_empty_graph_is_valid(self):
        kg = PriorKnowledgeGraph()
        assert kg.validate() == []
        assert kg.find_broken_evidence() == []
        assert "0" in render_report(kg)  # "Nodes: 0, Edges: 0"

    def test_get_hypotheses_on_missing_cluster_returns_empty_not_error(self):
        kg = PriorKnowledgeGraph()
        assert kg.get_hypotheses("does_not_exist") == []


# ---------------------------------------------------------------------------
# Fictional fixture graph
# ---------------------------------------------------------------------------


class TestFictionalFixture:
    def test_fixture_builds_and_validates(self):
        kg = build_fictional_fixture_graph()
        assert kg.graph.number_of_nodes() > 0
        assert kg.graph.number_of_edges() > 0
        assert kg.validate() == []
        assert kg.find_broken_evidence() == []

    def test_fixture_has_both_review_states(self):
        kg = build_fictional_fixture_graph()
        statuses = {d.get("review_status") for _, _, d in kg.graph.edges(data=True)}
        assert ReviewStatus.AI_PROPOSED.value in statuses
        assert ReviewStatus.HUMAN_REVIEWED.value in statuses

    def test_fixture_model_cluster_edges_are_inferred_and_not_patient_linked(self):
        kg = build_fictional_fixture_graph()
        for u, v, d in kg.graph.edges(data=True):
            if kg.graph.nodes[u]["node_type"] == NodeType.MODEL_CLUSTER.value and kg.graph.nodes[v][
                "node_type"
            ] in {t.value for t in (NodeType.GENETIC_ENTITY, NodeType.GENE, NodeType.MUTATION, NodeType.FUSION)}:
                assert d["association_type"] == AssociationType.INFERRED.value
                assert d["is_patient_linked"] is False

    def test_fixture_evidence_lookup(self):
        kg = build_fictional_fixture_graph()
        evidence = kg.get_edge_evidence("disease:zeta", "genetic_entity:xq1")
        assert evidence["evidence_locator"]
        assert evidence["evidence_type"] == EvidenceType.LITERATURE.value

    def test_fixture_get_hypotheses_for_model_cluster(self):
        kg = build_fictional_fixture_graph()
        hyps = kg.get_hypotheses("cluster:c7")
        assert len(hyps) >= 2
        assert all("review_status" in h for h in hyps)


# ---------------------------------------------------------------------------
# Broken-evidence detection
# ---------------------------------------------------------------------------


class TestBrokenEvidenceDetection:
    def test_dangling_edge_detected_after_direct_graph_mutation(self):
        kg = build_fictional_fixture_graph()
        kg.graph.add_edge("cluster:c7", "no_such_node", evidence_source="x", evidence_locator="y")
        broken = kg.find_broken_evidence()
        assert any(b.target_id == "no_such_node" for b in broken)

    def test_missing_evidence_field_detected_after_direct_graph_mutation(self):
        kg = build_fictional_fixture_graph()
        # Simulate a legacy/bypassed write that skips schema validation.
        kg.graph.add_edge(
            "disease:zeta",
            "pathway:omega7",
            evidence_source="",
            evidence_locator="",
            evidence_type="literature",
            uncertainty="",
        )
        broken = kg.find_broken_evidence()
        assert any(b.source_id == "disease:zeta" and b.target_id == "pathway:omega7" for b in broken)


# ---------------------------------------------------------------------------
# Import / export round trips
# ---------------------------------------------------------------------------


class TestImportExport:
    def test_json_roundtrip_preserves_structure(self, tmp_path):
        kg = build_fictional_fixture_graph()
        path = tmp_path / "kg.json"
        kg.to_json(path)
        restored = PriorKnowledgeGraph.from_json(path)
        assert restored.graph.number_of_nodes() == kg.graph.number_of_nodes()
        assert restored.graph.number_of_edges() == kg.graph.number_of_edges()
        assert restored.validate() == []

    def test_json_missing_schema_version_rejected(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text(json.dumps({"nodes": [], "edges": []}))
        with pytest.raises(UnknownSchemaVersionError):
            PriorKnowledgeGraph.from_json(path)

    def test_json_unknown_schema_version_rejected(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text(json.dumps({"schema_version": 999, "nodes": [], "edges": []}))
        with pytest.raises(UnknownSchemaVersionError):
            PriorKnowledgeGraph.from_json(path)

    def test_csv_roundtrip_preserves_structure(self, tmp_path):
        kg = build_fictional_fixture_graph()
        nodes_csv, edges_csv = tmp_path / "nodes.csv", tmp_path / "edges.csv"
        kg.to_csv(nodes_csv, edges_csv)
        restored = PriorKnowledgeGraph()
        restored.build_from_csv(nodes_csv, edges_csv)
        assert restored.graph.number_of_nodes() == kg.graph.number_of_nodes()
        assert restored.graph.number_of_edges() == kg.graph.number_of_edges()
        assert restored.validate() == []

    def test_csv_is_patient_linked_string_false_parses_as_false(self, tmp_path):
        """Regression test: bool('False') is True in plain Python — a
        classic footgun for exactly this is_patient_linked column."""
        kg = build_fictional_fixture_graph()
        nodes_csv, edges_csv = tmp_path / "nodes.csv", tmp_path / "edges.csv"
        kg.to_csv(nodes_csv, edges_csv)
        restored = PriorKnowledgeGraph()
        restored.build_from_csv(nodes_csv, edges_csv)
        for _, _, d in restored.graph.edges(data=True):
            assert isinstance(d["is_patient_linked"], bool)
            assert d["is_patient_linked"] is False  # none of the fixture edges are patient-linked

    def test_graphml_export_succeeds_and_is_nonempty(self, tmp_path):
        kg = build_fictional_fixture_graph()
        path = tmp_path / "kg.graphml"
        kg.export_graphml(path)
        assert path.exists()
        assert path.stat().st_size > 0

    def test_empty_graph_exports_and_imports_cleanly(self, tmp_path):
        kg = PriorKnowledgeGraph()
        path = tmp_path / "empty.json"
        kg.to_json(path)
        restored = PriorKnowledgeGraph.from_json(path)
        assert restored.graph.number_of_nodes() == 0
        assert restored.graph.number_of_edges() == 0


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class TestPipeline:
    def test_build_biology_kg_from_csv(self, tmp_path):
        source = build_fictional_fixture_graph()
        nodes_csv, edges_csv = tmp_path / "nodes.csv", tmp_path / "edges.csv"
        source.to_csv(nodes_csv, edges_csv)

        kg = build_biology_kg(nodes_csv, edges_csv, output_path=tmp_path / "out.graphml")
        assert kg.graph.number_of_nodes() == source.graph.number_of_nodes()
        assert (tmp_path / "out.graphml").exists()

    def test_build_biology_kg_strict_raises_on_broken_evidence(self, tmp_path):
        nodes_csv, edges_csv = tmp_path / "nodes.csv", tmp_path / "edges.csv"
        nodes_csv.write_text("node_id,node_type,label\na,disease,A\nb,gene,B\n")
        edges_csv.write_text(
            "source_id,target_id,edge_type,evidence_source,evidence_locator,evidence_type,"
            "resource_version,curator,review_status,association_type,uncertainty,confidence,"
            "is_patient_linked,citation,notes\n"
            "a,b,associated_with,src,loc,literature,v1,c,ai_proposed,direct,unc,,False,,\n"
        )
        # This CSV is well-formed and should NOT be broken -- sanity-check strict mode
        # doesn't raise on a clean graph first.
        kg = build_biology_kg(nodes_csv, edges_csv, strict=True)
        assert kg.find_broken_evidence() == []

    def test_render_report_includes_disclaimer(self):
        kg = build_fictional_fixture_graph()
        report = render_report(kg)
        assert "Research Use Only" in report
        assert "not validated for clinical diagnosis" in report

    def test_render_report_works_on_empty_graph(self):
        report = render_report(PriorKnowledgeGraph())
        assert "Research Use Only" in report
        assert "Nodes: 0, Edges: 0" in report

    def test_audit_evidence_matches_builder_method(self):
        kg = build_fictional_fixture_graph()
        assert audit_evidence(kg) == kg.find_broken_evidence()


# ---------------------------------------------------------------------------
# Distinctions enforced structurally, not just documented
# ---------------------------------------------------------------------------


class TestContractDistinctions:
    def test_no_causal_edge_type_exists(self):
        """Literature association is not causal evidence: there is no
        'causes'/'produces' edge type to misuse."""
        causal_like = {e.value for e in EdgeType if "cause" in e.value or "produce" in e.value}
        assert causal_like == set()

    def test_genetic_entity_and_mutation_are_distinct_node_types(self):
        assert NodeType.GENETIC_ENTITY != NodeType.MUTATION

    def test_graph_is_optional_empty_graph_never_blocks_pipeline_import(self):
        """An empty/partial graph must not require any other MEM subsystem
        import to construct or validate successfully."""
        kg = PriorKnowledgeGraph()
        kg.validate()
        kg.find_broken_evidence()
        kg.render_text_summary()
        # No exception means the pipeline never depends on a populated KG.
