"""Builds and manages the MEM morphology-biology prior knowledge graph.

The knowledge graph is optional context, never a validation step: nothing
in the imaging pipeline (detection, preprocessing, representation learning,
topology, anomaly detection) depends on this module, and an empty or
partial graph must work exactly like a populated one for every method
below. A knowledge graph does not by itself constitute cross-modal
validation of any morphology-derived finding.

"Research Use Only. MEM is not validated for clinical diagnosis, treatment
selection, molecular profiling, clonal lineage reconstruction, or clinical
minimal/measurable residual disease reporting."
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import networkx as nx
import pandas as pd

from mem.governance.schema_versioning import UnknownSchemaVersionError, check_schema_version
from mem.knowledge_graph.schema import (
    KG_SCHEMA_VERSION,
    AssociationType,
    Edge,
    EdgeType,
    EvidenceType,
    HumanReview,
    Node,
    NodeType,
    ReviewStatus,
)

DISCLAIMER = (
    "Research Use Only. MEM is not validated for clinical diagnosis, treatment "
    "selection, molecular profiling, clonal lineage reconstruction, or clinical "
    "minimal/measurable residual disease reporting. Literature association is "
    "not causal evidence. An image cluster does not inherit the molecular "
    "features of its nearest biological class."
)

_KG_SUPPORTED_SCHEMA_VERSIONS = (KG_SCHEMA_VERSION,)


class UnknownNodeError(ValueError):
    """Raised when an edge references a source/target node id that was
    never added to the graph — missing provenance, not silently ignored."""


@dataclass(frozen=True)
class BrokenEvidenceEntry:
    source_id: str
    target_id: str
    reason: str


class PriorKnowledgeGraph:
    """Evidence-backed container for the cohort-level morphology-biology
    prior graph. Every edge keeps full provenance (see ``schema.Edge``);
    this class only validates referential integrity and (de)serializes."""

    def __init__(self) -> None:
        self.graph = nx.DiGraph()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def add_node(self, node: Node) -> None:
        self.graph.add_node(node.node_id, **node.model_dump())

    def add_edge(self, edge: Edge) -> None:
        """Add an edge, validating that both endpoints already exist and
        re-running the endpoint-type-dependent validators (e.g. the
        MODEL_CLUSTER-to-molecular-node inferred-only rule) now that the
        real node types are known."""
        if edge.source_id not in self.graph.nodes:
            raise UnknownNodeError(
                f"edge source_id={edge.source_id!r} is not a node in this graph; "
                "add the node before adding edges that reference it"
            )
        if edge.target_id not in self.graph.nodes:
            raise UnknownNodeError(
                f"edge target_id={edge.target_id!r} is not a node in this graph; "
                "add the node before adding edges that reference it"
            )
        source_type = NodeType(self.graph.nodes[edge.source_id]["node_type"])
        target_type = NodeType(self.graph.nodes[edge.target_id]["node_type"])
        validated_edge = edge.with_node_types(source_type, target_type)
        self.graph.add_edge(
            validated_edge.source_id,
            validated_edge.target_id,
            **validated_edge.model_dump(exclude={"source_id", "target_id"}),
        )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def validate(self) -> List[str]:
        """Re-validate every node and edge currently in the graph.
        Returns a list of human-readable problems (empty if the graph is
        internally consistent). Never raises — callers decide what to do
        with a non-empty result; an empty/partial graph with zero problems
        (e.g. zero nodes) is valid by construction."""
        problems: List[str] = []
        for node_id, data in self.graph.nodes(data=True):
            try:
                Node(**data)
            except Exception as exc:  # noqa: BLE001 - surfaced as a problem string
                problems.append(f"node {node_id!r} failed schema validation: {exc}")
        for u, v, data in self.graph.edges(data=True):
            try:
                edge_data = dict(data)
                edge_data["source_id"] = u
                edge_data["target_id"] = v
                Edge(**edge_data)
            except Exception as exc:  # noqa: BLE001
                problems.append(f"edge {u!r}->{v!r} failed schema validation: {exc}")
        return problems

    def find_broken_evidence(self) -> List[BrokenEvidenceEntry]:
        """Flag edges with missing/empty evidence fields or dangling
        endpoints. Schema validation already rejects an empty
        ``evidence_locator``/``uncertainty`` at construction time; this
        method also catches a graph that was mutated directly (e.g. via
        ``networkx`` APIs) or loaded from a legacy file bypassing ``Edge``."""
        broken: List[BrokenEvidenceEntry] = []
        node_ids = set(self.graph.nodes)
        for u, v, data in self.graph.edges(data=True):
            if u not in node_ids or v not in node_ids:
                broken.append(BrokenEvidenceEntry(u, v, "dangling node reference"))
                continue
            for field in ("evidence_source", "evidence_locator", "evidence_type", "uncertainty"):
                if not data.get(field):
                    broken.append(BrokenEvidenceEntry(u, v, f"missing/empty {field}"))
        return broken

    # ------------------------------------------------------------------
    # Evidence lookup
    # ------------------------------------------------------------------
    def get_edge_evidence(self, source_id: str, target_id: str) -> Dict[str, Any]:
        if not self.graph.has_edge(source_id, target_id):
            raise UnknownNodeError(f"no edge {source_id!r}->{target_id!r} in this graph")
        return dict(self.graph.edges[source_id, target_id])

    def get_hypotheses(self, cluster_id: str) -> List[Dict[str, Any]]:
        """Biological entities linked to a specific model cluster, each
        tagged with its full review state so a caller cannot mistake an
        AI-proposed hypothesis for a confirmed, human-reviewed finding."""
        links: List[Dict[str, Any]] = []
        if cluster_id not in self.graph.nodes:
            return links
        for _, v, d in self.graph.out_edges(cluster_id, data=True):
            links.append(
                {
                    "target": v,
                    "edge_type": d.get("edge_type"),
                    "evidence_source": d.get("evidence_source"),
                    "evidence_locator": d.get("evidence_locator"),
                    "association_type": d.get("association_type"),
                    "review_status": d.get("review_status"),
                    "confidence": d.get("confidence"),
                    "uncertainty": d.get("uncertainty"),
                }
            )
        return links

    # ------------------------------------------------------------------
    # Import / export
    # ------------------------------------------------------------------
    def build_from_csv(self, nodes_csv: Path, edges_csv: Path) -> None:
        nodes_df = pd.read_csv(nodes_csv, keep_default_na=False)
        for _, row in nodes_df.iterrows():
            props = {k: v for k, v in row.to_dict().items() if k not in {"node_id", "node_type", "label"}}
            self.add_node(
                Node(node_id=row["node_id"], node_type=NodeType(row["node_type"]), label=row["label"], properties=props)
            )

        edges_df = pd.read_csv(edges_csv, keep_default_na=False)
        for _, row in edges_df.iterrows():
            row_dict = row.to_dict()
            human_review = None
            if row_dict.get("review_status") == ReviewStatus.HUMAN_REVIEWED.value:
                human_review = HumanReview(
                    reviewer_id=row_dict["reviewer_id"],
                    decision=row_dict.get("review_decision", "approved"),
                )
            confidence_raw = row_dict.get("confidence", "")
            self.add_edge(
                Edge(
                    source_id=row_dict["source_id"],
                    target_id=row_dict["target_id"],
                    edge_type=EdgeType(row_dict["edge_type"]),
                    evidence_source=row_dict["evidence_source"],
                    evidence_locator=row_dict["evidence_locator"],
                    evidence_type=EvidenceType(row_dict["evidence_type"]),
                    resource_version=str(row_dict["resource_version"]),
                    curator=row_dict["curator"],
                    review_status=ReviewStatus(row_dict.get("review_status", ReviewStatus.AI_PROPOSED.value)),
                    association_type=AssociationType(row_dict["association_type"]),
                    uncertainty=row_dict["uncertainty"],
                    confidence=float(confidence_raw) if confidence_raw not in ("", None) else None,
                    is_patient_linked=_parse_bool(row_dict.get("is_patient_linked", False)),
                    citation=row_dict.get("citation") or None,
                    notes=row_dict.get("notes") or None,
                    human_review=human_review,
                )
            )

    def to_csv(self, nodes_csv: Path, edges_csv: Path) -> None:
        node_rows = []
        for node_id, data in self.graph.nodes(data=True):
            row = {"node_id": node_id, "node_type": data["node_type"], "label": data["label"]}
            row.update(data.get("properties", {}) or {})
            node_rows.append(row)
        pd.DataFrame(node_rows).to_csv(nodes_csv, index=False)

        edge_rows = []
        for u, v, data in self.graph.edges(data=True):
            human_review = data.get("human_review") or {}
            edge_rows.append(
                {
                    "source_id": u,
                    "target_id": v,
                    "edge_type": _enum_value(data.get("edge_type")),
                    "evidence_source": data.get("evidence_source"),
                    "evidence_locator": data.get("evidence_locator"),
                    "evidence_type": _enum_value(data.get("evidence_type")),
                    "resource_version": data.get("resource_version"),
                    "curator": data.get("curator"),
                    "review_status": _enum_value(data.get("review_status")),
                    "association_type": _enum_value(data.get("association_type")),
                    "uncertainty": data.get("uncertainty"),
                    "confidence": data.get("confidence"),
                    "is_patient_linked": data.get("is_patient_linked", False),
                    "citation": data.get("citation"),
                    "notes": data.get("notes"),
                    "reviewer_id": human_review.get("reviewer_id") if human_review else None,
                    "review_decision": human_review.get("decision") if human_review else None,
                }
            )
        pd.DataFrame(edge_rows).to_csv(edges_csv, index=False)

    def to_json(self, path: Path) -> None:
        nodes = [dict(data, node_id=node_id) for node_id, data in self.graph.nodes(data=True)]
        edges = []
        for u, v, data in self.graph.edges(data=True):
            edge_dict = dict(data)
            edge_dict["source_id"] = u
            edge_dict["target_id"] = v
            edges.append(_jsonable(edge_dict))
        payload = {
            "schema_version": KG_SCHEMA_VERSION,
            "nodes": [_jsonable(n) for n in nodes],
            "edges": edges,
        }
        Path(path).write_text(json.dumps(payload, indent=2, default=str))

    @classmethod
    def from_json(cls, path: Path) -> "PriorKnowledgeGraph":
        payload = json.loads(Path(path).read_text())
        check_schema_version(
            payload, schema_name="PriorKnowledgeGraph", supported_versions=_KG_SUPPORTED_SCHEMA_VERSIONS
        )
        kg = cls()
        for n in payload["nodes"]:
            node_id = n.pop("node_id")
            kg.add_node(Node(node_id=node_id, **n))
        for e in payload["edges"]:
            human_review = e.pop("human_review", None)
            kg.add_edge(Edge(human_review=HumanReview(**human_review) if human_review else None, **e))
        return kg

    def export_graphml(self, path: Path) -> None:
        # GraphML cannot hold Python None/complex values or nested dicts;
        # stringify anything that isn't already a primitive before writing.
        export_graph = nx.DiGraph()
        for node_id, data in self.graph.nodes(data=True):
            export_graph.add_node(node_id, **_graphml_safe(data))
        for u, v, data in self.graph.edges(data=True):
            export_graph.add_edge(u, v, **_graphml_safe(data))
        nx.write_graphml(export_graph, path)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def render_text_summary(self) -> str:
        """Plain-text summary, always prefixed with the research-use
        disclaimer. No image-rendering dependency is required, so this
        works even where plotting libraries are unavailable."""
        lines = [DISCLAIMER, ""]
        lines.append(f"Nodes: {self.graph.number_of_nodes()}, Edges: {self.graph.number_of_edges()}")
        broken = self.find_broken_evidence()
        lines.append(f"Broken/missing-evidence edges: {len(broken)}")
        unreviewed = sum(
            1 for _, _, d in self.graph.edges(data=True) if d.get("review_status") != ReviewStatus.HUMAN_REVIEWED.value
        )
        lines.append(f"AI-proposed / not-yet-human-reviewed edges: {unreviewed}")
        for node_id, data in self.graph.nodes(data=True):
            lines.append(f"  [{data.get('node_type')}] {node_id}: {data.get('label')}")
        for u, v, data in self.graph.edges(data=True):
            lines.append(
                f"  ({u}) --[{_enum_value(data.get('edge_type'))}, "
                f"{_enum_value(data.get('review_status'))}]--> ({v})"
            )
        return "\n".join(lines)


def _parse_bool(value: Any) -> bool:
    """Robust bool parsing for CSV-sourced string values. ``bool('False')``
    is ``True`` in plain Python — this exists specifically to avoid that
    footgun for a field (``is_patient_linked``) where getting it wrong is
    a real-world-impact bug, not a cosmetic one."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _enum_value(value: Any) -> Any:
    return value.value if hasattr(value, "value") else value


def _jsonable(data: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in data.items():
        if hasattr(v, "value"):
            out[k] = v.value
        elif hasattr(v, "isoformat"):
            out[k] = v.isoformat()
        else:
            out[k] = v
    return out


def _graphml_safe(data: Dict[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in data.items():
        if v is None:
            continue
        if isinstance(v, dict):
            out[k] = json.dumps(_jsonable(v))
        elif hasattr(v, "value"):
            out[k] = v.value
        elif hasattr(v, "isoformat"):
            out[k] = v.isoformat()
        elif isinstance(v, (str, int, float, bool)):
            out[k] = v
        else:
            out[k] = str(v)
    return out
