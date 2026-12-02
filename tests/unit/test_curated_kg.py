"""The curated Layer 10 graph must validate strictly and never link an image/dataset label to a molecular node."""
from pathlib import Path

import pytest

pytest.importorskip("pandas")
pytest.importorskip("networkx")

from mem.knowledge_graph.pipeline import build_biology_kg  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
NODES, EDGES = ROOT / "configs/knowledge_graph/nodes.csv", ROOT / "configs/knowledge_graph/edges.csv"
MOLECULAR = {"fusion", "mutation", "gene", "genetic_entity"}


def _kg():
    return build_biology_kg(NODES, EDGES, strict=True)


def test_curated_graph_validates_strictly():
    kg = _kg()
    assert kg.graph.number_of_edges() > 0


def test_no_label_or_dataset_node_points_at_a_molecular_node():
    g = _kg().graph
    for s, t, d in g.edges(data=True):
        st, tt = str(g.nodes[s]["node_type"]), str(g.nodes[t]["node_type"])
        if s.startswith(("label:", "dataset:")):
            assert not any(m in tt.lower() for m in MOLECULAR), (s, t)


def test_no_patient_linked_edges_and_unverified_edges_are_inferred():
    g = _kg().graph
    for s, t, d in g.edges(data=True):
        assert str(d.get("is_patient_linked")) in ("False", "false", "0") or d.get("is_patient_linked") is False
        if (d.get("citation") or "") == "UNKNOWN":
            assert "inferred" in str(d.get("association_type")).lower()
