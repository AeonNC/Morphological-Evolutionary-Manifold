"""Orchestrates building, validating, exporting, and rendering the
morphology-biology prior knowledge graph. No step here requires a
populated graph to succeed; an empty graph is valid and renders/exports
cleanly, so this pipeline never blocks the primary imaging experiments."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from mem.knowledge_graph.builder import BrokenEvidenceEntry, PriorKnowledgeGraph

DISCLAIMER = (
    "Research Use Only. MEM is not validated for clinical diagnosis, treatment "
    "selection, molecular profiling, clonal lineage reconstruction, or clinical "
    "minimal/measurable residual disease reporting."
)


class KnowledgeGraphValidationError(ValueError):
    """Raised by build_biology_kg(..., strict=True) when the built graph
    has broken-evidence or schema problems. Not raised by default —
    callers that only want best-effort construction get the problem list
    back instead of an exception."""


def build_biology_kg(
    nodes_path: Path,
    edges_path: Path,
    output_path: Optional[Path] = None,
    *,
    strict: bool = False,
) -> PriorKnowledgeGraph:
    """Build a graph from curated CSVs, validate it, and optionally export
    GraphML for visualization. Returns the graph; raises
    ``KnowledgeGraphValidationError`` only if ``strict=True`` and problems
    were found (schema failures or broken/missing evidence)."""
    kg = PriorKnowledgeGraph()
    kg.build_from_csv(Path(nodes_path), Path(edges_path))

    problems = kg.validate()
    broken = kg.find_broken_evidence()
    if strict and (problems or broken):
        raise KnowledgeGraphValidationError(
            f"{len(problems)} schema problem(s), {len(broken)} broken-evidence edge(s): "
            f"{problems + [str(b) for b in broken]}"
        )

    if output_path is not None:
        kg.export_graphml(Path(output_path))

    return kg


def render_report(kg: PriorKnowledgeGraph) -> str:
    """Text rendering of a graph, always disclaimer-prefixed. Works for an
    empty graph (zero nodes/edges) without special-casing."""
    return kg.render_text_summary()


def audit_evidence(kg: PriorKnowledgeGraph) -> List[BrokenEvidenceEntry]:
    return kg.find_broken_evidence()
