import pandas as pd
from pathlib import Path
from typing import List, Dict, Any
from mem.knowledge_graph.builder import PriorKnowledgeGraph

def build_biology_kg(nodes_path: Path, edges_path: Path, output_path: Path):
    """
    Orchestrates the building and export of the Knowledge Graph.
    """
    kg = PriorKnowledgeGraph()
    kg.build_from_csv(nodes_path, edges_path)

    # Export to GraphML for visualization
    kg.export_graphml(output_path)

    return kg
