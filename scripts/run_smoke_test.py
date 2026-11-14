import numpy as np
import pandas as pd
import json
import os
import torch
from pathlib import Path
from PIL import Image

# --- SYNTHETIC FIXTURES SETUP ---
def setup_synthetic_data():
    print("🛠️ Setting up synthetic fixtures...")
    raw_dir = Path("data/raw/synthetic_leukemia")
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Create 5 synthetic 'blood smear' images
    for i in range(5):
        img = np.random.randint(0, 256, (512, 512, 3), dtype=np.uint8)
        Image.fromarray(img).save(raw_dir / f"cell_{i}.jpg")

    # Create SOURCE_METADATA.json
    metadata = {
        "dataset_name": "synthetic_leukemia",
        "dataset_version": "1.0",
        "official_source_url": "http://example.org/synthetic",
        "source_verification_status": "verified",
        "download_date": "2026-09-29",
        "license": "MIT",
        "access_requirements": "none",
        "redistribution_terms": "free",
        "citation_requirement": "none",
        "expected_image_count": 5,
        "observed_image_count": 5,
        "metadata_availability": "full",
        "source_integrity_hash": "mock_hash",
        "known_limitations": "synthetic",
        "intended_MEM_use": "smoke_test",
        "prohibited_MEM_use": "clinical_use",
        "reviewer": "Claude",
        "approval_status": "approved"
    }
    with open(raw_dir / "SOURCE_METADATA.json", 'w') as f:
        json.dump(metadata, f)

    # Create a simple master manifest
    manifest_data = {
        "record_id": [f"rec_{i}" for i in range(5)],
        "dataset_name": ["synthetic_leukemia"] * 5,
        "image_path": [str(raw_dir / f"cell_{i}.jpg") for i in range(5)],
        "patient_id": ["p1", "p1", "p2", "p2", "p3"],
        "subject_id": ["s1", "s1", "s2", "s2", "s3"],
        "split": ["train", "train", "val", "val", "test"],
        "disease_label": ["normal", "normal", "aml", "aml", "normal"]
    }
    df = pd.DataFrame(manifest_data)
    df.to_parquet(Path("data/manifests/master_manifest.parquet"))
    print("✅ Synthetic data ready.")

# --- PIPELINE EXECUTION ---
from mem.data.governance.provenance import validate_source_metadata
from mem.data.privacy.scanner import scan_file_for_phi, scan_filename_for_phi
from mem.preprocessing.pipeline import PreprocessingPipeline
from mem.detection.backend import DetectorConfig, create_detector
from mem.detection.patch_extraction import PatchConfig, PatchExtractor
from mem.topology.analyzer import TopologyAnalyzer
from mem.topology.metrics import compute_persistence_entropy, compute_mcds
from mem.anomaly.models import DeepSVDD, SVDDTrainer
from mem.knowledge_graph.builder import PriorKnowledgeGraph, Node, Edge, NodeType, EdgeType
from mem.reporting.reproducibility import RunManifest

def run_full_pipeline():
    print("\n🚀 STARTING MEM FULL PIPELINE SMOKE TEST\n" + "="*40)

    # 1. Governance Gate
    print("\n[Gate G1: Provenance]")
    success, msg = validate_source_metadata(Path("data/raw/synthetic_leukemia/SOURCE_METADATA.json"))
    print(f"Result: {msg}")
    assert success

    # 2. Privacy Gate
    print("\n[Gate G2: Privacy]")
    phi_found = 0
    for file in Path("data/raw/synthetic_leukemia").rglob("*"):
        if file.is_file():
            if scan_file_for_phi(file) or scan_filename_for_phi(file.name):
                phi_found += 1
    print(f"Result: Found {phi_found} PHI instances.")
    assert phi_found == 0

    # 3. Preprocessing & Detection
    print("\n[Stage 2 & 3: Preprocessing & Detection]")
    pipeline = PreprocessingPipeline(stain_mode="raw")
    # backend="mock" by default: a smoke test must never silently download
    # real pretrained weights. Pass MEM_SMOKE_DETECTOR_BACKEND=ultralytics
    # explicitly to exercise the real backend instead.
    backend_name = os.environ.get("MEM_SMOKE_DETECTOR_BACKEND", "mock")
    detector = create_detector(DetectorConfig(model_name="yolo11n.pt"), backend=backend_name)
    extractor = PatchExtractor(PatchConfig())

    # Process one image
    test_img = Path("data/raw/synthetic_leukemia/cell_0.jpg")
    processed, qc = pipeline.process(test_img)
    detections = detector.predict(test_img)
    source_record = {"record_id": "smoke_0", "split": "train", "image_path": str(test_img)}
    image = Image.open(test_img).convert("RGB")
    patches = [
        extractor.extract_from_box(
            image, d.bbox_xyxy, source_record, patch_source="detector_prediction",
            detector_info={"model_name": "yolo11n.pt", "class_id": d.class_id,
                           "class_name": d.class_name, "confidence": d.confidence},
        )
        for d in detections
    ]
    print(f"Result: Processed {test_img.name}, extracted {len(patches)} patches.")

    # 4. Representation (Simulated)
    print("\n[Stage 4: Representation Learning]")
    # We simulate a ViT embedding [B, D] = [10, 128]
    embeddings = np.random.randn(10, 128).astype(np.float32)
    print("Result: Generated simulated morphology embeddings.")

    # 5. Topology
    print("\n[Stage 6: Topological Diversity]")
    tda = TopologyAnalyzer()
    persistence_result = tda.compute_persistence(embeddings)
    h0 = persistence_result.diagrams[0]
    entropy = compute_persistence_entropy(h0[:, 0], h0[:, 1]) if h0.size else 0.0
    # NOTE: h1_entropy/total_persistence/modularity below are illustrative
    # placeholder inputs for this standalone smoke script only, not computed
    # from `embeddings` -- see mem.topology.pipeline.TopologyPipeline.analyze
    # for the real end-to-end computation used elsewhere in the project.
    mcds = compute_mcds({"h0_entropy": entropy, "h1_entropy": 0.2, "total_persistence": 1.0, "graph_modularity": 0.5})
    print(f"Result: Morphological Diversity Index (deprecated MCDS alias) = {mcds:.4f}")

    # 6. Anomaly Detection
    print("\n[Stage 7: Rare-Cell Detection]")
    svdd = DeepSVDD(input_dim=128)
    trainer = SVDDTrainer(svdd)
    # Use synthetic embeddings as "normal" training data
    train_loader = [(torch.tensor(embeddings), torch.zeros(10))]
    trainer.init_center(train_loader)
    score = trainer.compute_anomaly_score(torch.tensor(embeddings[0:1]))
    print(f"Result: Anomaly score for cell 0 = {score.item():.4f}")

    # 7. Knowledge Graph
    print("\n[Stage 8: Knowledge Graph]")
    kg = PriorKnowledgeGraph()
    kg.add_node(Node(node_id="C1", node_type=NodeType.MODEL_CLUSTER, label="Cluster 1"))
    kg.add_node(Node(node_id="G1", node_type=NodeType.GENETIC_ENTITY, label="FLT3-ITD"))
    kg.add_edge(Edge(source_id="C1", target_id="G1", edge_type=EdgeType.HYPOTHESIS_LINK, evidence_source="Literature"))
    print("Result: KG built and hypothesis link created.")

    # 8. Reproducibility
    print("\n[Stage 9: Reproducibility Freeze]")
    manifest = RunManifest(run_id="SMOKE_TEST_001")
    manifest.update_metrics({"mcds": mcds, "anomaly_avg": score.item()})

    # Ensure outputs directory exists
    Path("outputs/runs").mkdir(parents=True, exist_ok=True)
    manifest.save(Path("outputs/runs/smoke_test_manifest.json"))
    print("Result: RunManifest saved.")

    print("\n" + "="*40 + "\n✅ PIPELINE COMPLETE: ALL GATES PASSED")

if __name__ == "__main__":
    setup_synthetic_data()
    run_full_pipeline()
