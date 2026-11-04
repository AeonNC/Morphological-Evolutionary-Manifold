import os
import logging
import json
import pandas as pd
from datetime import datetime

# Import MEM core components
from mem.preprocessing.pipeline import PreprocessingPipeline
from mem.embeddings.calibration import EmbeddingCalibrator
from mem.topology.pipeline import TopologyPipeline
from mem.anomaly.models import AnomalyDetector
from mem.anomaly.evaluator import AnomalyEvaluator
from mem.reporting.ablations import AblationStudy

# Configure Logging
log_dir = "outputs/research_results/logs"
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, f"research_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("MEM_Results_Runner")

class MasterResultsRunner:
    def __init__(self, config_path="configs/base.yaml"):
        self.config_path = config_path
        self.results_dir = "outputs/research_results"
        self.metrics_dir = os.path.join(self.results_dir, "metrics")
        self.figures_dir = os.path.join(self.results_dir, "figures")

        os.makedirs(self.metrics_dir, exist_ok=True)
        os.makedirs(self.figures_dir, exist_ok=True)

        logger.info(f"Initializing Master Results Runner with config: {config_path}")

    def run_stage_1_preprocessing(self):
        logger.info("--- Stage 1: Preprocessing & QC ---")
        try:
            pipeline = PreprocessingPipeline(self.config_path)
            # Assume this returns processed data paths and QC metrics
            qc_results = pipeline.run_qc()
            pd.DataFrame(qc_results).to_csv(os.path.join(self.metrics_dir, "preprocessing_qc.csv"))
            logger.info("Preprocessing and QC complete.")
            return True
        except Exception as e:
            logger.error(f"Preprocessing failed: {e}")
            return False

    def run_stage_2_embeddings(self):
        logger.info("--- Stage 2: Embedding Generation & Calibration ---")
        try:
            calibrator = EmbeddingCalibrator(self.config_path)
            embeddings = calibrator.generate_embeddings()
            # Save raw embeddings for topology analysis
            import numpy as np
            np.save(os.path.join(self.metrics_dir, "raw_embeddings.npy"), embeddings)
            logger.info("Embeddings generated and calibrated.")
            return embeddings
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            return None

    def run_stage_3_topology(self, embeddings):
        logger.info("--- Stage 3: Topological Data Analysis (The Manifold) ---")
        try:
            topo_pipeline = TopologyPipeline(self.config_path)
            manifold_results = topo_pipeline.analyze(embeddings)

            # Save Betti numbers and stability metrics
            metrics = manifold_results.get('metrics', {})
            pd.DataFrame([metrics]).to_csv(os.path.join(self.metrics_dir, "topology_metrics.csv"))

            # Save the manifold figure
            topo_pipeline.plot_manifold(embeddings, save_path=os.path.join(self.figures_dir, "manifold_projection.png"))

            logger.info("Topological analysis complete. Manifold figure saved.")
            return True
        except Exception as e:
            logger.error(f"Topology analysis failed: {e}")
            return False

    def run_stage_4_anomaly(self, embeddings):
        logger.info("--- Stage 4: Anomaly Detection & MRD Proxy ---")
        try:
            detector = AnomalyDetector(self.config_path)
            scores = detector.predict(embeddings)

            evaluator = AnomalyEvaluator(self.config_path)
            perf_metrics = evaluator.evaluate(scores)

            pd.DataFrame([perf_metrics]).to_csv(os.path.join(self.metrics_dir, "anomaly_performance.csv"))
            evaluator.plot_roc_curve(save_path=os.path.join(self.figures_dir, "anomaly_roc_curve.png"))

            logger.info("Anomaly detection evaluation complete.")
            return True
        except Exception as e:
            logger.error(f"Anomaly detection failed: {e}")
            return False

    def run_stage_5_ablations(self):
        logger.info("--- Stage 5: Ablation Studies ---")
        try:
            study = AblationStudy(self.config_path)
            results = study.run_all()
            pd.DataFrame(results).to_csv(os.path.join(self.metrics_dir, "ablation_results.csv"))
            logger.info("Ablation studies complete.")
            return True
        except Exception as e:
            logger.error(f"Ablations failed: {e}")
            return False

    def execute_all(self):
        logger.info("STARTING FULL RESEARCH PIPELINE EXECUTION")

        if not self.run_stage_1_preprocessing():
            logger.error("Pipeline stopped at Stage 1")
            return

        embeddings = self.run_stage_2_embeddings()
        if embeddings is None:
            logger.error("Pipeline stopped at Stage 2")
            return

        self.run_stage_3_topology(embeddings)
        self.run_stage_4_anomaly(embeddings)
        self.run_stage_5_ablations()

        logger.info("FULL PIPELINE EXECUTION COMPLETE. Results stored in outputs/research_results/")

if __name__ == "__main__":
    runner = MasterResultsRunner()
    runner.execute_all()
