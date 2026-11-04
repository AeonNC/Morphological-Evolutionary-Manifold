"""Integration tests for persistent synthetic run."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="torch not installed")

from mem.cli.synthetic import run_synthetic_representation, verify_synthetic_run  # noqa: F401
# Note: These functions are re-exported from mem.cli for backward compatibility


class TestPersistentSyntheticRun:
    """Test persistent synthetic run execution."""

    def test_synthetic_run_creates_persistent_artifacts(self, tmp_path):
        """Test synthetic run creates persistent artifacts."""
        config = {
            "model": {
                "backbone": "tiny_cnn",
                "embedding_dim": 64,
                "projection_dim": 64,
                "use_gla": False,
                "dropout": 0.1,
            },
            "data": {
                "num_samples": 50,
                "num_classes": 5,
                "image_size": 64,
                "missing_label_ratio": 0.1,
            },
            "training": {
                "epochs": 2,
                "batch_size": 8,
                "learning_rate": 0.001,
                "weight_decay": 0.0001,
                "warmup_epochs": 1,
                "patience": 3,
                "grad_clip": 1.0,
                "amp": False,
            },
            "tasks": {
                "morphology": {"enabled": True, "num_classes": 5, "loss_weight": 0.5},
                "disease": {"enabled": True, "num_classes": 2, "loss_weight": 1.0},
            },
            "supcon": {"enabled": True, "temperature": 0.07, "label_source": "disease"},
        }

        # Create config file
        import yaml
        config_path = tmp_path / "test_config.yaml"
        config_path.write_text(yaml.dump(config))

        # Run synthetic training
        run_dir = run_synthetic_representation(
            config_path=config_path,
            output_dir=tmp_path / "outputs",
            seed=42,
            device="cpu",
        )

        # Verify artifacts exist
        assert (run_dir / "run_manifest.json").exists()
        assert (run_dir / "resolved_config.yaml").exists()
        assert (run_dir / "environment.txt").exists()
        assert (run_dir / "metrics").exists()
        assert (run_dir / "checkpoints").exists()
        assert (run_dir / "embeddings").exists()
        assert (run_dir / "reports").exists()

        # Verify manifest
        from mem.governance.run_manifest import RunManifest
        manifest = RunManifest.load(run_dir / "run_manifest.json")
        assert manifest.status == "completed"
        assert manifest.run_id != ""

        # Verify report
        report = (run_dir / "reports" / "synthetic_runtime_report.md").read_text()
        assert "Research Use Only" in report
        assert "synthetic" in report.lower()

    def test_verify_synthetic_run(self, tmp_path):
        """Test run verification."""
        config = {
            "model": {
                "backbone": "tiny_cnn",
                "embedding_dim": 64,
                "projection_dim": 64,
                "use_gla": False,
                "dropout": 0.1,
            },
            "data": {
                "num_samples": 30,
                "num_classes": 5,
                "image_size": 64,
                "missing_label_ratio": 0.1,
            },
            "training": {
                "epochs": 1,
                "batch_size": 8,
                "learning_rate": 0.001,
                "weight_decay": 0.0001,
                "warmup_epochs": 1,
                "patience": 3,
                "grad_clip": 1.0,
                "amp": False,
            },
            "tasks": {
                "morphology": {"enabled": True, "num_classes": 5, "loss_weight": 0.5},
            },
            "supcon": {"enabled": False},
        }

        import yaml
        config_path = tmp_path / "test_config.yaml"
        config_path.write_text(yaml.dump(config))

        run_dir = run_synthetic_representation(
            config_path=config_path,
            output_dir=tmp_path / "outputs",
            seed=42,
            device="cpu",
        )

        # Verify run
        report = verify_synthetic_run(run_dir)
        assert report["status"] in ("PASS", "PASS_WITH_DOCUMENTED_LIMITATIONS")

    def test_existing_run_dir_fails_without_overwrite(self, tmp_path):
        """Test existing run directory fails without overwrite flag."""
        config = {
            "model": {
                "backbone": "tiny_cnn",
                "embedding_dim": 64,
                "projection_dim": 64,
                "use_gla": False,
                "dropout": 0.1,
            },
            "data": {
                "num_samples": 30,
                "num_classes": 5,
                "image_size": 64,
                "missing_label_ratio": 0.1,
            },
            "training": {
                "epochs": 1,
                "batch_size": 8,
                "learning_rate": 0.001,
                "weight_decay": 0.0001,
                "warmup_epochs": 1,
                "patience": 3,
                "grad_clip": 1.0,
                "amp": False,
            },
            "tasks": {
                "morphology": {"enabled": True, "num_classes": 5, "loss_weight": 0.5},
            },
            "supcon": {"enabled": False},
        }

        import yaml
        config_path = tmp_path / "test_config.yaml"
        config_path.write_text(yaml.dump(config))

        # First run
        run_dir = run_synthetic_representation(
            config_path=config_path,
            output_dir=tmp_path / "outputs",
            seed=42,
            device="cpu",
        )

        # Second run should fail (directory exists)
        with pytest.raises(FileExistsError):
            run_synthetic_representation(
                config_path=config_path,
                output_dir=tmp_path / "outputs",
                seed=42,
                device="cpu",
                allow_overwrite=False,
            )
