"""Smoke tests for Stage 4A CPU pipeline (no GPU/real data required)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="torch not installed")

from torch.utils.data import DataLoader

from mem.data.datasets import SyntheticCellDataset
from mem.data.collate import safe_collate
from mem.models.wrapper import MEMRepresentationModel
from mem.models.backbones import TinyCNNBackbone
from mem.losses.supcon import SupConLoss


class TestStage4ACPUPipeline:
    """Test full CPU pipeline without GPU/real data."""

    def test_synthetic_dataset_creation(self):
        """Test synthetic dataset can be created."""
        dataset = SyntheticCellDataset(num_samples=50, image_size=64, seed=42)
        assert len(dataset) > 0

    def test_dataloader_creation(self):
        """Test DataLoader can be created."""
        dataset = SyntheticCellDataset(num_samples=50, image_size=64, seed=42)
        loader = DataLoader(dataset, batch_size=8, collate_fn=safe_collate)
        batch = next(iter(loader))
        assert "images" in batch
        assert "labels" in batch
        assert "label_masks" in batch

    def test_tiny_model_forward(self):
        """Test tiny model forward pass."""
        model = MEMRepresentationModel(
            backbone_name="tiny_cnn",
            embedding_dim=64,
            projection_dim=64,
            use_gla=False,
        )
        x = torch.randn(2, 3, 64, 64)
        output = model(x)
        assert output.embeddings.shape == (2, 64)
        assert output.contrastive_embeddings.shape == (2, 64)

    def test_tiny_model_with_tasks(self):
        """Test tiny model with task heads."""
        task_configs = {
            "morphology": {"enabled": True, "num_classes": 5, "loss_weight": 0.5},
            "disease": {"enabled": True, "num_classes": 2, "loss_weight": 1.0},
        }
        model = MEMRepresentationModel(
            backbone_name="tiny_cnn",
            embedding_dim=64,
            projection_dim=64,
            task_configs=task_configs,
            use_gla=False,
        )
        x = torch.randn(2, 3, 64, 64)
        output = model(x)
        assert "morphology" in output.logits
        assert "disease" in output.logits
        assert output.logits["morphology"].shape == (2, 5)
        assert output.logits["disease"].shape == (2, 2)

    def test_supcon_loss(self):
        """Test SupCon loss computation."""
        supcon = SupConLoss(temperature=0.07)

        # Use well-grouped features (same class = similar)
        features = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],
            [0.9, 0.1, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.1, 0.9, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.1, 0.9, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.1, 0.0, 0.1, 0.9],
        ])
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])

        loss, details = supcon(features, labels)
        assert loss.item() > 0
        assert details["status"] == "computed"
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)

    def test_model_info(self):
        """Test model info extraction."""
        model = MEMRepresentationModel(
            backbone_name="tiny_cnn",
            embedding_dim=64,
            projection_dim=64,
            use_gla=False,
        )
        info = model.get_model_info()
        assert info["backbone_name"] == "tiny_cnn"
        assert info["embedding_dim"] == 64
        assert info["total_parameters"] > 0

    def test_end_to_end_smoke(self):
        """Test end-to-end smoke: data -> model -> loss."""
        # Create dataset
        dataset = SyntheticCellDataset(num_samples=32, image_size=64, seed=42)
        loader = DataLoader(dataset, batch_size=8, collate_fn=safe_collate)

        # Create model
        task_configs = {
            "morphology": {"enabled": True, "num_classes": 5, "loss_weight": 0.5},
            "disease": {"enabled": True, "num_classes": 2, "loss_weight": 1.0},
        }
        model = MEMRepresentationModel(
            backbone_name="tiny_cnn",
            embedding_dim=64,
            projection_dim=64,
            task_configs=task_configs,
            use_gla=False,
        )

        # Forward pass
        batch = next(iter(loader))
        output = model(batch["images"])

        # Compute loss
        total_loss = torch.tensor(0.0)
        for task_name, logits in output.logits.items():
            labels = batch["labels"][task_name]
            mask = batch["label_masks"][task_name]
            if mask.sum() > 0:
                loss = torch.nn.functional.cross_entropy(
                    logits[mask], labels[mask]
                )
                total_loss = total_loss + loss

        assert total_loss.item() > 0
        assert not torch.isnan(total_loss)
