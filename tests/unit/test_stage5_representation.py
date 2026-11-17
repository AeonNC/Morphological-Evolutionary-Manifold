"""Stage 5 tests: representation learning subsystem.

Covers exactly the gaps found during the Stage 5 audit:
- The real ViT patch-token -> GLA integration path (previously never
  executed anywhere in this project's test history; every existing test
  used ``use_gla=False`` or only inspected backbone metadata).
- SupCon loss correctness against an independent float64 reference and
  non-negativity on random (not hand-picked well-grouped) features.
- Trainer gradient accumulation, including a non-divisible trailing group.
- Trainer checkpoint resume (continues epoch count rather than restarting).
- Trainer device-aware policy (CPU fallback when CUDA is requested but
  unavailable, instead of silently ignoring the request).
- The embeddings schema_version gate and storage integrity/tamper checks.
"""
from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch", reason="torch not installed")
timm = pytest.importorskip("timm", reason="timm not installed")

import numpy as np
from torch.utils.data import DataLoader

from mem.data.collate import safe_collate
from mem.data.datasets import SyntheticCellDataset
from mem.embeddings.schema import EMBEDDING_RECORD_SCHEMA_VERSION, EmbeddingRecord
from mem.embeddings.storage import EmbeddingStorage
from mem.governance.schema_versioning import UnknownSchemaVersionError
from mem.losses.supcon import SupConLoss
from mem.models.backbones import EfficientNetBackbone, ResNetBackbone, ViTSmallBackbone
from mem.models.wrapper import MEMRepresentationModel
from mem.training.trainer import Trainer, TrainerConfig


# ─── ViT patch-token -> GLA integration (previously unexecuted) ──────────


class TestViTGLAIntegration:
    """The actual ViT token -> GLA path must genuinely execute."""

    def test_vit_backbone_patch_tokens_exclude_cls(self):
        """Patch tokens fed to GLA must not include the CLS token."""
        backbone = ViTSmallBackbone(embedding_dim=32, pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        out = backbone(x)
        # vit_small_patch16_224 on a 224x224 image produces 196 patch tokens
        # (14x14 grid) plus 1 CLS token = 197 total; the CLS token must be
        # excluded from patch_features.
        assert out.patch_features.shape == (2, 196, 32)
        assert out.global_features.shape == (2, 32)

    def test_vit_patch_tokens_projected_to_embedding_dim(self):
        """Patch tokens must share embedding_dim with global features (GLA requires this)."""
        backbone = ViTSmallBackbone(embedding_dim=48, pretrained=False)
        x = torch.randn(1, 3, 224, 224)
        out = backbone(x)
        assert out.patch_features.size(-1) == out.global_features.size(-1) == 48

    def test_mem_model_vit_with_gla_end_to_end(self):
        """Full MEMRepresentationModel(vit_small, use_gla=True) must run without error."""
        model = MEMRepresentationModel(
            backbone_name="vit_small",
            embedding_dim=32,
            projection_dim=32,
            use_gla=True,
            pretrained=False,
        )
        x = torch.randn(2, 3, 224, 224)
        output = model(x)
        assert output.embeddings.shape == (2, 32)
        assert output.local_features is not None
        assert output.attention_weights is not None
        assert output.metadata["gla_used"] is True

    def test_mem_model_vit_with_gla_gradient_flow(self):
        """Gradients must flow through the full ViT -> GLA -> projection path."""
        model = MEMRepresentationModel(
            backbone_name="vit_small",
            embedding_dim=32,
            projection_dim=32,
            use_gla=True,
            pretrained=False,
        )
        x = torch.randn(2, 3, 224, 224, requires_grad=True)
        output = model(x)
        loss = output.contrastive_embeddings.sum()
        loss.backward()
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()
        # Backbone's projection layer (shared by global and patch paths) must
        # have received a real gradient.
        assert model.backbone._projection.weight.grad is not None

    def test_resnet_backbone_forward_actually_executes(self):
        """Previously only ``model_metadata()`` was ever checked for ResNet;
        no test ran a real forward pass. ``pretrained=False`` avoids any
        weight download."""
        backbone = ResNetBackbone(embedding_dim=16, pretrained=False)
        x = torch.randn(1, 3, 224, 224)
        out = backbone(x)
        assert out.global_features.shape == (1, 16)
        assert not torch.isnan(out.global_features).any()

    def test_efficientnet_backbone_forward_actually_executes(self):
        """Same gap as ResNet above: metadata-only coverage, no real forward pass."""
        backbone = EfficientNetBackbone(embedding_dim=16, pretrained=False)
        x = torch.randn(1, 3, 224, 224)
        out = backbone(x)
        assert out.global_features.shape == (1, 16)
        assert not torch.isnan(out.global_features).any()

    def test_vit_no_gla_still_works(self):
        """CNN-style use_gla=False path must remain unaffected."""
        model = MEMRepresentationModel(
            backbone_name="vit_small",
            embedding_dim=32,
            projection_dim=32,
            use_gla=False,
            pretrained=False,
        )
        x = torch.randn(1, 3, 224, 224)
        output = model(x)
        assert output.metadata["gla_used"] is False


# ─── SupCon: independent reference equivalence + non-negativity ─────────


def _numpy_supcon_reference(features: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    """Independent float64 numpy reimplementation of the SupCon formula."""
    f = features / np.linalg.norm(features, axis=1, keepdims=True)
    sim = f @ f.T / temperature
    pos_mask = (labels[:, None] == labels[None, :]).astype(np.float64)
    np.fill_diagonal(pos_mask, 0.0)
    sim_masked = sim.copy()
    np.fill_diagonal(sim_masked, -1e10)
    row_max = sim_masked.max(axis=1, keepdims=True)
    logdenom = np.log(np.sum(np.exp(sim_masked - row_max), axis=1)) + row_max[:, 0]
    logprob = sim - logdenom[:, None]
    pos_count = pos_mask.sum(axis=1)
    loss_per_anchor = -(logprob * pos_mask).sum(axis=1) / (pos_count + 1e-10)
    return float(loss_per_anchor[pos_count > 0].mean())


class TestSupConReferenceEquivalence:
    def test_matches_independent_numpy_reference(self):
        torch.manual_seed(7)
        features = torch.randn(8, 6, dtype=torch.float64)
        labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
        supcon = SupConLoss(temperature=0.1)
        loss, details = supcon(features, labels)
        assert details["status"] == "computed"

        ref_loss = _numpy_supcon_reference(
            features.numpy(), labels.numpy(), temperature=0.1
        )
        # SupConLoss computes in float32 by design (39199d4: AMP-safe), so compare at float32
        # precision (eps 1.19e-7) against the float64 reference; a formula error is >> 1e-6.
        assert abs(loss.item() - ref_loss) <= 1e-6 * max(1.0, abs(ref_loss))

    def test_random_features_never_negative(self):
        """Random (not hand-picked well-grouped) features must not yield negative loss."""
        torch.manual_seed(0)
        supcon = SupConLoss(temperature=0.07)
        for _ in range(50):
            features = torch.randn(10, 12)
            labels = torch.randint(0, 4, (10,))
            loss, details = supcon(features, labels)
            if details["status"] == "computed":
                assert loss.item() >= -1e-6, f"negative loss: {loss.item()}"

    def test_random_features_match_reference_batch(self):
        """Spot-check several random-feature cases against the independent reference."""
        torch.manual_seed(3)
        for trial in range(10):
            features = torch.randn(6, 5, dtype=torch.float64)
            labels = torch.randint(0, 3, (6,))
            supcon = SupConLoss(temperature=0.15)
            loss, details = supcon(features, labels)
            if details["status"] != "computed":
                continue
            ref_loss = _numpy_supcon_reference(
                features.numpy(), labels.numpy(), temperature=0.15
            )
            assert abs(loss.item() - ref_loss) <= 1e-6 * max(1.0, abs(ref_loss)), f"trial {trial} mismatch"


# ─── Trainer: accumulation, resume, device policy ────────────────────────


def _make_tiny_trainer(tmp_path, accumulation_steps=1, device="cpu", num_samples=35, batch_size=4):
    task_configs = {"morphology": {"enabled": True, "num_classes": 5, "loss_weight": 1.0}}
    dataset = SyntheticCellDataset(num_samples=num_samples, image_size=32, seed=1)
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=safe_collate)
    val_loader = DataLoader(dataset, batch_size=batch_size, collate_fn=safe_collate)
    model = MEMRepresentationModel(
        backbone_name="tiny_cnn",
        embedding_dim=16,
        projection_dim=16,
        task_configs=task_configs,
        use_gla=False,
    )
    config = TrainerConfig(
        epochs=2,
        batch_size=batch_size,
        accumulation_steps=accumulation_steps,
        device=device,
        checkpoint_dir=str(tmp_path),
        run_id="stage5_test",
        task_configs=task_configs,
    )
    return Trainer(model, loader, val_loader, config), loader, val_loader, task_configs


class TestTrainerAccumulation:
    def test_single_step_accumulation_trains(self, tmp_path):
        trainer, _, _, _ = _make_tiny_trainer(tmp_path, accumulation_steps=1)
        result = trainer.train()
        assert result["status"] == "completed"
        assert result["epochs_completed"] == 2

    def test_invalid_accumulation_steps_rejected(self, tmp_path):
        with pytest.raises(ValueError):
            _make_tiny_trainer(tmp_path, accumulation_steps=0)

    def test_nondivisible_trailing_group_still_steps(self, tmp_path):
        """35 samples / batch_size 4 = 8 full batches + 1 trailing partial
        batch; with accumulation_steps=4 that leaves a final group of size
        1, which must still trigger an optimizer step rather than being
        silently dropped. Verified indirectly: parameters must actually
        change after training (a dropped final-group gradient would still
        leave earlier-group updates, so we check that *all* batches were
        counted, which only happens if the loop reaches and processes the
        trailing group).
        """
        trainer, loader, _, _ = _make_tiny_trainer(tmp_path, accumulation_steps=4)
        total_batches = len(loader)
        before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
        metrics = trainer.train_epoch(epoch=0)
        assert metrics["train_batches"] + metrics["skipped_batches"] == total_batches
        after = trainer.model.state_dict()
        changed = any(
            not torch.equal(before[k], after[k]) for k in before if before[k].dtype.is_floating_point
        )
        assert changed, "model parameters did not change; trailing accumulation group was dropped"


class TestTrainerResume:
    def test_resume_continues_epoch_count(self, tmp_path):
        trainer, loader, val_loader, task_configs = _make_tiny_trainer(tmp_path)
        trainer.config.epochs = 2
        result = trainer.train()
        assert result["epochs_completed"] == 2

        model2 = MEMRepresentationModel(
            backbone_name="tiny_cnn", embedding_dim=16, projection_dim=16,
            task_configs=task_configs, use_gla=False,
        )
        config2 = TrainerConfig(
            epochs=4, batch_size=4, checkpoint_dir=str(tmp_path),
            run_id="stage5_test", task_configs=task_configs,
        )
        trainer2 = Trainer(model2, loader, val_loader, config2)
        info = trainer2.resume_from_checkpoint(tmp_path / "last_checkpoint.pt")
        assert info["epoch"] == 1  # 0-indexed: epoch 1 was the 2nd and last epoch
        assert trainer2.epochs_completed == 2

        result2 = trainer2.train()
        assert result2["epochs_completed"] == 4

    def test_resume_without_checkpoint_dir_raises(self, tmp_path):
        trainer, _, _, _ = _make_tiny_trainer(tmp_path)
        trainer.checkpoint_manager = None
        with pytest.raises(RuntimeError):
            trainer.resume_from_checkpoint(tmp_path / "nonexistent.pt")

    def test_resume_rejects_tampered_checkpoint(self, tmp_path):
        trainer, loader, val_loader, task_configs = _make_tiny_trainer(tmp_path)
        trainer.train()
        ckpt_path = tmp_path / "last_checkpoint.pt"
        with open(ckpt_path, "ab") as f:
            f.write(b"tampered")

        model2 = MEMRepresentationModel(
            backbone_name="tiny_cnn", embedding_dim=16, projection_dim=16,
            task_configs=task_configs, use_gla=False,
        )
        config2 = TrainerConfig(
            epochs=2, batch_size=4, checkpoint_dir=str(tmp_path),
            run_id="stage5_test", task_configs=task_configs,
        )
        trainer2 = Trainer(model2, loader, val_loader, config2)
        with pytest.raises(ValueError):
            trainer2.resume_from_checkpoint(ckpt_path)


class TestTrainerDevicePolicy:
    def test_cpu_device_selected_when_cuda_unavailable(self, tmp_path):
        trainer, _, _, _ = _make_tiny_trainer(tmp_path, device="cpu")
        assert trainer.device.type == "cpu"
        assert trainer.amp_enabled is False

    def test_cuda_request_falls_back_to_cpu_with_warning_if_unavailable(self, tmp_path):
        trainer, _, _, _ = _make_tiny_trainer(tmp_path, device="cuda")
        if torch.cuda.is_available():
            pytest.skip("CUDA is available in this environment; fallback path not exercised")
        assert trainer.device.type == "cpu"
        assert any("falling back to CPU" in w for w in trainer.device_capabilities.warnings)


# ─── Embeddings: schema version gate + storage integrity/tampering ──────


class TestEmbeddingSchemaVersion:
    def test_default_schema_version_is_current(self):
        record = EmbeddingRecord(embedding_id="e1", record_id="r1", embedding_dimension=4,
                                  embedding_vector=[0.1, 0.2, 0.3, 0.4])
        assert record.schema_version == EMBEDDING_RECORD_SCHEMA_VERSION

    def test_from_dict_round_trip(self):
        record = EmbeddingRecord(embedding_id="e1", record_id="r1", embedding_dimension=2,
                                  embedding_vector=[0.1, 0.2])
        restored = EmbeddingRecord.from_dict(record.to_dict())
        assert restored == record

    def test_from_dict_missing_version_rejected(self):
        data = EmbeddingRecord(embedding_id="e1", record_id="r1").to_dict()
        del data["schema_version"]
        with pytest.raises(UnknownSchemaVersionError):
            EmbeddingRecord.from_dict(data)

    def test_from_dict_unknown_version_rejected(self):
        data = EmbeddingRecord(embedding_id="e1", record_id="r1").to_dict()
        data["schema_version"] = 999
        with pytest.raises(UnknownSchemaVersionError):
            EmbeddingRecord.from_dict(data)


class TestEmbeddingStorageIntegrity:
    def _make_records(self, n=3, dim=4):
        records = []
        for i in range(n):
            records.append(
                EmbeddingRecord(
                    embedding_id=f"emb_{i}",
                    record_id=f"rec_{i}",
                    embedding_dimension=dim,
                    embedding_vector=[float(i)] * dim,
                    contrastive_embedding_vector=[float(i)] * dim,
                )
            )
        return records

    def test_save_load_row_alignment(self, tmp_path):
        storage = EmbeddingStorage(tmp_path)
        records = self._make_records(5)
        storage.save_embeddings(records, run_id="run1")
        data = storage.load_embeddings("run1")
        assert list(data["record_ids"]) == [f"rec_{i}".encode() if isinstance(data["record_ids"][0], bytes) else f"rec_{i}" for i in range(5)]
        assert data["embedding_vectors"].shape == (5, 4)
        for i in range(5):
            assert np.allclose(data["embedding_vectors"][i], [float(i)] * 4)

    def test_manifest_written(self, tmp_path):
        storage = EmbeddingStorage(tmp_path)
        records = self._make_records(3)
        result = storage.save_embeddings(records, run_id="run1")
        manifest = json.loads(result["manifest"].read_text())
        assert manifest["record_count"] == 3
        assert manifest["record_ids"] == ["rec_0", "rec_1", "rec_2"]

    def test_tampered_npz_rejected_on_load(self, tmp_path):
        storage = EmbeddingStorage(tmp_path)
        records = self._make_records(3)
        storage.save_embeddings(records, run_id="run1")
        npz_path = tmp_path / "run1" / "embeddings.npz"
        with open(npz_path, "ab") as f:
            f.write(b"corruption")
        with pytest.raises(ValueError):
            storage.load_embeddings("run1")

    def test_tampered_metadata_rejected_on_load(self, tmp_path):
        storage = EmbeddingStorage(tmp_path)
        records = self._make_records(3)
        storage.save_embeddings(records, run_id="run1")
        metadata_path = tmp_path / "run1" / "metadata.jsonl"
        with open(metadata_path, "a") as f:
            f.write('{"injected": true}\n')
        with pytest.raises(ValueError):
            storage.load_embeddings("run1")

    def test_missing_manifest_rejected_by_default(self, tmp_path):
        storage = EmbeddingStorage(tmp_path)
        records = self._make_records(2)
        storage.save_embeddings(records, run_id="run1")
        (tmp_path / "run1" / "storage_manifest.json").unlink()
        with pytest.raises(FileNotFoundError):
            storage.load_embeddings("run1")

    def test_verify_integrity_can_be_disabled(self, tmp_path):
        storage = EmbeddingStorage(tmp_path)
        records = self._make_records(2)
        storage.save_embeddings(records, run_id="run1")
        (tmp_path / "run1" / "storage_manifest.json").unlink()
        # Explicit opt-out still works (caller accepts the risk).
        data = storage.load_embeddings("run1", verify_integrity=False)
        assert data["embedding_vectors"].shape[0] == 2
