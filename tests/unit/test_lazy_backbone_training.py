"""Regression test: lazily-built backbones must be trained.

ResNet/EfficientNet/ViT backbones create their layers on first forward. The
Trainer previously moved the model and built AdamW before that, so backbone
parameters were never optimised (and were created on CPU after .to(device)).
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from mem.models.backbones import BackboneOutput  # noqa: E402
from mem.models.wrapper import MEMRepresentationModel  # noqa: E402
from mem.training.trainer import Trainer, TrainerConfig  # noqa: E402


class LazyBackbone(nn.Module):
    def __init__(self, embedding_dim=16):
        super().__init__()
        self.embedding_dim = embedding_dim
        self._loaded = False

    def _load_model(self):
        if not self._loaded:
            self.net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, self.embedding_dim))
            self._loaded = True

    def forward(self, x):
        self._load_model()
        return BackboneOutput(global_features=self.net(x), patch_features=None)

    def model_metadata(self):
        return {"name": "lazy"}


def test_trainer_optimises_lazily_built_backbone(monkeypatch):
    import mem.models.wrapper as w
    monkeypatch.setattr(w, "create_backbone", lambda name, embedding_dim, pretrained: LazyBackbone(embedding_dim))
    tasks = {"cell_type": {"enabled": True, "type": "multiclass", "num_classes": 3, "loss_weight": 1.0}}
    model = MEMRepresentationModel(backbone_name="lazy", embedding_dim=16, projection_dim=8,
                                   task_configs=tasks, use_gla=False, pretrained=False)
    trainer = Trainer(model, [], [], TrainerConfig(task_configs=tasks))
    opt_ids = {id(p) for g in trainer.optimizer.param_groups for p in g["params"]}
    backbone_params = list(model.backbone.parameters())
    assert backbone_params, "backbone should be materialised by the Trainer"
    assert all(id(p) in opt_ids for p in backbone_params)
