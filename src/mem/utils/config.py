"""Configuration management with Pydantic validation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from pydantic import BaseModel, Field, validator


class DataConfig(BaseModel):
    """Data configuration."""
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    manifests_dir: str = "data/manifests"
    quarantine_dir: str = "data/quarantine"
    datasets: list = Field(default_factory=list)


class ModelConfig(BaseModel):
    """Model configuration."""
    backbone: str = "resnet50"
    pretrained: bool = True
    embedding_dim: int = 512
    num_classes: int = 2
    dropout: float = 0.1


class TrainingConfig(BaseModel):
    """Training configuration."""
    batch_size: int = 32
    epochs: int = 100
    lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    early_stopping_patience: int = 10
    amp: bool = True
    grad_clip: float = 1.0


class TopologyConfig(BaseModel):
    """Topology configuration."""
    min_cells: int = 30
    max_cells: int = 1000
    pca_components: int = 64
    filtration: str = "VietorisRips"
    max_dim: int = 1
    metric: str = "euclidean"


class AnomalyConfig(BaseModel):
    """Anomaly detection configuration."""
    method: str = "deep_svdd"
    contamination: float = 0.1
    variance_floor: float = 1e-6
    prevalence_levels: list = Field(default_factory=lambda: [0.10, 0.05, 0.01, 0.005, 0.001])


class Config(BaseModel):
    """Main configuration."""
    project_name: str = "MEM"
    version: str = "0.1.0"
    seed: int = 42
    device: str = "auto"
    output_dir: str = "outputs"
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    topology: TopologyConfig = Field(default_factory=TopologyConfig)
    anomaly: AnomalyConfig = Field(default_factory=AnomalyConfig)

    def to_dict(self) -> dict:
        return self.dict()

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def compute_hash(self) -> str:
        """Compute hash of resolved config."""
        return hashlib.sha256(self.to_json().encode()).hexdigest()


def load_config(config_path: Optional[str] = None) -> Config:
    """Load configuration from YAML file."""
    if config_path is None:
        return Config()

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as f:
        data = yaml.safe_load(f) or {}

    return Config(**data)


def save_resolved_config(config: Config, path: Path) -> None:
    """Save resolved immutable config."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(config.to_json())
