"""Deep SVDD: the one anomaly detector in this package that performs real
gradient-based optimization of a learned projection, and so is the only one
entitled to the "Deep SVDD" name (contract NAMING requirement). A frozen
embedding distance to a fixed, untrained center is a baseline -- see
``mem.anomaly.baselines.DistanceToCenterDetector`` -- never this class.

Previously, ``AnomalyDetector`` set ``trainer.center = torch.randn(128)`` at
construction time (comment: "Mock center for smoke run") and ``predict()``
would happily compute "anomaly scores" against that random center through an
untrained, randomly-initialized encoder -- i.e. it was structurally a
DistanceToCenterDetector wearing the DeepSVDD name, and was never actually
trained anywhere in this project's history. ``AnomalyDetector`` now requires
an explicit ``.fit()`` call before scoring, and ``.fit()`` performs genuine
gradient steps toward a training-set-derived center.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from mem.preprocessing.fit_guard import FitGuard

__all__ = ["DeepSVDD", "SVDDTrainer", "AnomalyDetector", "AnomalyDetectorNotFittedError", "CollapseWarning"]


class AnomalyDetectorNotFittedError(RuntimeError):
    """Raised when scoring is attempted before .fit() has actually trained the model."""


class CollapseWarning(UserWarning):
    """Raised (as a warning) when Deep SVDD training has collapsed to a trivial point solution."""


class DeepSVDD(nn.Module):
    """Deep Support Vector Data Description (Deep SVDD).

    Learns a mapping that maps "normal" training data into a minimum-volume
    hypersphere. The objective optimized by ``SVDDTrainer`` is the standard
    one-class-deep-SVDD objective: mean squared distance of the encoder's
    output to a fixed center, with no bias terms in the encoder (removing
    biases is the standard mitigation against the trivial solution where the
    network maps everything to the center regardless of input -- see
    ``SVDDTrainer.check_collapse``, which still checks for it empirically).
    """

    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim, bias=False),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=False),
        )

    def forward(self, x):
        return self.encoder(x)


@dataclass
class SVDDCollapseReport:
    collapsed: bool
    embedding_std: float
    threshold: float


class SVDDTrainer:
    """Trainer for Deep SVDD."""

    def __init__(self, model: DeepSVDD, lr: float = 1e-3, weight_decay: float = 1e-6, center_eps: float = 0.0):
        self.model = model
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        self.center: Optional[torch.Tensor] = None
        #: Ruff et al. (2018) push centre coordinates with |c| < eps to +/-eps, so that with
        #: bias-free layers the trivial all-zero solution cannot sit exactly on the centre. 0 disables.
        self.center_eps = center_eps

    def init_center(self, train_loader) -> None:
        """Initialize the hypersphere center as the mean of the (untrained) encoder's
        output over the training set."""
        self.model.eval()
        embeddings = []
        with torch.no_grad():
            for batch in train_loader:
                x = batch[0] if isinstance(batch, (list, tuple)) else batch
                embeddings.append(self.model(x))
        all_embeddings = torch.cat(embeddings, dim=0)
        center = all_embeddings.mean(dim=0)
        if self.center_eps > 0:
            small = center.abs() < self.center_eps
            center = torch.where(small & (center < 0), torch.full_like(center, -self.center_eps), center)
            center = torch.where(small & (center >= 0), torch.full_like(center, self.center_eps), center)
        self.center = center

    def train_step(self, x: torch.Tensor) -> float:
        if self.center is None:
            raise RuntimeError("SVDDTrainer.train_step() called before init_center().")
        self.model.train()
        self.optimizer.zero_grad()
        embeddings = self.model(x)
        loss = torch.mean(torch.sum((embeddings - self.center) ** 2, dim=1))
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def compute_anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        if self.center is None:
            raise RuntimeError("SVDDTrainer.compute_anomaly_score() called before init_center()/training.")
        self.model.eval()
        with torch.no_grad():
            embeddings = self.model(x)
            return torch.sum((embeddings - self.center) ** 2, dim=1)

    def check_collapse(self, x: torch.Tensor, std_threshold: float = 1e-4) -> SVDDCollapseReport:
        """Detect the trivial Deep SVDD failure mode: the encoder maps every input
        to (near) the same point, trivially minimizing the training objective
        to ~0 without learning anything. Reported, not silently ignored."""
        self.model.eval()
        with torch.no_grad():
            embeddings = self.model(x)
        embedding_std = float(embeddings.std(dim=0).mean().item())
        return SVDDCollapseReport(
            collapsed=embedding_std < std_threshold,
            embedding_std=embedding_std,
            threshold=std_threshold,
        )


class AnomalyDetector:
    """High-level interface for genuinely-trained Deep SVDD anomaly detection.

    Usage:
        detector = AnomalyDetector(input_dim=128)
        detector.fit(train_embeddings, record_ids=..., train_record_ids=...)
        scores = detector.predict(embeddings)   # raises if not yet fit
    """

    def __init__(self, config_path: str = "configs/base.yaml", input_dim: int = 128, hidden_dim: int = 128,
                 seed: Optional[int] = None, lr: float = 1e-3, weight_decay: float = 1e-6, center_eps: float = 0.0):
        # NOTE: config_path kept as the first positional argument for
        # backward compatibility with existing callers (scripts/run_research_results.py,
        # scripts/run_smoke_test.py) that construct this with a single positional arg.
        self.config_path = config_path
        if seed is not None:
            torch.manual_seed(seed)  # weight init is part of the experiment; seed it explicitly
        self.model = DeepSVDD(input_dim=input_dim, hidden_dim=hidden_dim)
        self.trainer = SVDDTrainer(self.model, lr=lr, weight_decay=weight_decay, center_eps=center_eps)
        self.steps_taken = 0
        self.epoch_losses: list = []
        self.is_trained = False
        self.collapse_report: Optional[SVDDCollapseReport] = None

    def fit(
        self,
        X_train: np.ndarray,
        record_ids: Optional[Sequence[str]] = None,
        train_record_ids: Optional[Sequence[str]] = None,
        epochs: int = 20,
        batch_size: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> "AnomalyDetector":
        """Train the encoder toward a training-set-derived center.

        When ``record_ids``/``train_record_ids`` are both given, fitting is
        validated through the same ``FitGuard`` the rest of the project uses
        to reject "center fit on test" -- it is checked here, not assumed.
        """
        if record_ids is not None and train_record_ids is not None:
            guard = FitGuard(train_record_ids=set(train_record_ids), strict=True)
            guard.validate_fit_record_ids(list(record_ids))

        X_train = np.asarray(X_train, dtype=np.float32)
        if X_train.ndim != 2 or X_train.shape[0] < 2:
            raise ValueError("AnomalyDetector.fit() needs a 2D array with at least 2 training samples.")
        x = torch.from_numpy(X_train)

        self.trainer.init_center(train_loader=[(x,)])
        gen = torch.Generator().manual_seed(seed) if seed is not None else None
        for _ in range(epochs):
            if batch_size is None or batch_size >= x.shape[0]:
                losses = [self.trainer.train_step(x)]  # full batch (original behaviour)
            else:
                perm = torch.randperm(x.shape[0], generator=gen)
                losses = [self.trainer.train_step(x[perm[i:i + batch_size]])
                          for i in range(0, x.shape[0], batch_size)]
            self.steps_taken += len(losses)
            self.epoch_losses.append(float(np.mean(losses)))

        self.collapse_report = self.trainer.check_collapse(x)
        self.is_trained = True
        return self

    def predict(self, embeddings: np.ndarray) -> np.ndarray:
        """Generate anomaly scores for embeddings. Requires .fit() first."""
        if not self.is_trained:
            raise AnomalyDetectorNotFittedError(
                "AnomalyDetector.predict() called before .fit(). Scoring against an "
                "untrained, randomly-initialized encoder and an unfit center would be "
                "a distance baseline, not a trained Deep SVDD model -- use "
                "mem.anomaly.baselines.DistanceToCenterDetector if that is what is wanted."
            )
        x = torch.from_numpy(np.asarray(embeddings, dtype=np.float32))
        scores = self.trainer.compute_anomaly_score(x)
        return scores.detach().numpy()
