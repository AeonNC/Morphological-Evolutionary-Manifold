"""Distance/density anomaly baselines, kept structurally distinct from Deep SVDD.

Contract NAMING requirement: "a fixed embedding distance from a fixed center
without optimization is a distance baseline, not automatically a trained Deep
SVDD model." Every class here is exactly that kind of baseline -- none of
them optimizes a projection. ``mem.anomaly.models.AnomalyDetector`` is the
one class in this package that performs real gradient-based optimization of
an encoder and is the only one entitled to the "Deep SVDD" name.

All detectors share a tiny fit/score contract:
    detector.fit(X_train, record_ids=None, train_record_ids=None)
    scores = detector.score(X)   # higher == more anomalous

``record_ids``/``train_record_ids`` are optional, but when both are given,
fitting is routed through the existing ``mem.preprocessing.fit_guard.FitGuard``
so that "center/reference fit on test" is rejected the same way preprocessing
fit operations already are (same guard class, same error type), rather than a
second bespoke membership check for this subsystem.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from mem.preprocessing.fit_guard import FitGuard

__all__ = [
    "BaselineNotFittedError",
    "DistanceToCenterDetector",
    "MahalanobisDetector",
    "KNNDistanceDetector",
    "IsolationForestBaseline",
    "OneClassSVMBaseline",
]


class BaselineNotFittedError(RuntimeError):
    """Raised when .score() is called before .fit()."""


def _validate_fit_membership(
    record_ids: Optional[Sequence[str]],
    train_record_ids: Optional[Sequence[str]],
) -> None:
    """Reject fitting on anything but the locked train split, when membership is supplied.

    Reuses ``FitGuard`` (the same class ``mem.preprocessing`` uses for scaler/
    PCA/stain-reference fits) rather than inventing a parallel membership
    check for anomaly baselines.
    """
    if record_ids is None or train_record_ids is None:
        return
    guard = FitGuard(train_record_ids=set(train_record_ids), strict=True)
    guard.validate_fit_record_ids(list(record_ids))


@dataclass
class _FitState:
    fitted: bool = False
    n_features: int = 0


class DistanceToCenterDetector:
    """Euclidean distance from the training-set mean. No optimization at all.

    This is the baseline the contract explicitly warns must not be confused
    with a trained Deep SVDD model -- it is included precisely so that other
    methods can be compared against "just the mean, no learning."
    """

    def __init__(self) -> None:
        self.center: Optional[np.ndarray] = None
        self._state = _FitState()

    def fit(
        self,
        X_train: np.ndarray,
        record_ids: Optional[Sequence[str]] = None,
        train_record_ids: Optional[Sequence[str]] = None,
    ) -> "DistanceToCenterDetector":
        _validate_fit_membership(record_ids, train_record_ids)
        X_train = np.asarray(X_train, dtype=np.float64)
        if X_train.ndim != 2 or X_train.shape[0] == 0:
            raise ValueError("X_train must be a non-empty 2D array (n_samples, n_features).")
        self.center = X_train.mean(axis=0)
        self._state = _FitState(fitted=True, n_features=X_train.shape[1])
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if not self._state.fitted:
            raise BaselineNotFittedError("DistanceToCenterDetector.score() called before fit().")
        X = np.asarray(X, dtype=np.float64)
        return np.linalg.norm(X - self.center, axis=1)


class MahalanobisDetector:
    """Mahalanobis distance to the training-set mean, with covariance shrinkage.

    Shrinkage (Ledoit-Wolf-style ridge) is applied because cell-embedding
    dimensionality can exceed the number of reference cells available in a
    synthetic/small-sample setting, where the raw sample covariance is
    singular or ill-conditioned.
    """

    def __init__(self, shrinkage: float = 1e-3) -> None:
        if not (0.0 <= shrinkage < 1.0):
            raise ValueError("shrinkage must be in [0, 1).")
        self.shrinkage = shrinkage
        self.center: Optional[np.ndarray] = None
        self.precision: Optional[np.ndarray] = None
        self._state = _FitState()

    def fit(
        self,
        X_train: np.ndarray,
        record_ids: Optional[Sequence[str]] = None,
        train_record_ids: Optional[Sequence[str]] = None,
    ) -> "MahalanobisDetector":
        _validate_fit_membership(record_ids, train_record_ids)
        X_train = np.asarray(X_train, dtype=np.float64)
        if X_train.ndim != 2 or X_train.shape[0] < 2:
            raise ValueError("MahalanobisDetector needs at least 2 training samples.")
        self.center = X_train.mean(axis=0)
        centered = X_train - self.center
        n, d = centered.shape
        cov = (centered.T @ centered) / max(n - 1, 1)
        regularized = (1 - self.shrinkage) * cov + self.shrinkage * np.eye(d) * np.trace(cov) / d
        self.precision = np.linalg.pinv(regularized)
        self._state = _FitState(fitted=True, n_features=d)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if not self._state.fitted:
            raise BaselineNotFittedError("MahalanobisDetector.score() called before fit().")
        X = np.asarray(X, dtype=np.float64)
        diff = X - self.center
        return np.sqrt(np.clip(np.einsum("ij,jk,ik->i", diff, self.precision, diff), 0, None))


class KNNDistanceDetector:
    """Mean distance to the k nearest training-set neighbors."""

    def __init__(self, k: int = 5) -> None:
        if k < 1:
            raise ValueError("k must be >= 1.")
        self.k = k
        self._nn = None
        self._state = _FitState()

    def fit(
        self,
        X_train: np.ndarray,
        record_ids: Optional[Sequence[str]] = None,
        train_record_ids: Optional[Sequence[str]] = None,
    ) -> "KNNDistanceDetector":
        _validate_fit_membership(record_ids, train_record_ids)
        from sklearn.neighbors import NearestNeighbors

        X_train = np.asarray(X_train, dtype=np.float64)
        k = min(self.k, X_train.shape[0])
        self._nn = NearestNeighbors(n_neighbors=k).fit(X_train)
        self._state = _FitState(fitted=True, n_features=X_train.shape[1])
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if not self._state.fitted:
            raise BaselineNotFittedError("KNNDistanceDetector.score() called before fit().")
        X = np.asarray(X, dtype=np.float64)
        distances, _ = self._nn.kneighbors(X)
        return distances.mean(axis=1)


class IsolationForestBaseline:
    """Thin wrapper around sklearn's IsolationForest, scores oriented so higher == more anomalous."""

    def __init__(self, n_estimators: int = 100, random_state: int = 42, contamination: str = "auto") -> None:
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.contamination = contamination
        self._model = None
        self._state = _FitState()

    def fit(
        self,
        X_train: np.ndarray,
        record_ids: Optional[Sequence[str]] = None,
        train_record_ids: Optional[Sequence[str]] = None,
    ) -> "IsolationForestBaseline":
        _validate_fit_membership(record_ids, train_record_ids)
        from sklearn.ensemble import IsolationForest

        X_train = np.asarray(X_train, dtype=np.float64)
        self._model = IsolationForest(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            contamination=self.contamination,
        ).fit(X_train)
        self._state = _FitState(fitted=True, n_features=X_train.shape[1])
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if not self._state.fitted:
            raise BaselineNotFittedError("IsolationForestBaseline.score() called before fit().")
        X = np.asarray(X, dtype=np.float64)
        # sklearn's score_samples: lower (more negative) == more anomalous.
        # Negate so this module's convention (higher == more anomalous) holds everywhere.
        return -self._model.score_samples(X)


class OneClassSVMBaseline:
    """Thin wrapper around sklearn's OneClassSVM, scores oriented so higher == more anomalous."""

    def __init__(self, kernel: str = "rbf", nu: float = 0.1, gamma: str = "scale") -> None:
        self.kernel = kernel
        self.nu = nu
        self.gamma = gamma
        self._model = None
        self._state = _FitState()

    def fit(
        self,
        X_train: np.ndarray,
        record_ids: Optional[Sequence[str]] = None,
        train_record_ids: Optional[Sequence[str]] = None,
    ) -> "OneClassSVMBaseline":
        _validate_fit_membership(record_ids, train_record_ids)
        from sklearn.svm import OneClassSVM

        X_train = np.asarray(X_train, dtype=np.float64)
        self._model = OneClassSVM(kernel=self.kernel, nu=self.nu, gamma=self.gamma).fit(X_train)
        self._state = _FitState(fitted=True, n_features=X_train.shape[1])
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if not self._state.fitted:
            raise BaselineNotFittedError("OneClassSVMBaseline.score() called before fit().")
        X = np.asarray(X, dtype=np.float64)
        # decision_function: positive == inlier, negative == outlier. Negate
        # so higher == more anomalous, consistent with every other detector here.
        return -self._model.decision_function(X)
