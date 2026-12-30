"""Anomaly detection and multi-class fault diagnosis models for SensorGuard AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from sensorguard import FAULT_CLASSES
from sensorguard.features import assert_no_forbidden_features


class RollingZScoreDetector:
    """Fast interpretable statistical baseline: smoothed maximum |z| across sensors."""

    def __init__(self, feature_col: str = "sys__abs_z_max", smooth_window: int = 5):
        self.feature_col = feature_col
        self.smooth_window = smooth_window

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> "RollingZScoreDetector":
        assert_no_forbidden_features(list(X.columns))
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        raw = pd.Series(X[self.feature_col].to_numpy(dtype=np.float64))
        smoothed = raw.rolling(self.smooth_window, min_periods=1).mean().to_numpy(dtype=np.float64)
        # Squash gently into (0, 1) via calibrated-like logistic mapping around z=3
        return 1.0 / (1.0 + np.exp(-(smoothed - 3.0)))


class IsolationForestDetector:
    """Unsupervised anomaly detector fit STRICTLY on healthy sensor operating rows."""

    def __init__(
        self,
        n_estimators: int = 200,
        contamination: float = 0.02,
        random_state: int = 42,
    ):
        self.scaler = RobustScaler()
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
        self.feature_names: list[str] = []
        self._score_lo: float = 0.0
        self._score_hi: float = 1.0

    def fit(self, X_healthy: pd.DataFrame) -> "IsolationForestDetector":
        assert_no_forbidden_features(list(X_healthy.columns))
        self.feature_names = list(X_healthy.columns)
        Xs = np.clip(self.scaler.fit_transform(X_healthy.to_numpy(dtype=np.float32)), -15.0, 15.0)
        self.model.fit(Xs)
        raw = -self.model.decision_function(Xs)
        self._score_lo = float(np.quantile(raw, 0.05))
        self._score_hi = float(np.quantile(raw, 0.995)) + 1e-6
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        Xs = np.clip(self.scaler.transform(X[self.feature_names].to_numpy(dtype=np.float32)), -15.0, 15.0)
        raw = -self.model.decision_function(Xs)
        norm = (raw - self._score_lo) / max(self._score_hi - self._score_lo, 1e-6)
        return np.clip(norm, 0.0, 2.0)


class LightGBMAnomalyDetector:
    """Supervised multivariate anomaly detector with strict grouped validation early stopping."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model: lgb.LGBMClassifier | None = None
        self.feature_names: list[str] = []

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
    ) -> "LightGBMAnomalyDetector":
        assert_no_forbidden_features(list(X_train.columns))
        self.feature_names = list(X_train.columns)

        pos = max(int((y_train == 1).sum()), 1)
        neg = max(int((y_train == 0).sum()), 1)
        scale_pos = neg / pos

        self.model = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=31,
            max_depth=6,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=1.0,
            reg_lambda=2.0,
            scale_pos_weight=scale_pos,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )

        fit_kwargs: dict[str, Any] = {}
        if X_val is not None and y_val is not None and len(np.unique(y_val)) > 1:
            fit_kwargs["eval_set"] = [(X_val[self.feature_names], y_val)]
            fit_kwargs["callbacks"] = [lgb.early_stopping(stopping_rounds=40, verbose=False)]

        self.model.fit(X_train[self.feature_names], y_train, **fit_kwargs)
        return self

    def score(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model has not been fit.")
        return self.model.predict_proba(X[self.feature_names])[:, 1]


class FaultTypeClassifier:
    """7-class single-channel fault-signature diagnostician (healthy/spike/drift/stuck_at/bias/noise/dropout)."""

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model: lgb.LGBMClassifier | None = None
        self.feature_names: list[str] = []
        self.classes: list[str] = list(FAULT_CLASSES)

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
    ) -> "FaultTypeClassifier":
        assert_no_forbidden_features(list(X_train.columns))
        self.feature_names = list(X_train.columns)
        self.model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=len(self.classes),
            n_estimators=350,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=1.0,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        fit_kwargs: dict[str, Any] = {}
        if X_val is not None and y_val is not None:
            fit_kwargs["eval_set"] = [(X_val[self.feature_names], y_val)]
            fit_kwargs["callbacks"] = [lgb.early_stopping(stopping_rounds=30, verbose=False)]
        self.model.fit(X_train[self.feature_names], y_train, **fit_kwargs)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("FaultTypeClassifier has not been fit.")
        return self.model.predict_proba(X[self.feature_names])

    def predict_label(self, X_row: pd.DataFrame) -> tuple[str, dict[str, float]]:
        probs = self.predict_proba(X_row)[0]
        top_idx = int(np.argmax(probs))
        prob_map = {cls: round(float(p), 4) for cls, p in zip(self.classes, probs)}
        return self.classes[top_idx], prob_map


@dataclass
class DetectorBundle:
    """Serializable bundle of trained SensorGuard AI models and tuned thresholds."""

    zscore: RollingZScoreDetector
    isoforest: IsolationForestDetector
    lgbm: LightGBMAnomalyDetector
    fault_clf: FaultTypeClassifier
    thresholds: dict[str, float]
    feature_names: list[str]
    fault_feature_names: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "DetectorBundle":
        return joblib.load(path)
