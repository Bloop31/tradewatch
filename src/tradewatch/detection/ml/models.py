"""Anomaly models: Isolation Forest and an MLP autoencoder (scikit-learn only).

Both are trained ONLY on clean runs (no manipulators): they learn what normal
trading looks like, and anything far from that is flagged. This is novelty
detection, so we don't need labelled manipulation to train.

- Isolation Forest isolates points with random splits; anomalies get isolated
  in fewer splits. Looks at one window at a time.
- The autoencoder learns to compress and rebuild a SEQUENCE of windows
  (seq_len x n_features, flattened). Normal behaviour rebuilds well; unusual
  behaviour has high reconstruction error. Sees how an account behaves over time.

Thresholds = the 99th percentile of scores on a separate clean validation run,
i.e. we accept ~1% false alarms on normal data by design.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from tradewatch.detection.features import FEATURES, LOG_FEATURES

BUNDLE_NAME = "anomaly_models.joblib"


def transform(x: pd.DataFrame) -> np.ndarray:
    """log1p heavy-tailed counts, keep column order fixed."""
    x = x[FEATURES].astype(float).copy()
    for col in LOG_FEATURES:
        x[col] = np.log1p(x[col].clip(lower=0))
    return x.to_numpy()


def build_sequences(feats: pd.DataFrame, z: np.ndarray, seq_len: int) -> np.ndarray:
    """Flattened sequences of the last `seq_len` windows per account."""
    seqs: list[np.ndarray] = []
    ends = feats["window_end"].to_numpy()
    for _, idx in feats.groupby("account_id").indices.items():
        rows = np.asarray(idx)
        order = rows[np.argsort(ends[rows])]
        for i in range(seq_len - 1, len(order)):
            seqs.append(z[order[i - seq_len + 1: i + 1]].ravel())
    return np.array(seqs) if seqs else np.empty((0, seq_len * len(FEATURES)))


@dataclass
class AnomalyModels:
    scaler: StandardScaler
    iforest: IsolationForest
    autoencoder: MLPRegressor
    seq_len: int
    thresholds: dict[str, float] = field(default_factory=dict)

    # ---- scoring -------------------------------------------------------
    def zscores(self, feats: pd.DataFrame) -> np.ndarray:
        result: np.ndarray = self.scaler.transform(transform(feats))
        return result

    def iforest_score(self, z: np.ndarray) -> np.ndarray:
        """Higher = more anomalous (sklearn's score is the opposite sign)."""
        result: np.ndarray = -self.iforest.score_samples(z)
        return result

    def ae_score(self, seqs: np.ndarray) -> np.ndarray:
        recon = self.autoencoder.predict(seqs)
        result: np.ndarray = np.mean((recon - seqs) ** 2, axis=1)
        return result

    # ---- persistence ---------------------------------------------------
    def save(self, models_dir: str | Path) -> Path:
        path = Path(models_dir) / BUNDLE_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(models_dir: str | Path) -> AnomalyModels:
        model = joblib.load(Path(models_dir) / BUNDLE_NAME)
        if not isinstance(model, AnomalyModels):
            raise TypeError("unexpected model bundle")
        return model


def fit_models(train: pd.DataFrame, val: pd.DataFrame, seq_len: int, percentile: float,
               seed: int = 0) -> AnomalyModels:
    scaler = StandardScaler().fit(transform(train))
    z_train = scaler.transform(transform(train))
    iforest = IsolationForest(n_estimators=200, random_state=seed).fit(z_train)

    seq_train = build_sequences(train, z_train, seq_len)
    width = seq_len * len(FEATURES)
    ae = MLPRegressor(hidden_layer_sizes=(64, 16, 64), activation="relu", max_iter=300,
                      early_stopping=True, random_state=seed)
    ae.fit(seq_train, seq_train)  # target = input: learn to rebuild normal sequences
    assert seq_train.shape[1] == width

    models = AnomalyModels(scaler, iforest, ae, seq_len)
    z_val = scaler.transform(transform(val))
    models.thresholds = {
        "iforest": float(np.percentile(models.iforest_score(z_val), percentile)),
        "autoencoder": float(np.percentile(
            models.ae_score(build_sequences(val, z_val, seq_len)), percentile)),
    }
    return models
