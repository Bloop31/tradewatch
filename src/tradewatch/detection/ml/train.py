"""Train the anomaly models on CLEAN simulated runs.

1. Simulate a clean run (manipulators switched off) for training, and a second
   clean run with a different seed for validation/thresholds.
2. Compute sliding-window features for both.
3. Fit the scaler, Isolation Forest and autoencoder; set thresholds on validation.
"""

from __future__ import annotations

import sqlite3
import tempfile
from pathlib import Path

import pandas as pd

from tradewatch.common.config import RulesConfig, SimConfig
from tradewatch.detection.features import sliding_features
from tradewatch.detection.ml.models import AnomalyModels, fit_models
from tradewatch.pipeline import RunOptions, run_simulation
from tradewatch.storage.queries import load_market


def clean_run_features(sim: SimConfig, rules: RulesConfig, seed: int, workdir: Path) -> pd.DataFrame:
    cfg = sim.model_copy(deep=True)
    cfg.seed, cfg.speed = seed, 0
    cfg.manipulation.enabled = False
    db = workdir / f"clean_{seed}.db"
    run_simulation(cfg, rules, RunOptions(db_path=db, use_rules=False))
    with sqlite3.connect(db) as conn:
        orders, trades, snaps = load_market(conn)
    return sliding_features(orders, trades, snaps, rules.ml.window_s, rules.ml.step_s)


def train(sim: SimConfig, rules: RulesConfig, models_dir: str | Path,
          train_seed: int = 101, val_seed: int = 202) -> AnomalyModels:
    with tempfile.TemporaryDirectory() as tmp:
        print("Simulating clean training run...")
        train_feats = clean_run_features(sim, rules, train_seed, Path(tmp))
        print("Simulating clean validation run...")
        val_feats = clean_run_features(sim, rules, val_seed, Path(tmp))
    print(f"Fitting on {len(train_feats)} account-windows "
          f"(validation: {len(val_feats)})...")
    models = fit_models(train_feats, val_feats, rules.ml.seq_len,
                        rules.ml.threshold_percentile)
    path = models.save(models_dir)
    print(f"Saved models to {path}. Thresholds: {models.thresholds}")
    return models
