"""Live ML scoring: buffers recent events, computes window features every
`step_s` of simulated time, and publishes anomaly alerts."""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel

from tradewatch.bus.bus import EventBus
from tradewatch.common import topics
from tradewatch.common.clock import seconds
from tradewatch.common.config import MLConfig
from tradewatch.common.schemas import (
    Action,
    Alert,
    BookSnapshot,
    Evidence,
    OrderEvent,
    Pattern,
    Severity,
    Trade,
)
from tradewatch.detection.features import FEATURES, compute_window_features, snapshot_context
from tradewatch.detection.ml.models import AnomalyModels


class MLScorer:
    def __init__(self, bus: EventBus, cfg: MLConfig, models: AnomalyModels) -> None:
        self.bus, self.cfg, self.models = bus, cfg, models
        self.window, self.step = seconds(cfg.window_s), seconds(cfg.step_s)
        self._orders: deque[dict[str, Any]] = deque()
        self._trades: deque[dict[str, Any]] = deque()
        self._snaps: deque[dict[str, Any]] = deque()
        self._place_ts: dict[str, int] = {}
        self._history: dict[str, deque[np.ndarray]] = defaultdict(
            lambda: deque(maxlen=models.seq_len))
        self._last_alert: dict[tuple[str, str], int] = {}
        bus.subscribe(topics.ORDERS, self._on_order)
        bus.subscribe(topics.TRADES, self._on_trade)
        bus.subscribe(topics.BOOK, self._on_book)

    @classmethod
    def from_dir(cls, bus: EventBus, cfg: MLConfig, models_dir: str | Path) -> MLScorer:
        return cls(bus, cfg, AnomalyModels.load(models_dir))

    def _on_order(self, e: BaseModel) -> None:
        assert isinstance(e, OrderEvent)
        self._orders.append(e.model_dump(mode="json"))
        if e.action is Action.NEW:
            self._place_ts[e.order_id] = e.ts

    def _on_trade(self, e: BaseModel) -> None:
        assert isinstance(e, Trade)
        self._trades.append(e.model_dump(mode="json"))

    def _on_book(self, e: BaseModel) -> None:
        assert isinstance(e, BookSnapshot)
        self._snaps.append({"ts": e.ts, "best_bid": e.best_bid, "best_ask": e.best_ask,
                            "bids": e.bids, "asks": e.asks})
        if e.ts >= self.window and e.ts % self.step == 0:
            self._score(e.ts)
            self._prune(e.ts)

    def _score(self, now: int) -> None:
        orders = pd.DataFrame(list(self._orders))
        trades = pd.DataFrame(list(self._trades))
        if orders.empty:
            return
        if trades.empty:
            trades = pd.DataFrame(columns=list(Trade.model_fields))
        ctx = snapshot_context(pd.DataFrame(list(self._snaps)))
        feats = compute_window_features(orders, trades, ctx, self._place_ts,
                                        now - self.window, now)
        if feats.empty:
            return
        z = self.models.zscores(feats)
        if_scores = self.models.iforest_score(z)
        for i, account in enumerate(feats.index):
            hist = self._history[account]
            hist.append(z[i])
            self._maybe_alert(account, "iforest", float(if_scores[i]), feats.iloc[i], z[i], now)
            if len(hist) == self.models.seq_len:
                ae = float(self.models.ae_score(np.concatenate(list(hist))[None, :])[0])
                self._maybe_alert(account, "autoencoder", ae, feats.iloc[i], z[i], now)

    def _maybe_alert(self, account: str, detector: str, score: float, raw: pd.Series,
                     z: np.ndarray, now: int) -> None:
        threshold = self.models.thresholds[detector]
        if score <= threshold:
            return
        key = (account, detector)
        last = self._last_alert.get(key)
        if last is not None and now - last < seconds(self.cfg.cooldown_s):
            return
        self._last_alert[key] = now
        top = np.argsort(-np.abs(z))[:3]  # the 3 features furthest from normal
        metrics = {f"{FEATURES[j]}": round(float(raw.iloc[j]), 3) for j in top}
        metrics |= {f"z_{FEATURES[j]}": round(float(z[j]), 2) for j in top}
        metrics["score_over_threshold"] = round(score / threshold, 3) if threshold else 0.0
        self.bus.publish(topics.ALERTS, Alert(
            created_ts=now, symbol=str(self._orders[-1]["symbol"]), account_id=account,
            pattern=Pattern.ANOMALY, detector=detector, rule_id=None,
            severity=Severity.MEDIUM, score=score, window_start=now - self.window,
            window_end=now, evidence=Evidence(metrics=metrics),
        ))

    def _prune(self, now: int) -> None:
        cutoff = now - self.window - seconds(5)
        for buf in (self._orders, self._trades, self._snaps):
            while buf and buf[0]["ts"] < cutoff:
                buf.popleft()
        if len(self._place_ts) > 50_000:
            self._place_ts = {k: v for k, v in self._place_ts.items() if v >= cutoff - self.window}
