"""Evaluation against ground truth.

Matching rule: an alert is a TRUE POSITIVE if
  - its account (or wash counterparty) is one of the episode's accounts,
  - its pattern matches the episode (ML "anomaly" alerts match any pattern), and
  - its time window overlaps the episode window, with 1 s tolerance.

Precision is per ALERT (how many alerts were right).
Recall is per EPISODE (how many manipulations got at least one alert).
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from tradewatch.common.clock import seconds
from tradewatch.common.config import RulesConfig, SimConfig
from tradewatch.pipeline import RunOptions, run_simulation
from tradewatch.storage.queries import agent_kinds, read_table

TOLERANCE = seconds(1)


@dataclass
class EvalResult:
    table: pd.DataFrame
    false_positives: pd.DataFrame


def _matches(alert: pd.Series, label: pd.Series) -> bool:
    accounts = set(json.loads(label["account_ids"]))
    if alert["account_id"] not in accounts and alert["counterparty_account_id"] not in accounts:
        return False
    if alert["pattern"] != "anomaly" and alert["pattern"] != label["pattern"]:
        return False
    return bool(alert["window_start"] <= label["end_ts"] + TOLERANCE
                and alert["window_end"] >= label["start_ts"] - TOLERANCE)


def _group_name(alert: pd.Series) -> str:
    if alert["detector"] == "rule":
        return str(alert["rule_id"])
    return str(alert["detector"])


def evaluate_db(conn: sqlite3.Connection) -> EvalResult:
    alerts = read_table(conn, "alerts")
    labels = read_table(conn, "labels")
    kinds = agent_kinds(conn)

    hits: dict[str, set[str]] = {}  # alert_id -> matched episode ids
    for _, a in alerts.iterrows():
        hits[a["alert_id"]] = {lab["episode_id"] for _, lab in labels.iterrows()
                               if _matches(a, lab)}
    alerts["tp"] = alerts["alert_id"].map(lambda x: bool(hits[x]))
    alerts["group"] = alerts.apply(_group_name, axis=1) if len(alerts) else []

    # Which label subset each detector group is responsible for (its recall denominator)
    scopes: dict[str, pd.DataFrame] = {
        "SPOOF-001": labels[labels["pattern"] == "spoofing"],
        "LAYER-001": labels[labels["pattern"] == "layering"],
        "WASH-001": labels[(labels["pattern"] == "wash_trade")
                           & (labels["variant"] == "same_owner")],
        "WASH-002": labels[(labels["pattern"] == "wash_trade")
                           & (labels["variant"] == "collusive")],
    }
    rows = []
    for group, scope in scopes.items():
        rows.append(_row(group, alerts[alerts["group"] == group], scope, hits))
    rule_alerts = alerts[alerts["detector"] == "rule"] if len(alerts) else alerts
    rows.append(_row("ALL RULES", rule_alerts, labels, hits))
    for det in ("iforest", "autoencoder"):
        det_alerts = alerts[alerts["detector"] == det] if len(alerts) else alerts
        if len(det_alerts):
            for pattern in ("spoofing", "layering", "wash_trade"):
                rows.append(_row(f"{det} / {pattern}", det_alerts,
                                 labels[labels["pattern"] == pattern], hits, precision=False))
            rows.append(_row(f"{det} (all)", det_alerts, labels, hits))
    table = pd.DataFrame(rows)

    fp = alerts[~alerts["tp"]] if len(alerts) else alerts
    fp_breakdown = (fp.assign(agent_kind=fp["account_id"].map(kinds).fillna("unknown"))
                    .groupby(["group", "agent_kind"]).size().rename("false_positives")
                    .reset_index()) if len(fp) else pd.DataFrame(
        columns=["group", "agent_kind", "false_positives"])
    return EvalResult(table, fp_breakdown)


def _row(name: str, alerts: pd.DataFrame, scope: pd.DataFrame,
         hits: dict[str, set[str]], precision: bool = True) -> dict[str, object]:
    n_alerts = len(alerts)
    tp = int(alerts["tp"].sum()) if n_alerts else 0
    detected = set().union(*(hits[a] for a in alerts["alert_id"])) if n_alerts else set()
    episodes = set(scope["episode_id"])
    found = len(episodes & detected)
    p = tp / n_alerts if n_alerts else float("nan")
    r = found / len(episodes) if episodes else float("nan")
    f1 = 2 * p * r / (p + r) if precision and n_alerts and episodes and (p + r) else float("nan")
    return {"detector": name, "alerts": n_alerts, "true_pos": tp,
            "precision": round(p, 3) if precision else float("nan"),
            "episodes": len(episodes), "detected": found, "recall": round(r, 3),
            "f1": round(f1, 3)}


SWEEP = [  # (spoof size multiplier, layer count): from blatant to subtle
    (5.0, 5), (3.5, 4), (2.5, 3), (1.5, 3),
]


def intensity_sweep(sim: SimConfig, rules: RulesConfig, seed: int, use_ml: bool,
                    models_dir: str | Path) -> pd.DataFrame:
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for mult, layers in SWEEP:
            cfg = sim.model_copy(deep=True)
            cfg.seed, cfg.speed = seed, 0
            cfg.manipulation.spoof_size_multiplier = mult
            cfg.manipulation.layer_count = layers
            db = Path(tmp) / f"sweep_{mult}_{layers}.db"
            run_simulation(cfg, rules, RunOptions(db_path=db, use_ml=use_ml,
                                                  models_dir=models_dir))
            with sqlite3.connect(db) as conn:
                conn.row_factory = sqlite3.Row
                t = evaluate_db(conn).table.set_index("detector")
            row = {"spoof_size_x": mult, "layer_count": layers,
                   "spoof_recall": t.loc["SPOOF-001", "recall"],
                   "layer_recall": t.loc["LAYER-001", "recall"],
                   "rules_precision": t.loc["ALL RULES", "precision"]}
            if use_ml and "iforest / spoofing" in t.index:
                row["iforest_spoof_recall"] = t.loc["iforest / spoofing", "recall"]
                row["iforest_layer_recall"] = t.loc["iforest / layering", "recall"]
            rows.append(row)
    return pd.DataFrame(rows)


def run_evaluation(sim: SimConfig, rules: RulesConfig, *, seed: int = 303, use_ml: bool,
                   models_dir: str | Path, out_dir: str | Path = "eval",
                   sweep: bool = True) -> EvalResult:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = sim.model_copy(deep=True)
    cfg.seed, cfg.speed = seed, 0
    db = out / "test_run.db"
    run_simulation(cfg, rules, RunOptions(db_path=db, use_ml=use_ml, models_dir=models_dir))
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        result = evaluate_db(conn)

    md = ["# TradeWatch evaluation", "",
          f"Test run: seed {seed}, {cfg.duration_s:.0f} s simulated, ML={'on' if use_ml else 'off'}.",
          "", "## Detection quality", "", result.table.to_markdown(index=False), "",
          "## False positives by agent type", "",
          result.false_positives.to_markdown(index=False) if len(result.false_positives)
          else "No false positives.", ""]
    if sweep:
        sw = intensity_sweep(sim, rules, seed, use_ml, models_dir)
        sw.to_csv(out / "sweep.csv", index=False)
        md += ["## Intensity sweep", "",
               "Recall as the manipulation gets subtler.", "", sw.to_markdown(index=False), ""]
    (out / "results.md").write_text("\n".join(md), encoding="utf-8")
    result.table.to_csv(out / "results.csv", index=False)
    return result
