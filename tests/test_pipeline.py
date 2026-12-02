"""End-to-end: a short seeded run is deterministic and catches injected manipulation."""

import sqlite3
from pathlib import Path

from tradewatch.common.config import load_rules_config, load_sim_config
from tradewatch.evaluation import evaluate_db
from tradewatch.pipeline import RunOptions, run_simulation


def short_run(tmp_path: Path, name: str) -> sqlite3.Connection:
    sim = load_sim_config()
    sim.duration_s = 180
    m = sim.manipulation
    m.spoof_episodes = m.layer_episodes = m.wash_owner_episodes = m.wash_collusive_episodes = 3
    run_simulation(sim, load_rules_config(), RunOptions(db_path=tmp_path / name))
    conn = sqlite3.connect(tmp_path / name)
    conn.row_factory = sqlite3.Row
    return conn


def test_same_seed_same_events(tmp_path: Path) -> None:
    a, b = short_run(tmp_path, "a.db"), short_run(tmp_path, "b.db")
    q = "SELECT ts, account_id, action, side, price_ticks, qty FROM orders ORDER BY rowid"
    assert a.execute(q).fetchall() == b.execute(q).fetchall()


def test_rules_catch_most_injected_episodes(tmp_path: Path) -> None:
    table = evaluate_db(short_run(tmp_path, "c.db")).table.set_index("detector")
    assert table.loc["ALL RULES", "recall"] >= 0.6
    assert table.loc["ALL RULES", "precision"] >= 0.8
