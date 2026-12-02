"""SQLite storage.

WAL (write-ahead logging) mode lets one process write while other processes
(the Streamlit dashboard) read the same file at the same time.
List-like fields are stored as JSON text.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    event_id TEXT PRIMARY KEY, ts INTEGER, symbol TEXT, order_id TEXT, account_id TEXT,
    owner_id TEXT, action TEXT, side TEXT, order_type TEXT, price_ticks INTEGER, qty INTEGER,
    tif TEXT
);
CREATE INDEX IF NOT EXISTS ix_orders_acct ON orders(account_id, symbol, ts);

CREATE TABLE IF NOT EXISTS trades (
    trade_id TEXT PRIMARY KEY, ts INTEGER, symbol TEXT, price_ticks INTEGER, qty INTEGER,
    buy_order_id TEXT, sell_order_id TEXT, buy_account_id TEXT, sell_account_id TEXT,
    buy_owner_id TEXT, sell_owner_id TEXT, aggressor_side TEXT
);
CREATE INDEX IF NOT EXISTS ix_trades_ts ON trades(ts);

CREATE TABLE IF NOT EXISTS book_snapshots (
    ts INTEGER PRIMARY KEY, symbol TEXT, bids TEXT, asks TEXT, best_bid INTEGER,
    best_ask INTEGER, mid REAL, spread_ticks INTEGER, imbalance_l5 REAL
);

CREATE TABLE IF NOT EXISTS labels (
    episode_id TEXT PRIMARY KEY, pattern TEXT, variant TEXT, symbol TEXT, account_ids TEXT,
    start_ts INTEGER, end_ts INTEGER, order_ids TEXT, trade_ids TEXT
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY, created_ts INTEGER, symbol TEXT, account_id TEXT,
    counterparty_account_id TEXT, pattern TEXT,
    detector TEXT, rule_id TEXT, severity TEXT, score REAL, window_start INTEGER,
    window_end INTEGER, evidence TEXT, status TEXT DEFAULT 'OPEN'
);

CREATE TABLE IF NOT EXISTS narratives (
    alert_id TEXT PRIMARY KEY, pattern TEXT, severity TEXT, evidence_points TEXT,
    citations TEXT, narrative TEXT, model TEXT, prompt_version TEXT, fallback_used INTEGER,
    generated_at INTEGER
);

CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY, account_id TEXT, symbol TEXT, opened_ts INTEGER,
    last_ts INTEGER, alert_ids TEXT, max_severity TEXT, status TEXT
);

CREATE TABLE IF NOT EXISTS run_info (key TEXT PRIMARY KEY, value TEXT);
"""


def connect(path: str | Path, *, fresh: bool = False) -> sqlite3.Connection:
    """Open (and optionally recreate) the database. One connection per thread."""
    p = Path(path)
    if fresh and str(path) != ":memory:":
        for suffix in ("", "-wal", "-shm"):
            Path(f"{p}{suffix}").unlink(missing_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=True, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")  # safe with WAL, much faster
    conn.executescript(SCHEMA)
    return conn


def to_row(model_dump: dict[str, Any]) -> dict[str, Any]:
    """Serialise list/dict fields to JSON and booleans to ints for SQLite."""
    row: dict[str, Any] = {}
    for k, v in model_dump.items():
        if isinstance(v, list | dict):
            row[k] = json.dumps(v)
        elif isinstance(v, bool):
            row[k] = int(v)
        else:
            row[k] = v
    return row


def insert_many(conn: sqlite3.Connection, table: str, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    cols = list(rows[0].keys())
    sql = (f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) "
           f"VALUES ({', '.join('?' for _ in cols)})")
    conn.executemany(sql, [tuple(r[c] for c in cols) for r in rows])
