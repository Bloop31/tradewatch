"""Read helpers that return pandas DataFrames (used by training, eval, dashboard)."""

from __future__ import annotations

import json
import sqlite3

import pandas as pd


def read_table(conn: sqlite3.Connection, table: str, where: str = "",
               params: tuple[str | int | float, ...] = ()) -> pd.DataFrame:
    sql = f"SELECT * FROM {table} {where}"
    return pd.read_sql_query(sql, conn, params=params)


def load_market(conn: sqlite3.Connection) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(orders, trades, book_snapshots) for a whole run."""
    return (read_table(conn, "orders", "ORDER BY ts"),
            read_table(conn, "trades", "ORDER BY ts"),
            read_table(conn, "book_snapshots", "ORDER BY ts"))


def run_info(conn: sqlite3.Connection) -> dict[str, str]:
    return {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM run_info")}


def agent_kinds(conn: sqlite3.Connection) -> dict[str, str]:
    raw = run_info(conn).get("agent_kinds", "{}")
    kinds: dict[str, str] = json.loads(raw)
    return kinds
