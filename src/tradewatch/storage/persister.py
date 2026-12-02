"""Persister: subscribes to every topic and writes events to SQLite in batches.

Writing one row per event with a commit each time would be very slow. We
buffer rows and flush them once per simulation step instead.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from pydantic import BaseModel

from tradewatch.bus.bus import EventBus
from tradewatch.common import topics
from tradewatch.storage.db import insert_many, to_row

TABLE_FOR_TOPIC = {
    topics.ORDERS: "orders",
    topics.TRADES: "trades",
    topics.BOOK: "book_snapshots",
    topics.LABELS: "labels",
    topics.ALERTS: "alerts",
    topics.NARRATIVES: "narratives",
}


class Persister:
    def __init__(self, conn: sqlite3.Connection, bus: EventBus) -> None:
        self.conn = conn
        self._buffer: dict[str, list[dict[str, Any]]] = {t: [] for t in TABLE_FOR_TOPIC.values()}
        for topic, table in TABLE_FOR_TOPIC.items():
            bus.subscribe(topic, self._make_handler(table))

    def _make_handler(self, table: str):  # type: ignore[no-untyped-def]
        def handle(event: BaseModel) -> None:
            self._buffer[table].append(to_row(event.model_dump(mode="json")))
        return handle

    def flush(self) -> None:
        for table, rows in self._buffer.items():
            insert_many(self.conn, table, rows)
            rows.clear()
        self.conn.commit()
