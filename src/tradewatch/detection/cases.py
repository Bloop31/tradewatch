"""Case grouping: analysts work cases, not raw alerts.

All alerts for the same account and symbol that arrive within
`group_window_s` of the previous one are rolled into a single case.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field

from pydantic import BaseModel

from tradewatch.bus.bus import EventBus
from tradewatch.common import topics
from tradewatch.common.clock import seconds
from tradewatch.common.schemas import Alert, Severity, new_id

SEVERITY_RANK = {Severity.LOW: 0, Severity.MEDIUM: 1, Severity.HIGH: 2}


@dataclass
class Case:
    case_id: str
    account_id: str
    symbol: str
    opened_ts: int
    last_ts: int
    alert_ids: list[str] = field(default_factory=list)
    max_severity: Severity = Severity.LOW
    status: str = "OPEN"


class CaseGrouper:
    def __init__(self, bus: EventBus, group_window_s: float) -> None:
        self.window = seconds(group_window_s)
        self.cases: dict[str, Case] = {}
        self._open: dict[tuple[str, str], str] = {}  # (account, symbol) -> case_id
        self._dirty: set[str] = set()
        bus.subscribe(topics.ALERTS, self._on_alert)

    def _on_alert(self, event: BaseModel) -> None:
        assert isinstance(event, Alert)
        key = (event.account_id, event.symbol)
        case_id = self._open.get(key)
        case = self.cases.get(case_id) if case_id else None
        if case is None or event.created_ts - case.last_ts > self.window:
            case = Case(new_id(), event.account_id, event.symbol, event.created_ts,
                        event.created_ts)
            self.cases[case.case_id] = case
            self._open[key] = case.case_id
        case.alert_ids.append(event.alert_id)
        case.last_ts = event.created_ts
        if SEVERITY_RANK[event.severity] > SEVERITY_RANK[case.max_severity]:
            case.max_severity = event.severity
        self._dirty.add(case.case_id)

    def flush(self, conn: sqlite3.Connection) -> None:
        rows = [self.cases[c] for c in self._dirty]
        conn.executemany(
            "INSERT OR REPLACE INTO cases VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [(c.case_id, c.account_id, c.symbol, c.opened_ts, c.last_ts,
              json.dumps(c.alert_ids), c.max_severity.value, c.status) for c in rows],
        )
        self._dirty.clear()
