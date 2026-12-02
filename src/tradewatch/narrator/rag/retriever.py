"""Turns an alert into a search query and retrieves the most relevant rule chunks."""

from __future__ import annotations

from tradewatch.common.schemas import Alert, Pattern
from tradewatch.narrator.rag.bm25 import BM25
from tradewatch.narrator.rag.corpus import Chunk

PATTERN_QUERIES = {
    Pattern.SPOOFING: "orders removed before executed change best bid offer false misleading "
                      "signal supply demand price",
    Pattern.LAYERING: "orders overload order book harder identify genuine orders cancelling "
                      "false misleading signal",
    Pattern.WASH_TRADE: "transactions no change beneficial ownership false misleading "
                        "appearance trading reverse positions",
    Pattern.ANOMALY: "false misleading signal supply demand price manipulative",
}

FEATURE_HINTS = {
    "opp_exec_near_cancel": "cancelled orders removed before executed",
    "cancel_rate": "cancelled orders removed",
    "max_size_vs_depth": "order book best bid offer",
    "same_owner_trade_frac": "beneficial ownership",
    "round_trips_top_cp": "reverse positions short period",
    "counterparty_concentration": "appearance of trading",
    "distinct_levels": "overload order book",
}


class Retriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.index = BM25([f"{c.article} {c.text}" for c in chunks])

    def query_for(self, alert: Alert) -> str:
        q = PATTERN_QUERIES[alert.pattern]
        for metric in alert.evidence.metrics:
            q += " " + FEATURE_HINTS.get(metric, "")
        return q

    def retrieve(self, alert: Alert, k: int = 3) -> list[Chunk]:
        return [self.chunks[i] for i, _ in self.index.search(self.query_for(alert), k)]
