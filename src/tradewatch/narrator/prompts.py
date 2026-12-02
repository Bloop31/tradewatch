"""Prompt construction. Versioned so every narrative records which prompt wrote it."""

from __future__ import annotations

import json

from tradewatch.common.schemas import Alert
from tradewatch.narrator.rag.corpus import Chunk

PROMPT_VERSION = "v1"

SYSTEM = """You are a trade surveillance analyst writing an alert summary for a compliance
officer. The alert has ALREADY been raised by an automated detector. Your job is to
EXPLAIN it, not to decide whether it is valid.

Rules:
- Use ONLY the numbers given in the evidence. Do not invent or compute new numbers.
- Cite ONLY the rule chunks provided, by their chunk_id.
- Copy "pattern" and "severity" exactly as given.
- Be factual and neutral: say the activity is "consistent with" a pattern; never say
  someone is guilty.
- 80 to 150 words in "narrative"."""


def build_prompt(alert: Alert, chunks: list[Chunk]) -> str:
    alert_json = {
        "alert_id": alert.alert_id, "pattern": alert.pattern.value,
        "severity": alert.severity.value, "detector": alert.detector, "rule_id": alert.rule_id,
        "account_id": alert.account_id, "counterparty_account_id": alert.counterparty_account_id,
        "evidence": alert.evidence.metrics,
        "n_orders_involved": len(alert.evidence.order_ids),
        "n_trades_involved": len(alert.evidence.trade_ids),
    }
    rules = "\n\n".join(f"[{c.chunk_id}] {c.source} {c.article}:\n{c.text}" for c in chunks)
    schema = {
        "pattern": "string (copy from alert)",
        "severity": "string (copy from alert)",
        "evidence_points": ["3 to 5 short bullet strings, each based on one evidence metric"],
        "citations": ["chunk_id strings from the rule chunks above"],
        "narrative": "string",
    }
    return (f"{SYSTEM}\n\nALERT:\n{json.dumps(alert_json, indent=2)}\n\nRULE CHUNKS:\n{rules}"
            f"\n\nRespond with JSON only, in this shape:\n{json.dumps(schema, indent=2)}")
