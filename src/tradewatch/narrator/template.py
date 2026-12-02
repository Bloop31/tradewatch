"""Deterministic fallback narrative: used when there's no LLM, or the LLM
fails or breaks a guardrail. The alert is never lost because of the LLM."""

from __future__ import annotations

from tradewatch.common.schemas import Alert, Pattern
from tradewatch.narrator.rag.corpus import Chunk

DESCRIPTIONS = {
    Pattern.SPOOFING: "a large order placed near the best price and cancelled within seconds "
                      "while the same owner traded on the opposite side",
    Pattern.LAYERING: "a ladder of orders across several price levels on one side, mostly "
                      "cancelled within seconds, while the same owner traded on the other side",
    Pattern.WASH_TRADE: "repeated trades between related accounts with no real change in "
                        "position",
    Pattern.ANOMALY: "order-flow behaviour that differs strongly from normal trading",
}


def template_narrative(alert: Alert, chunks: list[Chunk]) -> tuple[list[str], str]:
    points = [f"{k.replace('_', ' ')}: {v:g}" for k, v in list(alert.evidence.metrics.items())[:5]]
    who = alert.account_id + (f" and {alert.counterparty_account_id}"
                              if alert.counterparty_account_id else "")
    source = f"rule {alert.rule_id}" if alert.rule_id else f"the {alert.detector} model"
    cites = ", ".join(f"{c.source} {c.article}" for c in chunks[:2]) or "the surveillance rules"
    text = (f"{source} flagged {who} for activity consistent with "
            f"{alert.pattern.value.replace('_', ' ')}: {DESCRIPTIONS[alert.pattern]}. "
            f"Severity {alert.severity.value}. Relevant provisions: {cites}. "
            f"This is an automated alert for analyst review, not a finding of misconduct.")
    return points, text
