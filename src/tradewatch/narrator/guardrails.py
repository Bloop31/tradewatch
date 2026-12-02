"""Guardrails on LLM output. The LLM explains; it never decides.

Checks:
1. Output parses into the expected schema (Pydantic).
2. pattern and severity exactly echo the detector's values.
3. Every cited chunk_id was actually retrieved for this alert (no invented laws).
4. Every number in the text appears in the evidence or the cited rules (no invented numbers).
Any violation -> the output is rejected and the template narrative is used instead.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, ValidationError

from tradewatch.common.schemas import Alert
from tradewatch.narrator.rag.corpus import Chunk

NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


class LLMOutput(BaseModel):
    pattern: str
    severity: str
    evidence_points: list[str]
    citations: list[str]
    narrative: str


def allowed_numbers(alert: Alert, chunks: list[Chunk]) -> set[float]:
    nums: set[float] = set()
    for v in alert.evidence.metrics.values():
        nums |= {round(v, 3), round(v, 2), round(v, 1), float(round(v))}
        nums.add(round(v * 100, 1))  # 0.25 may be written as 25%
    nums |= {float(len(alert.evidence.order_ids)), float(len(alert.evidence.trade_ids))}
    for text in [alert.rule_id or "", alert.account_id, alert.counterparty_account_id or ""]:
        nums |= {float(n) for n in NUMBER.findall(text)}
    for c in chunks:
        nums |= {float(n) for n in NUMBER.findall(f"{c.chunk_id} {c.article} {c.text}")}
    return nums


def validate(raw: str, alert: Alert, chunks: list[Chunk]) -> tuple[LLMOutput | None, list[str]]:
    try:
        out = LLMOutput.model_validate_json(raw)
    except ValidationError as exc:
        return None, [f"schema: {exc.errors()[0]['msg']}"]
    problems: list[str] = []
    if out.pattern != alert.pattern.value:
        problems.append(f"pattern changed to {out.pattern!r}")
    if out.severity != alert.severity.value:
        problems.append(f"severity changed to {out.severity!r}")
    retrieved = {c.chunk_id for c in chunks}
    if not out.citations:
        problems.append("no citations")
    for cid in out.citations:
        if cid not in retrieved:
            problems.append(f"unknown citation {cid!r}")
    allowed = allowed_numbers(alert, chunks)
    text = " ".join([out.narrative, *out.evidence_points])
    for n in NUMBER.findall(text):
        value = float(n)
        if not any(abs(value - a) <= 0.011 for a in allowed):
            problems.append(f"number {n} not in evidence")
    return (out if not problems else None), problems
