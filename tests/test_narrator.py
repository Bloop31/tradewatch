"""RAG retrieval and LLM guardrails. Uses FakeLLM: no network, no API key."""

import json

from tradewatch.bus.bus import InMemoryBus
from tradewatch.common.schemas import Alert, Evidence, Pattern, Severity
from tradewatch.narrator.guardrails import validate
from tradewatch.narrator.llm.client import FakeLLM
from tradewatch.narrator.rag.bm25 import BM25
from tradewatch.narrator.rag.corpus import load_corpus
from tradewatch.narrator.rag.retriever import Retriever
from tradewatch.narrator.service import Narrator


def make_alert(pattern: Pattern = Pattern.WASH_TRADE) -> Alert:
    return Alert(created_ts=1, symbol="TWX", account_id="W1", counterparty_account_id="W2",
                 pattern=pattern, detector="rule", rule_id="WASH-001", severity=Severity.HIGH,
                 score=1.0, window_start=0, window_end=1,
                 evidence=Evidence(metrics={"qty": 12.0, "same_owner": 1.0}, trade_ids=["t1"]))


def test_bm25_prefers_rare_matching_terms() -> None:
    bm = BM25(["the cat sat on the mat", "beneficial ownership unchanged", "orders orders"])
    assert bm.search("beneficial ownership", k=1)[0][0] == 1


def test_retriever_finds_ownership_rule_for_wash_trades() -> None:
    ids = [c.chunk_id for c in Retriever(load_corpus()).retrieve(make_alert())]
    assert "MAR-ANNEX-I-A-c" in ids


def good_output(alert: Alert, chunk_id: str) -> str:
    return json.dumps({"pattern": alert.pattern.value, "severity": alert.severity.value,
                       "evidence_points": ["Traded 12 lots with a same-owner account"],
                       "citations": [chunk_id], "narrative": "Consistent with wash trading."})


def test_guardrails_accept_valid_output() -> None:
    alert = make_alert()
    chunks = Retriever(load_corpus()).retrieve(alert)
    out, problems = validate(good_output(alert, chunks[0].chunk_id), alert, chunks)
    assert out is not None and problems == []


def test_guardrails_reject_changed_severity_fake_citation_and_invented_number() -> None:
    alert = make_alert()
    chunks = Retriever(load_corpus()).retrieve(alert)
    bad = json.dumps({"pattern": "wash_trade", "severity": "LOW",
                      "evidence_points": ["Traded 999 lots"], "citations": ["MADE-UP-1"],
                      "narrative": "x"})
    out, problems = validate(bad, alert, chunks)
    assert out is None
    assert any("severity" in p for p in problems)
    assert any("unknown citation" in p for p in problems)
    assert any("999" in p for p in problems)


def test_narrator_falls_back_to_template_on_bad_llm_output() -> None:
    n = Narrator(InMemoryBus(), FakeLLM("not json"), Retriever(load_corpus()), 600)
    result = n.narrate(make_alert())
    assert result.fallback_used and result.model == "template" and result.citations


def test_narrator_uses_valid_llm_output() -> None:
    alert = make_alert()
    chunk = Retriever(load_corpus()).retrieve(alert)[0].chunk_id
    n = Narrator(InMemoryBus(), FakeLLM(good_output(alert, chunk)), Retriever(load_corpus()), 600)
    result = n.narrate(alert)
    assert not result.fallback_used and result.model == "fake"
