"""Narrator service: turns raw alerts into enriched alerts with a narrative.

Runs in a background thread so slow LLM calls never block the simulation:
  main thread: alert -> priority queue (HIGH severity first)
  worker:      retrieve rules -> prompt -> LLM -> guardrails -> (or template)
  main thread: drain() publishes finished narratives on the bus

Only the main thread touches the bus and SQLite, which keeps things thread-safe.
A token bucket limits LLM requests per minute (the Gemini free tier is strict).
"""

from __future__ import annotations

import itertools
import queue
import threading
import time
from pathlib import Path

from pydantic import BaseModel

from tradewatch.bus.bus import EventBus
from tradewatch.common import topics
from tradewatch.common.config import Settings
from tradewatch.common.schemas import Alert, Citation, Narrative, Severity
from tradewatch.narrator.guardrails import validate
from tradewatch.narrator.llm.client import LLMClient, LLMError, make_client
from tradewatch.narrator.prompts import PROMPT_VERSION, build_prompt
from tradewatch.narrator.rag.corpus import Chunk, load_corpus
from tradewatch.narrator.rag.retriever import Retriever
from tradewatch.narrator.template import template_narrative

PRIORITY = {Severity.HIGH: 0, Severity.MEDIUM: 1, Severity.LOW: 2}


class TokenBucket:
    """Allows `rate_per_min` requests per minute, with small bursts."""

    def __init__(self, rate_per_min: float, burst: int = 2) -> None:
        self.rate = rate_per_min / 60.0
        self.capacity = float(burst)
        self.tokens = float(burst)
        self.last = time.monotonic()

    def wait(self) -> None:
        while True:
            now = time.monotonic()
            self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
            self.last = now
            if self.tokens >= 1:
                self.tokens -= 1
                return
            time.sleep((1 - self.tokens) / self.rate)


class Narrator:
    def __init__(self, bus: EventBus, llm: LLMClient | None, retriever: Retriever,
                 rate_per_min: float = 8.0) -> None:
        self.bus, self.llm, self.retriever = bus, llm, retriever
        self.bucket = TokenBucket(rate_per_min)
        self._in: queue.PriorityQueue[tuple[int, int, Alert]] = queue.PriorityQueue()
        self._out: queue.Queue[Narrative] = queue.Queue()
        self._seq = itertools.count()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._work, daemon=True)
        self.rejections: list[tuple[str, list[str]]] = []
        bus.subscribe(topics.ALERTS, self._on_alert)

    @classmethod
    def from_settings(cls, bus: EventBus, settings: Settings,
                      corpus_dir: str | Path = "corpus") -> Narrator:
        return cls(bus, make_client(settings), Retriever(load_corpus(corpus_dir)),
                   settings.llm_requests_per_minute)

    # ---- main thread ---------------------------------------------------
    def start(self) -> None:
        self._thread.start()

    def _on_alert(self, event: BaseModel) -> None:
        assert isinstance(event, Alert)
        self._in.put((PRIORITY[event.severity], next(self._seq), event))

    def drain(self) -> None:
        while True:
            try:
                self.bus.publish(topics.NARRATIVES, self._out.get_nowait())
            except queue.Empty:
                return

    def stop_and_drain(self, timeout_s: float = 120.0) -> None:
        """Finish queued alerts (up to timeout), then publish everything."""
        deadline = time.monotonic() + timeout_s
        while self._in.unfinished_tasks and time.monotonic() < deadline:
            time.sleep(0.1)
        if self._in.unfinished_tasks:  # out of time: template the rest so nothing is lost
            self.llm = None
            while self._in.unfinished_tasks and time.monotonic() < deadline + 30:
                time.sleep(0.05)
        self._stop.set()
        self._thread.join(timeout=5)
        self.drain()

    # ---- worker thread -------------------------------------------------
    def _work(self) -> None:
        while not self._stop.is_set():
            try:
                _, _, alert = self._in.get(timeout=0.2)
            except queue.Empty:
                continue
            self._out.put(self.narrate(alert))
            self._in.task_done()

    def narrate(self, alert: Alert) -> Narrative:
        chunks = self.retriever.retrieve(alert)
        llm = self.llm
        if llm is not None:
            try:
                self.bucket.wait()
                raw = llm.generate_json(build_prompt(alert, chunks))
                out, problems = validate(raw, alert, chunks)
                if out is not None:
                    return self._narrative(alert, chunks, out.evidence_points, out.narrative,
                                           out.citations, llm.name, fallback=False)
                self.rejections.append((alert.alert_id, problems))
            except LLMError as exc:
                self.rejections.append((alert.alert_id, [f"llm error: {exc}"]))
        points, text = template_narrative(alert, chunks)
        return self._narrative(alert, chunks, points, text, [c.chunk_id for c in chunks[:2]],
                               "template", fallback=True)

    @staticmethod
    def _narrative(alert: Alert, chunks: list[Chunk], points: list[str], text: str,
                   cited: list[str], model: str, *, fallback: bool) -> Narrative:
        by_id = {c.chunk_id: c for c in chunks}
        citations = [Citation(chunk_id=c, source=by_id[c].source, article=by_id[c].article,
                              excerpt=by_id[c].text[:200]) for c in cited if c in by_id]
        return Narrative(alert_id=alert.alert_id, pattern=alert.pattern,
                         severity=alert.severity, evidence_points=points, citations=citations,
                         narrative=text, model=model, prompt_version=PROMPT_VERSION,
                         fallback_used=fallback, generated_at=int(time.time()))
