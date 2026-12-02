"""Rule engine: subscribes to market data, runs the rules, publishes alerts.

Checks on a cancelled order are *deferred*: a spoofer may trade on the other
side up to a second AFTER cancelling, so we wait `grace` seconds of simulated
time before judging. Deferred checks sit in a heap ordered by due time and are
run whenever a book snapshot tells us the clock has moved on.
"""

from __future__ import annotations

import heapq
from collections import defaultdict, deque

from pydantic import BaseModel

from tradewatch.bus.bus import EventBus
from tradewatch.common import topics
from tradewatch.common.clock import seconds
from tradewatch.common.config import RulesConfig
from tradewatch.common.schemas import (
    Action,
    Alert,
    BookSnapshot,
    Evidence,
    OrderEvent,
    Pattern,
    Severity,
    Trade,
)
from tradewatch.detection.rules.layering import check_layering
from tradewatch.detection.rules.spoofing import check_spoofing
from tradewatch.detection.rules.wash import PairTrade, check_direct, check_pattern
from tradewatch.detection.state import MarketState


class RuleEngine:
    def __init__(self, bus: EventBus, cfg: RulesConfig, symbol: str) -> None:
        self.bus, self.cfg, self.symbol = bus, cfg, symbol
        self.state = MarketState()
        self._pending: list[tuple[int, int, str]] = []  # (due_ts, seq, order_id)
        self._seq = 0
        self._layered: set[str] = set()  # orders already part of a layering alert
        self._spoof_times: dict[str, deque[int]] = defaultdict(deque)
        self._pair_trades: dict[tuple[str, str], deque[PairTrade]] = defaultdict(deque)
        self._last_wash_alert: dict[tuple[str, str, str], int] = {}
        self.now = 0
        bus.subscribe(topics.ORDERS, self._on_order)
        bus.subscribe(topics.TRADES, self._on_trade)
        bus.subscribe(topics.BOOK, self._on_book)

    # ---- event handlers ------------------------------------------------
    def _on_order(self, event: BaseModel) -> None:
        assert isinstance(event, OrderEvent)
        st = self.state.on_order(event)
        if event.action is Action.CANCEL and st is not None:
            due = event.ts + seconds(self.cfg.spoofing.opposite_exec_grace_s)
            self._seq += 1
            heapq.heappush(self._pending, (due, self._seq, event.order_id))

    def _on_trade(self, event: BaseModel) -> None:
        assert isinstance(event, Trade)
        self.state.on_trade(event)
        self._check_wash(event)

    def _on_book(self, event: BaseModel) -> None:
        assert isinstance(event, BookSnapshot)
        self.now = event.ts
        self.state.snapshot = event
        while self._pending and self._pending[0][0] <= event.ts:
            _, _, oid = heapq.heappop(self._pending)
            self._check_cancelled(oid)
        if event.ts % seconds(1) == 0:
            self.state.prune(event.ts)

    # ---- order-based rules ---------------------------------------------
    def _check_cancelled(self, order_id: str) -> None:
        order = self.state.orders.get(order_id)
        if order is None or order_id in self._layered:
            return
        lc = self.cfg.layering
        ev = check_layering(order, self.state, lc, self._layered)
        if ev is not None:
            self._layered.update(ev.order_ids)
            sev = Severity.HIGH if ev.metrics["imbalance_shift"] >= lc.imbalance_shift_high \
                else Severity.MEDIUM
            places = [self.state.orders[o].place_ts for o in ev.order_ids]
            self._emit(order.account_id, Pattern.LAYERING, lc.rule_id, sev,
                       ev.metrics["ladder_vs_top5_depth"], min(places), self.now, ev)
            return

        sc = self.cfg.spoofing
        ev = check_spoofing(order, self.state, sc)
        if ev is None:
            return
        times = self._spoof_times[order.account_id]
        times.append(self.now)
        while times and times[0] < self.now - seconds(sc.repeat_window_s):
            times.popleft()
        high = len(times) >= sc.repeat_count_high or \
            ev.metrics["mid_move_toward_spoof_ticks"] >= sc.mid_move_ticks_high
        self._emit(order.account_id, Pattern.SPOOFING, sc.rule_id,
                   Severity.HIGH if high else Severity.MEDIUM,
                   ev.metrics["size_vs_median_depth"], order.place_ts, self.now, ev)

    # ---- trade-based rules ---------------------------------------------
    def _check_wash(self, t: Trade) -> None:
        wc = self.cfg.wash
        pair = tuple(sorted((t.buy_account_id, t.sell_account_id)))
        assert len(pair) == 2
        key2: tuple[str, str] = (pair[0], pair[1])

        direct = check_direct(t)
        if direct is not None:
            if self._cooldown_ok(("direct", *key2), t.ts, wc.cooldown_s):
                self._emit(key2[0], Pattern.WASH_TRADE, wc.direct_rule_id, Severity.HIGH,
                           1.0, t.ts, t.ts, direct, counterparty=key2[1])
            return

        trades = self._pair_trades[key2]
        trades.append(PairTrade(t.ts, t.trade_id, t.buy_account_id, t.qty, t.price_ticks))
        while trades and trades[0].ts < t.ts - seconds(wc.window_s):
            trades.popleft()
        ev = check_pattern(key2, trades, wc)
        if ev is not None and self._cooldown_ok(("pattern", *key2), t.ts, wc.cooldown_s):
            self._emit(key2[0], Pattern.WASH_TRADE, wc.pattern_rule_id, Severity.MEDIUM,
                       ev.metrics["round_trips"], trades[0].ts, t.ts, ev, counterparty=key2[1])

    def _cooldown_ok(self, key: tuple[str, str, str], ts: int, cooldown_s: float) -> bool:
        last = self._last_wash_alert.get(key)
        if last is not None and ts - last < seconds(cooldown_s):
            return False
        self._last_wash_alert[key] = ts
        return True

    # ---- output --------------------------------------------------------
    def _emit(
        self, account_id: str, pattern: Pattern, rule_id: str, severity: Severity,
        score: float, start: int, end: int, ev: Evidence,
        counterparty: str | None = None,
    ) -> None:
        alert = Alert(
            created_ts=self.now or end, symbol=self.symbol, account_id=account_id,
            pattern=pattern, detector="rule", rule_id=rule_id, severity=severity,
            score=float(score), window_start=start, window_end=max(end, start), evidence=ev,
            counterparty_account_id=counterparty,
        )
        self.bus.publish(topics.ALERTS, alert)
