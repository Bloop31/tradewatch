"""The simulated market: clock + matching engine + agents.

Each step (100 ms of simulated time) every agent gets a chance to act, in a
random order. Every event the engine produces is published on the bus, and a
book snapshot is published at the end of each step.
"""

from __future__ import annotations

import random
from collections import deque
from typing import TYPE_CHECKING

from tradewatch.bus.bus import EventBus
from tradewatch.common import topics
from tradewatch.common.clock import NS_PER_MS, SimClock
from tradewatch.common.config import SimConfig
from tradewatch.common.schemas import (
    BookSnapshot,
    Label,
    OrderEvent,
    OrderType,
    Side,
    TimeInForce,
    Trade,
)
from tradewatch.orderbook.engine import MatchingEngine, SubmitResult

if TYPE_CHECKING:
    from tradewatch.sim.agents import Agent


class Market:
    def __init__(self, cfg: SimConfig, bus: EventBus) -> None:
        self.cfg = cfg
        self.bus = bus
        self.rng = random.Random(cfg.seed)
        self.clock = SimClock()
        self.engine = MatchingEngine(cfg.symbol)
        self.agents: list[Agent] = []
        self._by_account: dict[str, Agent] = {}
        self.last_trade_price: int | None = None
        # Hidden 'fair value' that drifts randomly and is pushed by aggressive flow.
        # Market makers quote around it, which is what makes the price move.
        self.fair_value = float(cfg.start_price_ticks)
        self.mids: deque[float] = deque(maxlen=600)  # last 60 s of mids
        self.snapshot: BookSnapshot = self.engine.book.snapshot(0, cfg.symbol)
        self.step_ns = cfg.step_ms * NS_PER_MS

    # ---- wiring --------------------------------------------------------
    def add_agent(self, agent: Agent) -> None:
        self.agents.append(agent)
        for acct in agent.accounts():
            self._by_account[acct] = agent

    # ---- helpers agents use -------------------------------------------
    @property
    def now(self) -> int:
        return self.clock.now

    def reference_price(self) -> int:
        """Mid if both sides exist, else last trade, else the start price."""
        bb, ba = self.engine.book.best_bid(), self.engine.book.best_ask()
        if bb is not None and ba is not None:
            return (bb + ba) // 2
        if self.last_trade_price is not None:
            return self.last_trade_price
        return self.cfg.start_price_ticks

    def median_level_qty(self, side: Side) -> float:
        levels = self.snapshot.bids if side is Side.BUY else self.snapshot.asks
        sizes = sorted(q for _, q in levels[:5])
        if not sizes:
            return float(self.cfg.agents.mm_quote_size)
        return float(sizes[len(sizes) // 2])

    def top5_qty(self, side: Side) -> int:
        levels = self.snapshot.bids if side is Side.BUY else self.snapshot.asks
        return sum(q for _, q in levels[:5])

    def submit(
        self, account_id: str, owner_id: str, side: Side, qty: int, *,
        price_ticks: int | None = None, order_type: OrderType = OrderType.LIMIT,
        tif: TimeInForce = TimeInForce.GTC,
    ) -> SubmitResult:
        res = self.engine.submit(
            ts=self.now, account_id=account_id, owner_id=owner_id, side=side, qty=qty,
            order_type=order_type, price_ticks=price_ticks, tif=tif,
        )
        self._publish(res.events)
        return res

    def cancel(self, order_id: str) -> bool:
        ev = self.engine.cancel(order_id, self.now)
        if ev is None:
            return False
        self._publish([ev])
        return True

    def is_resting(self, order_id: str) -> bool:
        return self.engine.book.get(order_id) is not None

    def emit_label(self, label: Label) -> None:
        self.bus.publish(topics.LABELS, label)

    def _publish(self, events: list[OrderEvent | Trade]) -> None:
        for e in events:
            if isinstance(e, Trade):
                self.last_trade_price = e.price_ticks
                sign = 1 if e.aggressor_side is Side.BUY else -1
                self.fair_value += sign * e.qty * self.cfg.impact_per_lot
                self.bus.publish(topics.TRADES, e)
                for acct in (e.buy_account_id, e.sell_account_id):
                    agent = self._by_account.get(acct)
                    if agent is not None:
                        agent.on_trade(e, acct)
            else:
                self.bus.publish(topics.ORDERS, e)

    # ---- main loop -----------------------------------------------------
    def step(self) -> None:
        self.fair_value += self.rng.gauss(0, self.cfg.fair_value_vol_ticks)
        order = list(self.agents)
        self.rng.shuffle(order)
        for agent in order:
            agent.act(self)
        self.snapshot = self.engine.book.snapshot(self.now, self.cfg.symbol)
        if self.snapshot.mid is not None:
            self.mids.append(self.snapshot.mid)
        self.bus.publish(topics.BOOK, self.snapshot)
        self.clock.advance(self.step_ns)
