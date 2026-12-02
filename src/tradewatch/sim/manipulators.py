"""Manipulator agents. Each one runs scheduled "episodes" and emits a ground-truth
Label for every episode, so we can later measure what the detectors caught.

Each manipulator is a small state machine: idle -> active -> idle.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

from tradewatch.common.clock import seconds
from tradewatch.common.schemas import Label, OrderType, Pattern, Side, TimeInForce, Trade
from tradewatch.sim.agents import Agent, cross_trade, inside_price

if TYPE_CHECKING:
    from tradewatch.sim.market import Market


def schedule(rng: random.Random, n: int, duration_s: float, min_gap_s: float = 25.0) -> list[int]:
    """n episode start times (ns), spread across the run and at least min_gap_s apart."""
    if n <= 0:
        return []
    lo, hi = 20.0, max(21.0, duration_s - 20.0)
    slot = (hi - lo) / n
    starts = []
    for i in range(n):
        jitter = rng.uniform(0, max(0.0, slot - min_gap_s))
        starts.append(seconds(lo + i * slot + jitter))
    return starts


class _Episodic(Agent):
    kind = "manipulator"

    def __init__(self, account_id: str, owner_id: str, starts: list[int],
                 rng: random.Random) -> None:
        super().__init__(account_id, owner_id)
        self.starts = list(starts)
        self.rng = rng
        self.active = False
        self.t0 = 0
        self.order_ids: list[str] = []
        self.trade_ids: list[str] = []

    def _due(self, m: Market) -> bool:
        return bool(self.starts) and m.now >= self.starts[0]

    def _begin(self, m: Market) -> None:
        self.starts.pop(0)
        self.active, self.t0 = True, m.now
        self.order_ids, self.trade_ids = [], []

    def _finish(self, m: Market, pattern: Pattern, accounts: list[str],
                variant: str | None = None) -> None:
        m.emit_label(Label(pattern=pattern, variant=variant, symbol=m.cfg.symbol,
                           account_ids=accounts,
                           start_ts=self.t0, end_ts=m.now, order_ids=self.order_ids,
                           trade_ids=self.trade_ids))
        self.active = False

    def _record(self, m: Market, side: Side, qty: int, price: int | None,
                tif: TimeInForce = TimeInForce.GTC) -> str:
        res = m.submit(self.account_id, self.owner_id, side, qty, price_ticks=price,
                       order_type=OrderType.MARKET if price is None else OrderType.LIMIT,
                       tif=tif)
        oid = res.events[0].order_id  # type: ignore[union-attr]
        self.order_ids.append(oid)
        self.trade_ids += [e.trade_id for e in res.events if isinstance(e, Trade)]
        return oid


class Spoofer(_Episodic):
    """One large order near the touch (fake pressure), a small genuine trade on the
    opposite side while it rests, then cancel the large order."""

    def __init__(self, account_id: str, starts: list[int], rng: random.Random,
                 size_multiplier: float) -> None:
        super().__init__(account_id, account_id, starts, rng)
        self.size_multiplier = size_multiplier
        self.side = Side.BUY
        self.spoof_id = ""
        self.opp_at = self.cancel_at = 0
        self.opp_done = False

    def act(self, m: Market) -> None:
        if not self.active:
            if self._due(m):
                side = self.rng.choice([Side.BUY, Side.SELL])
                best = m.engine.book.best_price(side)
                if best is None:
                    return
                self._begin(m)
                self.side = side
                qty = int(m.median_level_qty(side) * self.size_multiplier)
                price = best - 1 if side is Side.BUY else best + 1  # just behind the touch
                self.spoof_id = self._record(m, side, qty, price)
                self.opp_at = m.now + seconds(self.rng.uniform(0.3, 0.6))
                self.cancel_at = m.now + seconds(self.rng.uniform(1.0, 1.5))
                self.opp_done = False
            return
        if not self.opp_done and m.now >= self.opp_at:
            opp = self.side.opposite
            contra_best = m.engine.book.best_price(self.side)  # we hit the side we spoofed
            if contra_best is not None:
                self._record(m, opp, self.rng.randint(5, 12), contra_best, TimeInForce.IOC)
            self.opp_done = True
        if m.now >= self.cancel_at:
            m.cancel(self.spoof_id)
            self._finish(m, Pattern.SPOOFING, [self.account_id])


class Layerer(_Episodic):
    """A ladder of orders at several price levels on one side, a trade on the
    opposite side while the ladder rests, then cancel the whole ladder."""

    def __init__(self, account_id: str, starts: list[int], rng: random.Random,
                 layer_count: int) -> None:
        super().__init__(account_id, account_id, starts, rng)
        self.layer_count = layer_count
        self.side = Side.BUY
        self.ladder: list[str] = []
        self.opp_at = self.cancel_at = 0
        self.opp_done = False

    def act(self, m: Market) -> None:
        if not self.active:
            if self._due(m):
                side = self.rng.choice([Side.BUY, Side.SELL])
                best = m.engine.book.best_price(side)
                if best is None:
                    return
                self._begin(m)
                self.side = side
                each = max(1, int(m.top5_qty(side) * 2.0 / max(self.layer_count, 1)))
                step = -1 if side is Side.BUY else 1
                self.ladder = [self._record(m, side, each, best + step * (i + 1))
                               for i in range(self.layer_count)]
                self.opp_at = m.now + seconds(self.rng.uniform(0.4, 0.8))
                self.cancel_at = m.now + seconds(self.rng.uniform(1.5, 2.5))
                self.opp_done = False
            return
        if not self.opp_done and m.now >= self.opp_at:
            contra_best = m.engine.book.best_price(self.side)
            if contra_best is not None:
                self._record(m, self.side.opposite, self.rng.randint(5, 12), contra_best,
                             TimeInForce.IOC)
            self.opp_done = True
        if m.now >= self.cancel_at:
            for oid in self.ladder:
                m.cancel(oid)
            self._finish(m, Pattern.LAYERING, [self.account_id])


class WashPair(_Episodic):
    """Two accounts trade back and forth with each other: no real change of
    ownership, just fake volume. `same_owner=True` -> WASH-001 territory;
    `same_owner=False` (collusive, hidden link) -> only WASH-002 can catch it."""

    def __init__(self, account_a: str, account_b: str, *, same_owner: bool,
                 starts: list[int], rng: random.Random) -> None:
        self.variant = "same_owner" if same_owner else "collusive"
        owner_a = "WASH-OWNER" if same_owner else account_a
        super().__init__(account_a, owner_a, starts, rng)
        self.account_b = account_b
        self.owner_b = "WASH-OWNER" if same_owner else account_b
        self.legs_left = 0
        self.next_leg = 0
        self.qty = 0
        self.anchor: int | None = None
        self.a_sells = True

    def accounts(self) -> list[str]:
        return [self.account_id, self.account_b]

    def act(self, m: Market) -> None:
        if not self.active:
            if self._due(m):
                self._begin(m)
                self.legs_left = 2 * self.rng.randint(3, 4)  # even -> net position ~ 0
                self.qty = self.rng.randint(8, 15)
                self.anchor, self.next_leg, self.a_sells = None, m.now, True
            return
        if m.now < self.next_leg:
            return
        inside = inside_price(m)
        if inside is None:
            return  # spread too tight right now; retry next step
        bb, ba = m.engine.book.best_bid(), m.engine.book.best_ask()
        assert bb is not None and ba is not None
        price = self.anchor if self.anchor is not None and bb < self.anchor < ba else inside
        self.anchor = price
        a = (self.account_id, self.owner_id)
        b = (self.account_b, self.owner_b)
        seller, buyer = (a, b) if self.a_sells else (b, a)
        oids, tids = cross_trade(m, seller, buyer, self.qty, price)
        self.order_ids += oids
        self.trade_ids += tids
        self.a_sells = not self.a_sells
        self.legs_left -= 1
        self.next_leg = m.now + seconds(self.rng.uniform(1.0, 2.0))
        if self.legs_left == 0:
            self._finish(m, Pattern.WASH_TRADE, [self.account_id, self.account_b], self.variant)
