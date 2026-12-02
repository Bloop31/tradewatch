"""Honest trading agents.

Some of these are deliberately "hard negatives": legitimate behaviour that
looks a bit like manipulation (lots of cancels, big orders that get pulled,
ladders, two accounts that trade together often). Without them, a detector
would score unrealistically well.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from tradewatch.common.clock import seconds
from tradewatch.common.schemas import OrderType, Side, TimeInForce, Trade

if TYPE_CHECKING:
    from tradewatch.sim.market import Market


def inside_price(m: Market) -> int | None:
    """A price strictly inside the spread (no other resting orders there), or None."""
    bb, ba = m.engine.book.best_bid(), m.engine.book.best_ask()
    if bb is None or ba is None or ba - bb < 2:
        return None
    return ba - 1


def cross_trade(m: Market, seller: tuple[str, str], buyer: tuple[str, str], qty: int,
                price: int | None = None) -> tuple[list[str], list[str]]:
    """Make two accounts trade with each other: the seller rests a limit order
    inside the spread, the buyer immediately takes it with an IOC order.
    Returns (order_ids, trade_ids). Seller/buyer are (account_id, owner_id)."""
    px = price if price is not None else inside_price(m)
    if px is None:
        return [], []
    sell = m.submit(seller[0], seller[1], Side.SELL, qty, price_ticks=px)
    buy = m.submit(buyer[0], buyer[1], Side.BUY, qty, price_ticks=px, tif=TimeInForce.IOC)
    sell_id = sell.events[0].order_id  # type: ignore[union-attr]
    if m.is_resting(sell_id):  # not fully taken (should be rare): don't leave it behind
        m.cancel(sell_id)
    order_ids = [sell_id, buy.events[0].order_id]  # type: ignore[union-attr]
    trade_ids = [e.trade_id for e in sell.events + buy.events if isinstance(e, Trade)]
    return order_ids, trade_ids


class Agent(ABC):
    """An agent owns one or more accounts and acts once per step."""

    kind: str = "agent"

    def __init__(self, account_id: str, owner_id: str | None = None) -> None:
        self.account_id = account_id
        self.owner_id = owner_id or account_id
        self.position = 0
        self.open_orders: list[str] = []

    def accounts(self) -> list[str]:
        return [self.account_id]

    @abstractmethod
    def act(self, m: Market) -> None: ...

    def on_trade(self, trade: Trade, account_id: str) -> None:
        self.position += trade.qty if trade.buy_account_id == account_id else -trade.qty

    def place(self, m: Market, side: Side, qty: int, price: int | None = None,
              tif: TimeInForce = TimeInForce.GTC) -> str:
        otype = OrderType.MARKET if price is None else OrderType.LIMIT
        res = m.submit(self.account_id, self.owner_id, side, qty, price_ticks=price,
                       order_type=otype, tif=tif)
        oid = res.events[0].order_id  # type: ignore[union-attr]
        if res.resting:
            self.open_orders.append(oid)
        return oid

    def cancel_all(self, m: Market) -> None:
        for oid in self.open_orders:
            m.cancel(oid)
        self.open_orders.clear()

    def prune(self, m: Market) -> None:
        """Forget orders that are no longer resting (filled)."""
        self.open_orders = [o for o in self.open_orders if m.is_resting(o)]


class MarketMaker(Agent):
    """Quotes both sides and constantly cancels and re-quotes.

    Very high order-to-trade ratio and cancel rate, yet completely legitimate.
    This is the main reason "high cancel rate" alone is a useless spoofing signal.
    """

    kind = "market_maker"

    def __init__(self, account_id: str, size: int, levels: int, half_spread: int,
                 requote_prob: float) -> None:
        super().__init__(account_id)
        self.size, self.levels, self.half_spread = size, levels, half_spread
        self.requote_prob = requote_prob

    def act(self, m: Market) -> None:
        self.prune(m)
        if self.open_orders and m.rng.random() > self.requote_prob:
            return
        self.cancel_all(m)
        skew = -round(self.position / 200)  # lean against inventory
        ref = round(m.fair_value) + skew
        for i in range(self.levels):
            qty = max(1, self.size + m.rng.randint(-10, 10))
            self.place(m, Side.BUY, qty, ref - self.half_spread - i)
            self.place(m, Side.SELL, qty, ref + self.half_spread + i)


class NoiseTrader(Agent):
    """Random market and passive limit orders; cancels stale limits."""

    kind = "noise"

    def __init__(self, account_id: str, prob: float, size_max: int) -> None:
        super().__init__(account_id)
        self.prob, self.size_max = prob, size_max
        self._placed_at: dict[str, int] = {}

    def act(self, m: Market) -> None:
        self.prune(m)
        for oid in list(self.open_orders):
            if m.now - self._placed_at.get(oid, m.now) > seconds(20):
                m.cancel(oid)
                self.open_orders.remove(oid)
        if m.rng.random() > self.prob:
            return
        side = m.rng.choice([Side.BUY, Side.SELL])
        qty = m.rng.randint(1, self.size_max)
        if m.rng.random() < 0.5:
            self.place(m, side, qty)  # market order
        else:
            ref = m.reference_price()
            offset = m.rng.randint(1, 4)
            price = ref - offset if side is Side.BUY else ref + offset
            oid = self.place(m, side, qty, price)
            self._placed_at[oid] = m.now


class MomentumTrader(Agent):
    """Buys after the price has risen, sells after it has fallen."""

    kind = "momentum"

    def __init__(self, account_id: str, lookback: int) -> None:
        super().__init__(account_id)
        self.lookback = lookback

    def act(self, m: Market) -> None:
        if len(m.mids) <= self.lookback or m.rng.random() > 0.03:
            return
        move = m.mids[-1] - m.mids[-1 - self.lookback]
        if abs(move) >= 2 and abs(self.position) < 200:
            self.place(m, Side.BUY if move > 0 else Side.SELL, m.rng.randint(5, 15))


class InstitutionalSeller(Agent):
    """Hard negative for spoofing: rests a big order near the touch and pulls it
    after a few seconds when the price moves away. It never trades the other side."""

    kind = "legit_lookalike"

    def __init__(self, account_id: str) -> None:
        super().__init__(account_id)
        self._order: str | None = None
        self._cancel_at = 0
        self._next = seconds(20)

    def act(self, m: Market) -> None:
        if self._order is not None:
            if m.now >= self._cancel_at:
                m.cancel(self._order)
                self._order = None
                self._next = m.now + seconds(m.rng.uniform(40, 80))
            return
        ba = m.engine.book.best_ask()
        if m.now >= self._next and ba is not None:
            qty = int(m.median_level_qty(Side.SELL) * m.rng.uniform(3.5, 5.0))
            self._order = self.place(m, Side.SELL, qty, ba + m.rng.randint(0, 1))
            self._cancel_at = m.now + seconds(m.rng.uniform(1.0, 1.8))


class LadderQuoter(Agent):
    """Hard negative for layering: posts several levels on one side and leaves
    them resting for a long time, sometimes trading the other side."""

    kind = "legit_lookalike"

    def __init__(self, account_id: str) -> None:
        super().__init__(account_id)
        self._cancel_at = 0
        self._next = seconds(30)

    def act(self, m: Market) -> None:
        self.prune(m)
        if self.open_orders and m.now >= self._cancel_at:
            self.cancel_all(m)
            self._next = m.now + seconds(m.rng.uniform(20, 40))
        if not self.open_orders and m.now >= self._next:
            side = m.rng.choice([Side.BUY, Side.SELL])
            best = m.engine.book.best_price(side)
            if best is None:
                return
            step = -1 if side is Side.BUY else 1
            for i in range(4):
                self.place(m, side, int(m.top5_qty(side) * 0.4), best + step * (i + 1))
            self._cancel_at = m.now + seconds(m.rng.uniform(15, 30))
        if self.open_orders and m.rng.random() < 0.01:
            self.place(m, m.rng.choice([Side.BUY, Side.SELL]), m.rng.randint(2, 8))


class FrequentPair(Agent):
    """Hard negative for collusive wash trading: account A keeps buying from
    account B (different owners). They trade together a lot, but A's position
    genuinely grows, so ownership really changes hands."""

    kind = "legit_lookalike"

    def __init__(self, account_a: str, account_b: str) -> None:
        super().__init__(account_a)
        self.account_b = account_b
        self._next = seconds(15)

    def accounts(self) -> list[str]:
        return [self.account_id, self.account_b]

    def act(self, m: Market) -> None:
        if m.now < self._next:
            return
        if inside_price(m) is None:
            return  # spread too tight this step; try again next step
        qty = m.rng.randint(5, 15)
        seller, buyer = self.account_b, self.account_id
        if m.rng.random() < 0.15:  # occasionally the other direction
            seller, buyer = buyer, seller
        cross_trade(m, (seller, seller), (buyer, buyer), qty)
        self._next = m.now + seconds(m.rng.uniform(3, 8))
