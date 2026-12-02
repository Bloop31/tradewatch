"""What the detectors know about the market, rebuilt purely from bus events.

Detectors never look inside the matching engine. They only see the same
events a real surveillance system would receive (orders, trades, book
snapshots), and they never see ground-truth labels.
"""

from __future__ import annotations

import statistics
from collections import defaultdict, deque
from dataclasses import dataclass

from tradewatch.common.clock import seconds
from tradewatch.common.schemas import Action, BookSnapshot, OrderEvent, Side, Trade


@dataclass
class OrderState:
    order_id: str
    account_id: str
    owner_id: str
    side: Side
    price_ticks: int | None
    qty: int
    place_ts: int
    filled: int = 0
    cancel_ts: int | None = None
    cancelled_qty: int = 0
    # Market context at the moment the order arrived (from the last snapshot)
    median_level_qty: float = 1.0
    top5_qty: int = 0
    ticks_from_best: int | None = None
    mid_at_place: float | None = None
    imbalance_at_place: float = 0.0
    mid_at_cancel: float | None = None
    imbalance_at_cancel: float = 0.0

    @property
    def fill_ratio(self) -> float:
        return self.filled / self.qty if self.qty else 0.0


@dataclass
class OwnerTrade:
    ts: int
    trade_id: str
    side: Side  # the side THIS owner was on
    qty: int
    price_ticks: int


def level_stats(snap: BookSnapshot, side: Side) -> tuple[float, int, int | None]:
    """(median visible level qty, total qty in top 5 levels, best price) for a side."""
    levels = snap.bids if side is Side.BUY else snap.asks
    sizes = [q for _, q in levels[:5]]
    median = float(statistics.median(sizes)) if sizes else 1.0
    best = levels[0][0] if levels else None
    return median, sum(sizes), best


class MarketState:
    def __init__(self, retention_s: float = 30.0) -> None:
        self.retention = seconds(retention_s)
        self.snapshot: BookSnapshot | None = None
        self.orders: dict[str, OrderState] = {}
        self.orders_by_account: dict[str, deque[str]] = defaultdict(deque)
        self.trades_by_owner: dict[str, deque[OwnerTrade]] = defaultdict(deque)

    def on_order(self, e: OrderEvent) -> OrderState | None:
        if e.action is Action.NEW:
            st = OrderState(e.order_id, e.account_id, e.owner_id, e.side, e.price_ticks,
                            e.qty, e.ts)
            if self.snapshot is not None:
                st.median_level_qty, st.top5_qty, best = level_stats(self.snapshot, e.side)
                if best is not None and e.price_ticks is not None:
                    st.ticks_from_best = abs(e.price_ticks - best)
                st.mid_at_place = self.snapshot.mid
                st.imbalance_at_place = self.snapshot.imbalance_l5
            self.orders[e.order_id] = st
            self.orders_by_account[e.account_id].append(e.order_id)
            return st
        existing = self.orders.get(e.order_id)
        if existing is not None:
            existing.cancel_ts, existing.cancelled_qty = e.ts, e.qty
            if self.snapshot is not None:
                existing.mid_at_cancel = self.snapshot.mid
                existing.imbalance_at_cancel = self.snapshot.imbalance_l5
        return existing

    def on_trade(self, t: Trade) -> None:
        for oid in (t.buy_order_id, t.sell_order_id):
            if (st := self.orders.get(oid)) is not None:
                st.filled += t.qty
        self.trades_by_owner[t.buy_owner_id].append(
            OwnerTrade(t.ts, t.trade_id, Side.BUY, t.qty, t.price_ticks))
        self.trades_by_owner[t.sell_owner_id].append(
            OwnerTrade(t.ts, t.trade_id, Side.SELL, t.qty, t.price_ticks))

    def owner_trades(self, owner_id: str, side: Side, start: int, end: int) -> list[OwnerTrade]:
        return [t for t in self.trades_by_owner.get(owner_id, ())
                if t.side is side and start <= t.ts <= end]

    def recent_account_orders(self, account_id: str, since_ts: int) -> list[OrderState]:
        """Orders placed by the account at or after `since_ts`, newest first.

        Walks the per-account deque from the newest end and stops as soon as it
        reaches older orders, so the cost depends on the window, not on history.
        """
        out: list[OrderState] = []
        for oid in reversed(self.orders_by_account.get(account_id, ())):
            st = self.orders.get(oid)
            if st is None:
                continue
            if st.place_ts < since_ts:
                break
            out.append(st)
        return out

    def prune(self, now: int) -> None:
        """Forget anything older than the retention window."""
        cutoff = now - self.retention
        for ids in self.orders_by_account.values():
            while ids:
                st = self.orders.get(ids[0])
                if st is None:
                    ids.popleft()
                    continue
                done = st.cancel_ts is not None or st.filled >= st.qty
                if st.place_ts < cutoff and done:
                    del self.orders[ids.popleft()]
                else:
                    break  # oldest order is still live; keep it (and everything after)
        for trades in self.trades_by_owner.values():
            while trades and trades[0].ts < cutoff:
                trades.popleft()
