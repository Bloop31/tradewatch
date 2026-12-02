"""Limit order book with price-time priority.

Each side is a dict of price -> FIFO queue of resting orders, plus a sorted list
of prices so we can find the best price quickly with bisect. Within a price
level, the earliest order is at the front of the deque, so it fills first.
That is "price-time priority": best price first, then earliest arrival.
"""

from __future__ import annotations

import bisect
from collections import deque
from dataclasses import dataclass

from tradewatch.common.schemas import BookSnapshot, Side


@dataclass
class RestingOrder:
    order_id: str
    account_id: str
    owner_id: str
    side: Side
    price_ticks: int
    qty: int  # original size
    remaining: int
    ts: int  # arrival time, breaks ties within a price level


class OrderBook:
    def __init__(self) -> None:
        self._levels: dict[Side, dict[int, deque[RestingOrder]]] = {Side.BUY: {}, Side.SELL: {}}
        # Ascending price lists. Best bid = last element; best ask = first element.
        self._prices: dict[Side, list[int]] = {Side.BUY: [], Side.SELL: []}
        self._index: dict[str, RestingOrder] = {}

    # ---- queries -------------------------------------------------------
    def best_price(self, side: Side) -> int | None:
        prices = self._prices[side]
        if not prices:
            return None
        return prices[-1] if side is Side.BUY else prices[0]

    def best_bid(self) -> int | None:
        return self.best_price(Side.BUY)

    def best_ask(self) -> int | None:
        return self.best_price(Side.SELL)

    def get(self, order_id: str) -> RestingOrder | None:
        return self._index.get(order_id)

    def head(self, side: Side) -> RestingOrder | None:
        """The order that would fill next on this side (best price, earliest time)."""
        price = self.best_price(side)
        if price is None:
            return None
        return self._levels[side][price][0]

    def levels(self, side: Side, depth: int = 10) -> list[tuple[int, int]]:
        """Aggregated (price, total qty) per level, best first."""
        prices = self._prices[side]
        ordered = reversed(prices) if side is Side.BUY else iter(prices)
        out: list[tuple[int, int]] = []
        for price in ordered:
            out.append((price, sum(o.remaining for o in self._levels[side][price])))
            if len(out) == depth:
                break
        return out

    def __len__(self) -> int:
        return len(self._index)

    # ---- mutations -----------------------------------------------------
    def add(self, order: RestingOrder) -> None:
        if order.order_id in self._index:
            raise ValueError(f"duplicate order id {order.order_id}")
        side_levels = self._levels[order.side]
        if order.price_ticks not in side_levels:
            side_levels[order.price_ticks] = deque()
            bisect.insort(self._prices[order.side], order.price_ticks)
        side_levels[order.price_ticks].append(order)
        self._index[order.order_id] = order

    def remove(self, order_id: str) -> RestingOrder | None:
        order = self._index.pop(order_id, None)
        if order is None:
            return None
        queue = self._levels[order.side][order.price_ticks]
        queue.remove(order)
        if not queue:
            self._drop_level(order.side, order.price_ticks)
        return order

    def reduce_head(self, side: Side, qty: int) -> RestingOrder:
        """Fill `qty` from the head order; remove it from the book if fully filled."""
        head = self.head(side)
        if head is None:
            raise ValueError("no resting order to fill")
        if qty > head.remaining:
            raise ValueError("fill larger than resting quantity")
        head.remaining -= qty
        if head.remaining == 0:
            self.remove(head.order_id)
        return head

    def _drop_level(self, side: Side, price: int) -> None:
        del self._levels[side][price]
        prices = self._prices[side]
        prices.pop(bisect.bisect_left(prices, price))

    # ---- market data ---------------------------------------------------
    def snapshot(self, ts: int, symbol: str, depth: int = 10) -> BookSnapshot:
        bids = self.levels(Side.BUY, depth)
        asks = self.levels(Side.SELL, depth)
        bb, ba = self.best_bid(), self.best_ask()
        mid = (bb + ba) / 2 if bb is not None and ba is not None else None
        spread = ba - bb if bb is not None and ba is not None else None
        bid5 = sum(q for _, q in bids[:5])
        ask5 = sum(q for _, q in asks[:5])
        total = bid5 + ask5
        imbalance = (bid5 - ask5) / total if total else 0.0
        return BookSnapshot(
            ts=ts, symbol=symbol, bids=bids, asks=asks, best_bid=bb, best_ask=ba,
            mid=mid, spread_ticks=spread, imbalance_l5=imbalance,
        )
