"""Matching engine.

submit() takes a new order, matches it against the opposite side of the book,
and returns the events that happened, in order: the NEW order event, any
trades, and a CANCEL event for any unfilled remainder that can't rest
(market orders, IOC orders, or self-trade prevention).

Self-trade prevention (STP) works at ACCOUNT level: an order never matches a
resting order from the same account. Two accounts with the same beneficial
owner CAN trade with each other. That gap is exactly what wash traders use,
and why the detector must check owner_id.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tradewatch.common.schemas import (
    Action,
    OrderEvent,
    OrderType,
    Side,
    TimeInForce,
    Trade,
)
from tradewatch.orderbook.book import OrderBook, RestingOrder


@dataclass
class SubmitResult:
    events: list[OrderEvent | Trade] = field(default_factory=list)
    filled_qty: int = 0
    resting: bool = False


class MatchingEngine:
    def __init__(self, symbol: str) -> None:
        self.symbol = symbol
        self.book = OrderBook()
        self._seq = 0

    def next_order_id(self) -> str:
        self._seq += 1
        return f"O{self._seq:08d}"

    def submit(
        self,
        *,
        ts: int,
        account_id: str,
        owner_id: str,
        side: Side,
        qty: int,
        order_type: OrderType = OrderType.LIMIT,
        price_ticks: int | None = None,
        tif: TimeInForce = TimeInForce.GTC,
        order_id: str | None = None,
    ) -> SubmitResult:
        if qty <= 0:
            raise ValueError("qty must be positive")
        if order_type is OrderType.LIMIT and price_ticks is None:
            raise ValueError("limit orders need a price")
        if order_type is OrderType.MARKET:
            price_ticks, tif = None, TimeInForce.IOC

        oid = order_id or self.next_order_id()
        result = SubmitResult()
        result.events.append(
            OrderEvent(
                ts=ts, symbol=self.symbol, order_id=oid, account_id=account_id,
                owner_id=owner_id, action=Action.NEW, side=side, order_type=order_type,
                price_ticks=price_ticks, qty=qty, tif=tif,
            )
        )

        remaining = qty
        contra = side.opposite
        while remaining > 0:
            head = self.book.head(contra)
            if head is None or not self._crosses(side, price_ticks, head.price_ticks):
                break
            if head.account_id == account_id:
                break  # STP: stop matching; the remainder is cancelled below
            fill = min(remaining, head.remaining)
            self.book.reduce_head(contra, fill)
            remaining -= fill
            result.filled_qty += fill
            result.events.append(self._trade(ts, side, oid, account_id, owner_id, head, fill))

        if remaining > 0:
            can_rest = order_type is OrderType.LIMIT and tif is TimeInForce.GTC
            stp_blocked = (h := self.book.head(contra)) is not None and h.account_id == account_id \
                and self._crosses(side, price_ticks, h.price_ticks)
            if can_rest and not stp_blocked:
                assert price_ticks is not None
                self.book.add(RestingOrder(oid, account_id, owner_id, side, price_ticks,
                                           qty, remaining, ts))
                result.resting = True
            else:
                result.events.append(
                    OrderEvent(
                        ts=ts, symbol=self.symbol, order_id=oid, account_id=account_id,
                        owner_id=owner_id, action=Action.CANCEL, side=side,
                        order_type=order_type, price_ticks=price_ticks, qty=remaining, tif=tif,
                    )
                )
        return result

    def cancel(self, order_id: str, ts: int) -> OrderEvent | None:
        order = self.book.remove(order_id)
        if order is None:
            return None  # already filled or cancelled
        return OrderEvent(
            ts=ts, symbol=self.symbol, order_id=order.order_id, account_id=order.account_id,
            owner_id=order.owner_id, action=Action.CANCEL, side=order.side,
            order_type=OrderType.LIMIT, price_ticks=order.price_ticks, qty=order.remaining,
        )

    @staticmethod
    def _crosses(side: Side, limit: int | None, resting_price: int) -> bool:
        if limit is None:  # market order takes any price
            return True
        return limit >= resting_price if side is Side.BUY else limit <= resting_price

    def _trade(
        self, ts: int, side: Side, oid: str, account_id: str, owner_id: str,
        resting: RestingOrder, qty: int,
    ) -> Trade:
        if side is Side.BUY:
            buy = (oid, account_id, owner_id)
            sell = (resting.order_id, resting.account_id, resting.owner_id)
        else:
            buy = (resting.order_id, resting.account_id, resting.owner_id)
            sell = (oid, account_id, owner_id)
        return Trade(
            ts=ts, symbol=self.symbol, price_ticks=resting.price_ticks, qty=qty,
            buy_order_id=buy[0], buy_account_id=buy[1], buy_owner_id=buy[2],
            sell_order_id=sell[0], sell_account_id=sell[1], sell_owner_id=sell[2],
            aggressor_side=side,
        )
