"""Wash trading rules.

WASH-001 (direct): buyer and seller have the same beneficial owner. Real
surveillance teams know ownership from KYC, so this is legitimate, but it
also makes this rule near-perfect by construction. Report it separately.

WASH-002 (pattern): two accounts with DIFFERENT owners trade back and forth
at almost the same price, and neither ends up with a real position. This is
the harder, more interesting rule.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from tradewatch.common.config import WashRuleConfig
from tradewatch.common.schemas import Evidence, Trade


@dataclass
class PairTrade:
    ts: int
    trade_id: str
    buyer: str
    qty: int
    price_ticks: int


def check_direct(trade: Trade) -> Evidence | None:
    if trade.buy_owner_id != trade.sell_owner_id or trade.buy_account_id == trade.sell_account_id:
        return None
    return Evidence(
        metrics={"qty": float(trade.qty), "price_ticks": float(trade.price_ticks),
                 "same_owner": 1.0},
        order_ids=[trade.buy_order_id, trade.sell_order_id],
        trade_ids=[trade.trade_id],
    )


def check_pattern(
    pair: tuple[str, str], trades: deque[PairTrade], cfg: WashRuleConfig,
) -> Evidence | None:
    """`trades` = recent trades between the two accounts in `pair`, oldest first."""
    if len(trades) < 2:
        return None
    volume = sum(t.qty for t in trades)
    if volume < cfg.min_pair_volume:
        return None
    # A "round trip" is a change in who is buying: A buys from B, then B buys from A.
    round_trips = sum(1 for a, b in zip(trades, list(trades)[1:], strict=False)
                      if a.buyer != b.buyer)
    if round_trips < cfg.min_round_trips:
        return None
    prices = [t.price_ticks for t in trades]
    price_range = max(prices) - min(prices)
    if price_range > cfg.max_price_range_ticks:
        return None
    a = pair[0]
    net_a = sum(t.qty if t.buyer == a else -t.qty for t in trades)
    net_over_gross = abs(net_a) / volume  # B's net is exactly -net_a
    if net_over_gross > cfg.max_net_over_gross:
        return None
    return Evidence(
        metrics={
            "pair_trades": float(len(trades)),
            "round_trips": float(round_trips),
            "pair_volume": float(volume),
            "price_range_ticks": float(price_range),
            "net_over_gross": round(net_over_gross, 3),
        },
        trade_ids=[t.trade_id for t in trades],
    )
