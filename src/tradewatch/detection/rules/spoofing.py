"""SPOOF-001: one large order near the touch, cancelled quickly and mostly
unfilled, while the same owner trades on the OPPOSITE side.

The opposite-side trade is what separates spoofing from an honest trader who
simply changed their mind (see InstitutionalSeller in the simulator).
"""

from __future__ import annotations

from tradewatch.common.clock import NS_PER_SECOND, seconds
from tradewatch.common.config import SpoofingRuleConfig
from tradewatch.common.schemas import Evidence, Side
from tradewatch.detection.state import MarketState, OrderState


def check_spoofing(
    order: OrderState, state: MarketState, cfg: SpoofingRuleConfig,
) -> Evidence | None:
    """Return evidence if `order` (already cancelled) matches the spoofing rule."""
    if order.cancel_ts is None or order.price_ticks is None:
        return None
    size_ratio = order.qty / max(order.median_level_qty, 1.0)
    lifetime_s = (order.cancel_ts - order.place_ts) / NS_PER_SECOND
    if size_ratio < cfg.size_vs_depth_min:
        return None
    if order.ticks_from_best is None or order.ticks_from_best > cfg.max_ticks_from_best:
        return None
    if lifetime_s > cfg.max_lifetime_s or order.fill_ratio >= cfg.max_fill_ratio:
        return None

    opposite = state.owner_trades(
        order.owner_id, order.side.opposite, order.place_ts,
        order.cancel_ts + seconds(cfg.opposite_exec_grace_s),
    )
    opp_qty = sum(t.qty for t in opposite)
    if opp_qty < cfg.min_opposite_qty:
        return None

    # Did the mid move toward the spoof while it rested? (buy spoof -> price up)
    mid_move = 0.0
    if order.mid_at_place is not None and order.mid_at_cancel is not None:
        direction = 1 if order.side is Side.BUY else -1
        mid_move = direction * (order.mid_at_cancel - order.mid_at_place)

    return Evidence(
        metrics={
            "order_qty": float(order.qty),
            "size_vs_median_depth": round(size_ratio, 2),
            "ticks_from_best": float(order.ticks_from_best),
            "lifetime_s": round(lifetime_s, 3),
            "fill_ratio": round(order.fill_ratio, 3),
            "opposite_side_qty": float(opp_qty),
            "mid_move_toward_spoof_ticks": round(mid_move, 2),
            "imbalance_before": round(order.imbalance_at_place, 3),
            "imbalance_during": round(order.imbalance_at_cancel, 3),
        },
        order_ids=[order.order_id],
        trade_ids=[t.trade_id for t in opposite],
    )
