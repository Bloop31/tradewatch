"""LAYER-001: a ladder of orders at several price levels on one side, mostly
cancelled within seconds, while the same owner trades on the opposite side.

Spoofing uses one big order; layering spreads the fake size across levels so
that no single order looks large. That's why it needs its own rule.
"""

from __future__ import annotations

from tradewatch.common.clock import seconds
from tradewatch.common.config import LayeringRuleConfig
from tradewatch.common.schemas import Evidence
from tradewatch.detection.state import MarketState, OrderState


def check_layering(
    trigger: OrderState, state: MarketState, cfg: LayeringRuleConfig,
    already_flagged: set[str],
) -> Evidence | None:
    """Look for a ladder around the cancelled `trigger` order."""
    window = seconds(cfg.window_s)
    nearby = [
        o for o in state.recent_account_orders(trigger.account_id, trigger.place_ts - window)
        if o.place_ts <= trigger.place_ts + window and o.price_ticks is not None
        and o.order_id not in already_flagged
    ]
    ladder = [o for o in nearby if o.side is trigger.side]
    if len(ladder) < cfg.min_orders:
        return None
    # Layering is ONE-SIDED pressure. A market maker ladders both sides at once,
    # so a large resting quantity on the other side means "quoting", not layering.
    total_qty = sum(o.qty for o in ladder)
    opposite_qty = sum(o.qty for o in nearby if o.side is not trigger.side)
    if opposite_qty / total_qty > cfg.max_opposite_order_ratio:
        return None
    levels = {o.price_ticks for o in ladder}
    if len(levels) < cfg.min_distinct_levels:
        return None

    first = min(ladder, key=lambda o: o.place_ts)
    last_place = max(o.place_ts for o in ladder)
    ladder_vs_depth = total_qty / max(first.top5_qty, 1)
    if ladder_vs_depth < cfg.ladder_vs_depth_min:
        return None

    deadline = last_place + seconds(cfg.cancel_within_s)
    cancelled_qty = sum(o.cancelled_qty for o in ladder
                        if o.cancel_ts is not None and o.cancel_ts <= deadline)
    cancelled_frac = cancelled_qty / total_qty
    if cancelled_frac < cfg.min_cancelled_frac:
        return None

    last_cancel = max((o.cancel_ts for o in ladder if o.cancel_ts is not None),
                      default=last_place)
    opposite = state.owner_trades(trigger.owner_id, trigger.side.opposite,
                                  first.place_ts, last_cancel + seconds(1))
    if not opposite:
        return None

    imbalance_shift = abs(trigger.imbalance_at_cancel - first.imbalance_at_place)
    return Evidence(
        metrics={
            "ladder_orders": float(len(ladder)),
            "distinct_levels": float(len(levels)),
            "ladder_qty": float(total_qty),
            "ladder_vs_top5_depth": round(ladder_vs_depth, 2),
            "cancelled_frac": round(cancelled_frac, 3),
            "opposite_side_qty": float(sum(t.qty for t in opposite)),
            "opposite_resting_ratio": round(opposite_qty / total_qty, 3),
            "imbalance_shift": round(imbalance_shift, 3),
        },
        order_ids=[o.order_id for o in ladder],
        trade_ids=[t.trade_id for t in opposite],
    )
