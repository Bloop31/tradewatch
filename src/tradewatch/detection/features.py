"""Order-flow features per account per time window.

The SAME function is used for training (offline, from SQLite) and for live
scoring (from in-memory buffers). Using one code path avoids training/serving
skew: the model never sees features computed differently in production.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from tradewatch.common.clock import NS_PER_SECOND, seconds

FEATURES = [
    "n_orders",
    "order_to_trade",
    "cancel_rate",
    "median_lifetime_s",
    "fill_ratio",
    "max_size_vs_depth",
    "mean_ticks_behind_touch",
    "distinct_levels",
    "opp_exec_near_cancel",
    "same_owner_trade_frac",
    "counterparty_concentration",
    "round_trips_top_cp",
    "net_over_gross",
]
# Heavy-tailed counts get log1p before scaling (see ml/models.py)
LOG_FEATURES = ["n_orders", "order_to_trade", "opp_exec_near_cancel", "round_trips_top_cp",
                "max_size_vs_depth"]


def snapshot_context(snaps: pd.DataFrame) -> pd.DataFrame:
    """Reduce raw snapshots to the columns features need: best prices and the
    median visible level size on each side."""
    def median_qty(levels_json: str) -> float:
        levels = json.loads(levels_json) if isinstance(levels_json, str) else levels_json
        sizes = [q for _, q in levels[:5]]
        return float(np.median(sizes)) if sizes else 1.0

    ctx = pd.DataFrame({
        "ts": snaps["ts"].astype("int64"),
        "best_bid": snaps["best_bid"],
        "best_ask": snaps["best_ask"],
        "med_bid": snaps["bids"].map(median_qty),
        "med_ask": snaps["asks"].map(median_qty),
    })
    return ctx.sort_values("ts").reset_index(drop=True)


def trades_long(trades: pd.DataFrame) -> pd.DataFrame:
    """One row per (trade, participant): who traded, which side, with whom."""
    cols = ["ts", "trade_id", "qty", "price_ticks"]
    buy = trades[cols].assign(
        account_id=trades["buy_account_id"], owner_id=trades["buy_owner_id"], side="BUY",
        cp_account=trades["sell_account_id"], cp_owner=trades["sell_owner_id"], signed=trades["qty"])
    sell = trades[cols].assign(
        account_id=trades["sell_account_id"], owner_id=trades["sell_owner_id"], side="SELL",
        cp_account=trades["buy_account_id"], cp_owner=trades["buy_owner_id"],
        signed=-trades["qty"])
    return pd.concat([buy, sell], ignore_index=True).sort_values("ts")


def compute_window_features(
    orders: pd.DataFrame, trades: pd.DataFrame, ctx: pd.DataFrame,
    place_ts: dict[str, int], start: int, end: int,
) -> pd.DataFrame:
    """Features for every account active in [start, end). Index = account_id."""
    window_s = (end - start) / NS_PER_SECOND
    o = orders[(orders["ts"] >= start) & (orders["ts"] < end)]
    new = o[o["action"] == "NEW"]
    # IOC/market remainders are reported as CANCEL but aren't real cancels.
    can = o[(o["action"] == "CANCEL") & (o["tif"] == "GTC")]
    t = trades[(trades["ts"] >= start) & (trades["ts"] < end)]
    tl = trades_long(t) if len(t) else pd.DataFrame(
        columns=["ts", "account_id", "owner_id", "side", "qty", "cp_account", "cp_owner",
                 "signed"])

    accounts = sorted(set(new["account_id"]) | set(tl["account_id"]))
    if not accounts:
        return pd.DataFrame(columns=FEATURES)
    out = pd.DataFrame(index=pd.Index(accounts, name="account_id"))

    n_orders = new.groupby("account_id").size()
    sub_qty = new.groupby("account_id")["qty"].sum()
    n_trades = tl.groupby("account_id").size()
    traded_qty = tl.groupby("account_id")["qty"].sum()
    n_cancels = can.groupby("account_id").size()

    out["n_orders"] = n_orders.reindex(accounts, fill_value=0)
    nt = n_trades.reindex(accounts, fill_value=0)
    out["order_to_trade"] = out["n_orders"] / np.maximum(nt, 1)
    out["cancel_rate"] = n_cancels.reindex(accounts, fill_value=0) / np.maximum(out["n_orders"], 1)
    out["fill_ratio"] = (traded_qty.reindex(accounts, fill_value=0)
                         / np.maximum(sub_qty.reindex(accounts, fill_value=0), 1)).clip(0, 1)

    # Order lifetime: cancel time minus placement time
    if len(can):
        life = (can["ts"] - can["order_id"].map(place_ts)) / NS_PER_SECOND
        med_life = life.groupby(can["account_id"]).median()
    else:
        med_life = pd.Series(dtype=float)
    out["median_lifetime_s"] = med_life.reindex(accounts).fillna(window_s)

    # Size and distance relative to the book at arrival (previous snapshot)
    lim = new[new["order_type"] == "LIMIT"].sort_values("ts")
    if len(lim) and len(ctx):
        m = pd.merge_asof(lim, ctx, on="ts", direction="backward", allow_exact_matches=False)
        is_buy = m["side"] == "BUY"
        med = np.where(is_buy, m["med_bid"], m["med_ask"])
        m["size_vs_depth"] = m["qty"] / np.maximum(np.nan_to_num(med, nan=1.0), 1.0)
        behind = np.where(is_buy, m["best_bid"] - m["price_ticks"], m["price_ticks"] - m["best_ask"])
        m["behind"] = behind
        out["max_size_vs_depth"] = m.groupby("account_id")["size_vs_depth"].max()
        out["mean_ticks_behind_touch"] = m.groupby("account_id")["behind"].mean()
        gtc = m[m["tif"] == "GTC"]
        out["distinct_levels"] = gtc.groupby(["account_id", "side"])["price_ticks"].nunique() \
            .groupby("account_id").max()
    for col in ("max_size_vs_depth", "mean_ticks_behind_touch", "distinct_levels"):
        if col not in out:
            out[col] = 0.0
        out[col] = out[col].fillna(0.0)

    out["opp_exec_near_cancel"] = [
        _opp_exec_near_cancel(can[can["account_id"] == a], tl[tl["account_id"] == a])
        for a in accounts
    ]

    # Counterparty structure (wash-trading signals)
    same_owner, conc, rt, nog = [], [], [], []
    for a in accounts:
        mine = tl[tl["account_id"] == a]
        if mine.empty:
            same_owner.append(0.0)
            conc.append(0.0)
            rt.append(0.0)
            nog.append(1.0)
            continue
        gross = float(mine["qty"].sum())
        same_owner.append(float((mine["cp_owner"] == mine["owner_id"]).mean()))
        by_cp = mine.groupby("cp_account")["qty"].sum()
        conc.append(float(by_cp.max() / gross))
        top = mine[mine["cp_account"] == by_cp.idxmax()]["side"].tolist()
        rt.append(float(sum(1 for x, y in zip(top, top[1:], strict=False) if x != y)))
        nog.append(abs(float(mine["signed"].sum())) / gross)
    out["same_owner_trade_frac"] = same_owner
    out["counterparty_concentration"] = conc
    out["round_trips_top_cp"] = rt
    out["net_over_gross"] = nog
    return out[FEATURES].astype(float)


def _opp_exec_near_cancel(cancels: pd.DataFrame, trades: pd.DataFrame,
                          within_s: float = 2.0) -> float:
    """How many of the account's trades happened within `within_s` of the account
    cancelling an order on the OPPOSITE side. The spoofing/layering fingerprint."""
    if cancels.empty or trades.empty:
        return 0.0
    w = seconds(within_s)
    count = 0
    for side in ("BUY", "SELL"):
        opp = "SELL" if side == "BUY" else "BUY"
        ct = np.sort(cancels[cancels["side"] == opp]["ts"].to_numpy())
        if len(ct) == 0:
            continue
        for ts in trades[trades["side"] == side]["ts"].to_numpy():
            i = np.searchsorted(ct, ts - w)
            if i < len(ct) and ct[i] <= ts + w:
                count += 1
    return float(count)


def sliding_features(
    orders: pd.DataFrame, trades: pd.DataFrame, snaps: pd.DataFrame,
    window_s: float, step_s: float,
) -> pd.DataFrame:
    """Features for every window across a whole run (used for training/eval)."""
    ctx = snapshot_context(snaps)
    new = orders[orders["action"] == "NEW"]
    place_ts = dict(zip(new["order_id"], new["ts"], strict=False))
    end_ts = int(snaps["ts"].max())
    frames = []
    for end in range(seconds(window_s), end_ts + 1, seconds(step_s)):
        f = compute_window_features(orders, trades, ctx, place_ts, end - seconds(window_s), end)
        if len(f):
            frames.append(f.reset_index().assign(window_end=end))
    if not frames:
        return pd.DataFrame(columns=["account_id", "window_end", *FEATURES])
    return pd.concat(frames, ignore_index=True)
