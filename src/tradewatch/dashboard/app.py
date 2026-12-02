"""Streamlit dashboard: live order book, price chart, case queue and case view.

Run while `tradewatch run --speed 5` is writing to the same SQLite file. The
fragment re-runs every 2 seconds and reads the latest data (WAL mode allows
reading while another process writes).
"""

from __future__ import annotations

import json
import sqlite3

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from tradewatch.common.clock import NS_PER_SECOND
from tradewatch.common.config import Settings

st.set_page_config(page_title="TradeWatch", layout="wide")
DB = st.sidebar.text_input("Database", Settings().db_path)
TICK = st.sidebar.number_input("Rupees per tick", value=0.05)


def query(sql: str, params: tuple[str | int | float, ...] = ()) -> pd.DataFrame:
    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as conn:
        return pd.read_sql_query(sql, conn, params=params)


@st.fragment(run_every="2s")
def live() -> None:
    try:
        snap = query("SELECT * FROM book_snapshots ORDER BY ts DESC LIMIT 1")
    except Exception:
        st.info("No data yet. Start a run: `tradewatch run --speed 5 --narrate`")
        return
    if snap.empty:
        st.info("Waiting for the first snapshot...")
        return
    s = snap.iloc[0]
    now_s = s["ts"] / NS_PER_SECOND
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sim time", f"{now_s:.0f} s")
    c2.metric("Mid", f"Rs {s['mid'] * TICK:.2f}" if pd.notna(s["mid"]) else "-")
    c3.metric("Spread", f"{s['spread_ticks']} ticks" if pd.notna(s["spread_ticks"]) else "-")
    c4.metric("Open cases", int(query("SELECT COUNT(*) n FROM cases")["n"].iloc[0]))

    left, right = st.columns([1, 2])
    with left:
        st.subheader("Order book")
        bids, asks = json.loads(s["bids"]), json.loads(s["asks"])
        ladder = pd.DataFrame(
            [{"bid qty": None, "price": p * TICK, "ask qty": q} for p, q in reversed(asks[:8])]
            + [{"bid qty": q, "price": p * TICK, "ask qty": None} for p, q in bids[:8]])
        st.dataframe(ladder, hide_index=True, width="stretch", height=560)
    with right:
        st.subheader("Price and alerts")
        mids = query("SELECT ts, mid FROM book_snapshots WHERE ts % 1000000000 = 0 ORDER BY ts")
        alerts = query("SELECT created_ts, pattern, account_id FROM alerts")
        fig = go.Figure(go.Scatter(x=mids["ts"] / NS_PER_SECOND, y=mids["mid"] * TICK,
                                   mode="lines", name="mid"))
        if not alerts.empty:
            mid_at = pd.merge_asof(alerts.sort_values("created_ts"), mids, left_on="created_ts",
                                   right_on="ts")
            for pattern, grp in mid_at.groupby("pattern"):
                fig.add_trace(go.Scatter(x=grp["created_ts"] / NS_PER_SECOND,
                                         y=grp["mid"] * TICK, mode="markers", name=str(pattern),
                                         text=grp["account_id"], marker={"size": 10}))
        fig.update_layout(height=520, xaxis_title="sim seconds", yaxis_title="Rs",
                          margin={"t": 10})
        st.plotly_chart(fig, width="stretch")


st.title("TradeWatch: trade surveillance copilot")
live()

st.header("Case queue")
try:
    cases = query("SELECT * FROM cases ORDER BY CASE max_severity WHEN 'HIGH' THEN 0 "
                  "WHEN 'MEDIUM' THEN 1 ELSE 2 END, last_ts DESC")
except Exception:
    cases = pd.DataFrame()
if cases.empty:
    st.write("No cases yet.")
else:
    cases["alerts"] = cases["alert_ids"].map(lambda x: len(json.loads(x)))
    cases["opened_s"] = (cases["opened_ts"] / NS_PER_SECOND).round(1)
    st.dataframe(cases[["case_id", "account_id", "max_severity", "alerts", "opened_s", "status"]],
                 hide_index=True, width="stretch")
    owners = dict(zip(cases["case_id"], cases["account_id"], strict=False))
    choice = str(st.selectbox("Open case", cases["case_id"],
                              format_func=lambda c: f"{c} - {owners[c]}"))
    ids: list[str] = json.loads(str(cases.set_index("case_id").loc[choice, "alert_ids"]))
    marks = ",".join("?" for _ in ids)
    alerts = query(f"SELECT * FROM alerts WHERE alert_id IN ({marks}) ORDER BY created_ts",
                   tuple(ids))
    narr = query(f"SELECT * FROM narratives WHERE alert_id IN ({marks})", tuple(ids))
    for _, a in alerts.iterrows():
        title = (f"{a['severity']} · {a['pattern']} · {a['rule_id'] or a['detector']} · "
                 f"t={a['created_ts'] / NS_PER_SECOND:.1f}s")
        with st.expander(title, expanded=True):
            ev = json.loads(a["evidence"])
            st.write("**Evidence**")
            st.json(ev["metrics"])
            n = narr[narr["alert_id"] == a["alert_id"]]
            if n.empty:
                st.caption("Narrative pending (run with --narrate).")
            else:
                row = n.iloc[0]
                st.write("**Narrative**", "(template fallback)" if row["fallback_used"] else
                         f"({row['model']}, prompt {row['prompt_version']})")
                st.write(row["narrative"])
                for c in json.loads(row["citations"]):
                    st.caption(f"[{c['chunk_id']}] {c['source']} {c['article']}")
