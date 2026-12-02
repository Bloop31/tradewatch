# TradeWatch — Design (v0.3-lite, approved)

> Status: **APPROVED (2 Dec 2026)**. v0.3-lite keeps all of v0.2's detection logic, schemas, evaluation and guardrails, but removes the heavy infrastructure so the project runs with **only Python + uv** (no Docker, no database server, no GPU, no model downloads).
> Locked: Python-only · in-memory event bus · SQLite (WAL) · Streamlit dashboard · Gemini free tier for narratives · BM25 retrieval for RAG · spoofing, layering and wash trading in core scope (momentum ignition is a stretch goal).
> v2 roadmap (after the lite version ships): Redis Streams, TimescaleDB + pgvector, FastAPI + React, Docker Compose. The interfaces below are designed so each one is a drop-in swap.

### Changelog
- **v0.3-lite:** Redis Streams → in-process `EventBus`; TimescaleDB → SQLite in WAL mode; pgvector and sentence-transformers → BM25 over the rule corpus; LSTM autoencoder → scikit-learn MLP autoencoder (LSTM optional if PyTorch is installed later); FastAPI + React → Streamlit; Grafana and Docker dropped.
- **v0.2:** verified rule citations, hard negatives, case grouping, intensity sweep.

---

## 1. Architecture

```mermaid
flowchart TB
    subgraph RUN["tradewatch run — one Python process"]
        subgraph SIM["Market simulator"]
            A1[Market makers] --> ME
            A2[Noise traders] --> ME
            A3[Momentum traders] --> ME
            A5[Legit look-alikes] --> ME
            A4[Manipulators<br/>spoof / layer / wash] --> ME
            ME[Matching engine<br/>price-time priority LOB]
        end
        ME -->|orders, trades, book| BUS[EventBus<br/>in-memory pub/sub]
        A4 -. ground-truth labels .-> BUS
        BUS --> P[Persister]
        BUS --> D[Detection<br/>rules + ML scorer]
        D -->|alerts| BUS
        BUS --> CG[Case grouper]
        BUS --> N[Narrator thread<br/>Gemini + BM25 RAG<br/>rate-limited queue]
    end
    P --> DB[(SQLite file<br/>WAL mode)]
    CG --> DB
    N --> DB
    DB --> UI[Streamlit dashboard<br/>ladder · price chart · case queue · case view]
    DB --> EV[eval/evaluate.py<br/>precision · recall · F1 · sweep]
```

**Key design decisions (be ready to explain these):**

| Decision | Why |
|---|---|
| **Simulated clock, seeded RNG** | The simulator runs on its own clock with a speed factor rather than wall time. A run with seed 42 always produces the same orders, which makes evaluation reproducible and tests deterministic. |
| **Prices as integer ticks** | `price_ticks: int` (e.g. 1 tick = ₹0.05). Float prices break equality checks in the order book (`0.1 + 0.2 != 0.3`). |
| **`EventBus` interface, in-memory implementation** | Components publish and subscribe to named topics (`md.orders`, `md.trades`, `md.book`, `sim.labels`, `alerts.raw`, `alerts.enriched`) through a small `Protocol`. Today it's in-memory dispatch; in v2 a `RedisStreamsBus` implements the same interface and no component changes. This is the *ports and adapters* idea, and it's the answer to "why not Redis?". |
| **SQLite in WAL mode** | It ships with Python, so there's nothing to install. WAL (write-ahead logging) lets the dashboard process read while the pipeline writes. We rejected DuckDB because it's faster for analytics but allows only one process to have a file open for writing, which clashes with a live dashboard reading from another process. |
| **The detector decides; the LLM only explains** | Alerts fire from rules or ML scores alone. The narrator enriches an alert that already exists; if the LLM fails, the alert still shows with a template narrative. This is the main guardrail. |
| **BM25 retrieval** | The rule corpus is ~100 chunks of legal text. Keyword-based BM25 works well on legal wording (exact terms such as "beneficial ownership"), needs no model download, and brute-force search over 100 chunks takes microseconds. You'll implement BM25 yourself (~40 lines), which is a good interview topic. Embeddings or hybrid search are a v2 upgrade. |
| **MLP autoencoder (scikit-learn)** | It learns to reconstruct normal feature sequences; a high reconstruction error means anomalous. Using `MLPRegressor` on flattened sequences of windows avoids a PyTorch install. An LSTM version is an optional upgrade, and comparing the two is a good learning exercise. |
| **Streamlit dashboard** | Pure Python, with auto-refreshing fragments, so you can focus on the ML. React is v2. |
| **Shared `Order` schema** | It uses the same field names as the pre-trade risk service. Later, the pre-trade service can publish accepted orders onto `md.orders`, and TradeWatch can feed flagged accounts back as a restricted list. |

---

## 2. Folder structure

```
tradewatch/
├── CLAUDE.md
├── DESIGN.md
├── README.md
├── pyproject.toml             # uv project; ruff, mypy, pytest config
├── uv.lock
├── .env.example               # GEMINI_API_KEY=, LLM_PROVIDER=gemini, LLM_MODEL=, DB_PATH=
├── .gitignore                 # includes .env, *.db, .venv
├── .gitattributes             # normalise line endings
├── .github/workflows/ci.yml   # ruff + mypy + pytest
├── config/
│   ├── sim.yaml               # agents, counts, seed, speed, manipulation schedule
│   └── rules.yaml             # detection thresholds (rule ids cite SEBI/MAR)
├── corpus/                    # rule texts (chunked for RAG) + SOURCES.md
├── src/tradewatch/
│   ├── common/                # Pydantic schemas, config loader, topics, sim clock
│   ├── orderbook/             # book.py, engine.py (matching, cancels, self-trade prevention)
│   ├── sim/                   # agents/, market.py, labels.py
│   ├── bus/                   # EventBus protocol + InMemoryBus
│   ├── storage/               # SQLite schema, persister, query helpers
│   ├── detection/             # features.py, rules/, ml/ (iforest, autoencoder), cases.py
│   ├── narrator/              # llm/ (client + providers), rag/bm25.py, prompts/, guardrails.py
│   ├── dashboard/             # Streamlit app
│   ├── pipeline.py            # wires all components and runs the loop
│   ├── evaluation.py          # precision/recall/F1, FP breakdown, sweep
│   └── cli.py                 # `tradewatch run | train | eval | dashboard`
├── eval/                     # results.md, results.csv, sweep.csv (written by `tradewatch eval`)
├── tests/                     # mirrors src/ layout
└── docs/learning/             # phase-N.md revision notes
```

**Dependencies (all small pip packages):** numpy, pandas, scikit-learn, pydantic, pydantic-settings, pyyaml, google-genai, streamlit, plotly; dev: pytest, hypothesis, ruff, mypy.

---

## 3. Data schemas

All events are Pydantic models in `tradewatch.common.schemas`. They are published on the EventBus and persisted to SQLite with the same field names. List fields (bids, order_ids, evidence) are stored as JSON text. Index `(account_id, symbol, ts)` on orders and trades.

### Order event: topic `md.orders`, table `orders`
| field | type | notes |
|---|---|---|
| event_id | UUID | |
| ts | int (ns, sim clock) | stored as INTEGER (ns) |
| symbol | str | e.g. `TWX` |
| order_id | str | |
| account_id | str | |
| owner_id | str | beneficial owner; needed for wash-trade detection |
| action | `NEW` \| `CANCEL` \| `MODIFY` | |
| side | `BUY` \| `SELL` | |
| order_type | `LIMIT` \| `MARKET` | |
| price_ticks | int \| null | null for market orders |
| qty | int | remaining qty after MODIFY |
| tif | `GTC` \| `IOC` | |

### Trade: topic `md.trades`, table `trades`
`trade_id, ts, symbol, price_ticks, qty, buy_order_id, sell_order_id, buy_account_id, sell_account_id, buy_owner_id, sell_owner_id, aggressor_side`

### Book snapshot: topic `md.book`, table `book_snapshots`
`ts, symbol, bids: [[price_ticks, qty], …×10], asks: […×10], best_bid, best_ask, mid, spread_ticks, imbalance_l5` (taken every 100 ms of sim time)
`imbalance_l5 = (bid_qty_top5 − ask_qty_top5) / (bid_qty_top5 + ask_qty_top5)`

### Ground-truth label: topic `sim.labels`, table `labels`
`episode_id, pattern (spoofing|layering|wash_trade), symbol, account_ids[], start_ts, end_ts, order_ids[], trade_ids[]`
The manipulator agent emits this *as it executes* the manipulation. The detector never subscribes to this topic.

### Features: table `features` 
`ts (window end), account_id, symbol, window_s` plus the feature columns in §4.4.

### Alert: topic `alerts.raw`, table `alerts`
| field | type |
|---|---|
| alert_id | UUID |
| created_ts | int |
| symbol, account_id | str |
| pattern | `spoofing` \| `layering` \| `wash_trade` \| `anomaly` |
| detector | `rule` \| `iforest` \| `autoencoder` |
| rule_id | str \| null (e.g. `SPOOF-001`) |
| severity | `LOW` \| `MEDIUM` \| `HIGH` |
| score | float |
| window_start, window_end | int |
| evidence | JSON: `{metrics: {...}, order_ids: [], trade_ids: []}` |
| status | `OPEN` \| `ACK` \| `ESCALATED` \| `CLOSED` |

### Narrative: topic `alerts.enriched`, table `alert_narratives`
`alert_id, pattern (echo), severity (echo), evidence_points: [str], citations: [{chunk_id, source, article, excerpt}], narrative, model, prompt_version, fallback_used: bool, generated_at`

### RAG corpus: table `rule_chunks`
Build it from the **official, latest consolidated texts**: the SEBI PFUTP Regulations as amended (the latest amendment came into force on 1 July 2024), EU MAR (Reg. 596/2014) Art. 12 and Annex I, and optionally Delegated Reg. 2016/522 Annex II, which gives detailed practice examples. Record the URL and retrieval date for each file in `corpus/SOURCES.md`. Before Phase 7, check every clause cited in §4 against the downloaded text.
`chunk_id, source (SEBI_PFUTP_2003 | EU_MAR), article, text`. The BM25 index is built in memory at start-up. These are small text files: save the official pages or PDFs yourself and store the extracted text in `corpus/`.

---

## 4. Manipulation patterns and exact detection logic

All thresholds live in `config/rules.yaml`. Numbers below are starting defaults that we'll tune in Phase 5/6.

**The central false-positive trap:** legitimate market makers cancel *most* of their orders and have very high order-to-trade ratios. A rule like "high cancel rate means spoofing" would flag every market maker. Every rule below therefore needs a **link to an opposite-side execution**, because that link is what shows *intent*.

### 4.1 Spoofing (`SPOOF-001`)
**Injected behaviour:** the manipulator places one large order on side S near the touch. That creates fake pressure. While it rests, the manipulator fills a small genuine order on the opposite side, then cancels the large order.

**Fire when, for one account and symbol, all of these hold:**
1. A NEW order `O` on side S with `qty(O) ≥ 3 × median visible qty at the top 5 levels of side S` at placement time
2. `O` sits within 2 ticks of the best price on its side
3. `O` is cancelled within `T_cancel = 2 s` of placement, and `filled_qty(O) / qty(O) < 0.10`
4. The same account (or owner) executes ≥ `q_min = 1 lot` on the **opposite** side within `[place_ts(O), cancel_ts(O) + 1 s]`

**Severity:** MEDIUM for one episode; HIGH for ≥ 3 episodes in 5 min or a mid-price move ≥ 2 ticks toward the spoof while it rested.
**Evidence:** O's size versus depth, lifetime, fill %, the opposite-side trades, and imbalance before, during and after.
**Cites:** EU MAR Art. 12(1)(a), Art. 12(2)(c)(iii) (orders that create a false or misleading signal), Annex I A(f) (orders that change the best bid/offer and are removed before execution); SEBI PFUTP Reg. 4(1), 4(2)(a) (false or misleading appearance of trading).

### 4.2 Layering (`LAYER-001`)
**Injected behaviour:** the manipulator places several orders at multiple price levels on side S (a ladder), trades on the opposite side, then cancels the ladder.

**Fire when, within a window `W = 5 s`, for one account and symbol:**
1. ≥ `L = 4` NEW orders on side S at ≥ 3 **distinct** price levels
2. Combined ladder qty ≥ `1.5 × total visible qty on side S at the top 5 levels`
3. ≥ 80 % of the ladder qty is cancelled unfilled within `T = 3 s` of the last placement
4. An opposite-side execution by the same account or owner happens while the ladder rests

**How it differs from spoofing:** layering uses many orders spread across several price levels, while spoofing uses one large order. If both fire on the same orders, keep LAYER and suppress SPOOF.
**Severity:** HIGH if the ladder shifted `imbalance_l5` by ≥ 0.3, otherwise MEDIUM.
**Cites:** EU MAR Art. 12(2)(c)(ii) (making genuine orders harder to identify, e.g. by overloading the book) and (iii); Annex I A(f); SEBI PFUTP Reg. 4(1), 4(2)(a).

### 4.3 Wash trading (`WASH-001`, `WASH-002`)
**Injected behaviour:** two accounts under the same `owner_id` trade with each other. The matching engine's self-trade prevention works at account level, so this gets past it. That's realistic.

- **WASH-001 (direct):** any trade where `buy_owner_id == sell_owner_id`. Severity HIGH.
- **WASH-002 (collusive pattern, no shared owner):** an account pair (A, B) with ≥ 3 round trips in `W = 60 s`, prices within 1 tick of each other, and the net position change of each account ≤ 10 % of gross volume between them. Severity MEDIUM. This catches collusion where the beneficial-owner link is hidden.

**Cites:** EU MAR Annex I A(c) (no change in beneficial ownership) and A(d) (position reversals in a short period); SEBI PFUTP Reg. 4(2)(a). SEBI regularly charges reversal and non-genuine trades under this clause.

**Be honest about WASH-001 in the README.** Real surveillance teams do know beneficial ownership (through KYC and client codes), so using `owner_id` is legitimate. It also makes WASH-001 close to 100 % by construction. WASH-002 is the real test of detection, so report the two separately.

### 4.4 ML features (per account and symbol; sliding 30 s window, 5 s step)
`n_orders, order_to_trade_ratio, cancel_rate, median_order_lifetime_s, p10_order_lifetime_s, fill_ratio, mean_size_vs_depth, max_size_vs_depth, mean_dist_from_touch_ticks, distinct_levels_same_side, opp_side_exec_after_cancel, imbalance_delta_during_orders, same_owner_trade_frac, counterparty_concentration, round_trips, net_pos_change_over_gross`

- **Isolation Forest:** trained on windows from a **clean** sim run that has no manipulators (novelty detection, so we learn what normal looks like). Threshold = 99th percentile of anomaly score on a clean validation run.
- **Autoencoder:** the input is the last 5 windows per account (13 features each, standardised), flattened to 65 values. A scikit-learn `MLPRegressor` with a 65 → 64 → 16 → 64 → 65 shape is trained to reproduce its input on clean data. An alert fires when reconstruction error is above the 99th percentile of clean-validation error. (Optional: an LSTM version in PyTorch, compared against this.)
- ML alerts get `pattern = anomaly`. The top-3 features by deviation go into the evidence, and the narrator receives them so it can say *which behaviour* looked abnormal.

### 4.5 Hard negatives (legitimate agents that *look* suspicious)
Without these, precision is inflated, because every cancel-heavy account would be a manipulator. The simulator must include:
- **Market makers** that quote both sides, cancel and re-quote constantly, and hedge quickly. They have a high order-to-trade ratio but no linked opposite-side trades on one side of a large order.
- **Institutional sellers** that rest a large order and then genuinely cancel it after the price moves away, with no opposite-side trade.
- **Ladder-quoting agents** that post several levels on one side and leave them resting long enough to get filled.
- **Two unrelated accounts** that happen to trade with each other often, because one is the dominant market maker. They are not round-tripping.

These agents are labelled `legit_lookalike` in the simulation config, so evaluation can report false positives caused by them specifically.

### 4.6 Momentum ignition (stretch goal, after Phase 6)
A burst of aggressive orders moves the mid ≥ X ticks within a short window. The same account then trades in the opposite direction into the reaction. This is harder to label cleanly, which is why it's out of the core scope.

---

## 5. Evaluation (`eval/evaluate.py`)

- **Separate seeded runs:** `train` (clean, for ML fitting), `val` (clean, for thresholds) and `test` (with manipulators, for reported metrics).
- **Matching rule:** an alert is a **true positive** if its account matches one of the episode's accounts, the symbol matches, the pattern matches (or the alert is `anomaly` for ML detectors), and `[window_start, window_end]` overlaps `[start_ts − 1 s, end_ts + 1 s]`.
- **Precision** is measured at alert level (TP alerts / all alerts). **Recall** is measured at episode level (episodes with ≥ 1 matching alert / all episodes). F1 follows from the two.
- **Intensity sweep:** rerun the test with weaker manipulation (spoof size 5× → 3× → 2× depth; layer count 6 → 4 → 3) and plot recall against intensity. A curve that falls off as the manipulation gets subtler is more credible than a single 0.98.
- **False-positive breakdown:** report how many false positives came from each `legit_lookalike` agent type.
- **Output:** a table of detector × pattern plus the sweep chart, written to `eval/results.md`. It goes into the README in Phase 10.

### Case grouping
Analysts work cases, not raw alerts. All alerts on the same account and symbol within 10 minutes roll up into one `case` (table `cases`: `case_id, account_id, symbol, opened_ts, alert_ids[], max_severity, status`). The dashboard queue shows cases, and the narrator writes one summary per case on top of the per-alert narratives.

---


## 6. LLM guardrails (Phase 7)

1. The narrator only consumes alerts that already exist. It has no way to publish on `alerts.raw` and cannot create, suppress or re-score an alert.
2. Output is validated with Pydantic. `pattern` and `severity` must **echo** the detector's values exactly, or the output is rejected.
3. Every citation's `chunk_id` must be one of the retrieved chunks. Unknown citations get rejected, and that blocks invented regulations.
4. Every number in the narrative must appear in `evidence.metrics`. A simple regex check enforces this.
5. If generation fails, times out or fails validation, a deterministic template narrative is used and `fallback_used = true`.
6. The Gemini free tier has tight per-project rate limits (requests per minute and per day), so the narrator uses a queue with a token bucket and exponential backoff, and HIGH-severity alerts go first. Use a current **Flash or Flash-Lite** model, because Pro models aren't on the free tier. Copy the exact model ID from AI Studio into `.env`, since model names change often; Gemini 2.5 models have already been retired. Free-tier prompts may be used by Google to improve its products, which is acceptable only because all data here is synthetic.
7. The prompt is versioned (`prompt_version`) so we can show which prompt produced which narrative.

---


---

## 7. Phases and branches

| # | Branch | Done when |
|---|---|---|
| 0 | — | Python, uv, Git and VS Code ready; project outside OneDrive |
| 1 | `feat/phase-1-scaffold` | uv project, ruff/mypy/pytest pass, CI green, config loader works |
| 2 | `feat/phase-2-orderbook` | Matching engine passes unit and property tests (Hypothesis) |
| 3 | `feat/phase-3-simulator` | A seeded run produces orders, trades, labels and hard negatives; price path looks sane |
| 4 | `feat/phase-4-bus-storage` | `tradewatch run` streams sim → EventBus → SQLite; a second process can read while it writes |
| 5 | `feat/phase-5-rules` | Rule detectors fire on injected episodes; case grouping; first eval table |
| 6 | `feat/phase-6-ml` | Isolation Forest + autoencoder; full eval (per detector × pattern, sweep, FP breakdown) |
| 7 | `feat/phase-7-narrator` | Gemini narratives with BM25 citations; guardrail tests pass (with a mocked LLM) |
| 8 | `feat/phase-8-dashboard` | Streamlit: live ladder, price chart, case queue, case view with evidence and narrative |
| 9 | `feat/phase-9-polish` | README with diagram, demo GIF, results table, one-command start, v2 roadmap |

Commits use conventional types (`feat:`, `fix:`, `test:`, `docs:`, `chore:`, `ci:`). Each branch is merged via a pull request.
