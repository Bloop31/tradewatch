# Build guide: type TradeWatch yourself

Type the files **in this order**. Each phase ends with something you can run, so you always
know your code works before moving on. Don't copy-paste: type, then read the "Understand"
notes and answer the interview questions out loud.

Make one git branch per phase (`git switch -c feat/phase-2-orderbook`), commit small
(`feat: add price-time priority matching`), push, open a PR on github.com, merge.

---

## Phase 1: scaffold (30 min)

Type: `pyproject.toml`, `.gitignore`, `.gitattributes`, `.env.example`,
`.github/workflows/ci.yml`, `config/sim.yaml`, `config/rules.yaml`,
`src/tradewatch/__init__.py`, the empty `__init__.py` in every sub-folder,
`src/tradewatch/common/config.py`, `common/clock.py`, `common/topics.py`,
`tests/conftest.py`

Run: `uv sync` then `uv run python -c "from tradewatch.common.config import load_sim_config; print(load_sim_config())"`

Understand:
- Why config lives in YAML but secrets live in `.env`.
- `extra="forbid"`: a typo in YAML fails loudly at start-up.
- Simulated clock: time only moves when we say so, so runs are reproducible.

Interview: *Why not use `time.time()` in the simulator?*

---

## Phase 2: order book and matching engine (2–3 h)

Type: `common/schemas.py`, `orderbook/book.py`, `orderbook/engine.py`, `tests/test_orderbook.py`

Run: `uv run pytest tests/test_orderbook.py`

Understand:
- Price-time priority: best price first, then earliest arrival (deque per price level).
- Why prices are integer ticks (floats break equality).
- Self-trade prevention is per *account*, so two accounts with one owner can still trade.
  That's the gap wash traders use.
- The Hypothesis test throws hundreds of random order sequences at the engine and checks
  invariants: the book is never crossed, and quantity is conserved.

Interview: *What's a crossed book and how does your engine prevent it?* ·
*What is property-based testing and what did it check here?*

---

## Phase 3: simulator (2–3 h)

Type: `bus/bus.py` (needed by the market), `sim/market.py`, `sim/agents.py`,
`sim/manipulators.py`, `sim/factory.py`

Run: write a 10-line script that builds a `Market`, adds `build_agents(cfg)`, calls
`m.step()` 6000 times and prints `bus.published` and the min/max of `m.mids`.

Understand:
- The hidden fair value random walk is what makes the price move; market makers quote around it.
- Hard negatives (`InstitutionalSeller`, `LadderQuoter`, `FrequentPair`): honest behaviour
  that looks suspicious. Without them precision would be fake.
- Each manipulator is a state machine and emits a `Label` (ground truth) per episode.

Interview: *Why do market makers cancel so many orders, and why does that matter for surveillance?*

---

## Phase 4: storage and the pipeline (1–2 h)

Type: `storage/db.py`, `storage/persister.py`, `storage/queries.py`, `detection/cases.py`,
`pipeline.py` (temporarily comment out the RuleEngine/ML/narrator lines),
`cli.py` (only the `run` command for now)

Run: `uv run tradewatch run --duration 120` then open `tradewatch.db` in
"DB Browser for SQLite" or query it with Python.

Understand:
- Pub/sub: the market doesn't know who listens. The `EventBus` Protocol is the "port";
  `InMemoryBus` is one "adapter"; Redis Streams would be another.
- Batching writes (flush once per step) vs a commit per row.
- WAL mode: the dashboard can read while the pipeline writes.

Interview: *Why didn't you use Redis/Kafka?* (Answer: the interface makes it a drop-in
swap; for one process an in-memory bus is simpler and faster. Know what consumer groups
would add: durability, replay, multiple processes.)

---

## Phase 5: rule detectors (2–3 h)

Type: `detection/state.py`, `detection/rules/spoofing.py`, `detection/rules/layering.py`,
`detection/rules/wash.py`, `detection/rule_engine.py`, `tests/test_rules.py`;
un-comment the RuleEngine in `pipeline.py`

Run: `uv run pytest tests/test_rules.py` then `uv run tradewatch run`

Understand:
- Every rule needs a link to an opposite-side trade: that's evidence of intent.
- Deferred checks: wait 1 s after a cancel before judging (heap ordered by due time).
- Layering vs spoofing: many orders across levels vs one big order; layering must be
  ONE-sided (market makers ladder both sides).
- WASH-002 uses round trips + net position ≈ 0 + tight price range.

**Try it yourself:** write the `round_trips` line in `wash.py` before looking.

Interview: *How do you avoid flagging market makers?* · *Why defer the spoofing check?*

---

## Phase 6: ML and evaluation (3–4 h)

Type: `detection/features.py`, `detection/ml/models.py`, `detection/ml/scorer.py`,
`detection/ml/train.py`, `evaluation.py`, `tests/test_pipeline.py`; add `train` and `eval`
to `cli.py`; un-comment the ML scorer in `pipeline.py`

Run: `uv run tradewatch train` then `uv run tradewatch eval --ml`

Understand:
- One feature function for training and live scoring (no training/serving skew).
- Novelty detection: train only on clean runs; threshold = 99th percentile on a *separate*
  clean validation run.
- Isolation Forest (one window) vs autoencoder (a sequence of windows; high reconstruction
  error = unusual).
- Precision per alert, recall per episode. The intensity sweep shows where rules stop working
  and ML still helps.
- Why ML misses wash trades (a feature constant in training is invisible to trees).

Interview: *How did you set the anomaly threshold?* · *Why measure recall per episode?* ·
*What's training/serving skew?*

---

## Phase 7: LLM narratives (2–3 h)

Type: `corpus/*.md`, `narrator/rag/corpus.py`, `narrator/rag/bm25.py`,
`narrator/rag/retriever.py`, `narrator/llm/client.py`, `narrator/prompts.py`,
`narrator/guardrails.py`, `narrator/template.py`, `narrator/service.py`,
`tests/test_narrator.py`; un-comment the narrator in `pipeline.py`

Run: `uv run pytest tests/test_narrator.py` then `uv run tradewatch run --narrate`
(template narratives). Then add your Gemini key to `.env` and run again.

Understand:
- BM25: IDF (rare terms matter more), saturating term frequency, length normalisation.
- Guardrails: schema, echoed pattern/severity, citations must be retrieved chunks, no
  invented numbers; any failure -> template fallback. The LLM can never suppress an alert.
- Why the worker thread never touches the bus or SQLite (queue back to the main thread).
- Token bucket rate limiting for the free tier.

**Try it yourself:** write `BM25.score` from the formula in the docstring.

Interview: *How do you stop the LLM hallucinating a regulation?* · *Why BM25 rather than embeddings here?*

---

## Phase 8: dashboard (1–2 h)

Type: `dashboard/app.py`; add `dashboard` to `cli.py`

Run: terminal 1 `uv run tradewatch run --speed 5 --ml --narrate`;
terminal 2 `uv run tradewatch dashboard`

Understand: `st.fragment(run_every="2s")` re-runs only the live part; read-only SQLite URI.

---

## Phase 9: polish

README results table (from `eval/results.md`), a demo GIF of the dashboard
(ScreenToGif on Windows), check CI is green, pin the repo on your GitHub profile.

## File map

| Folder | What lives there |
|---|---|
| `common/` | schemas (every event), config loading, simulated clock, topic names |
| `orderbook/` | the limit order book and matching engine |
| `sim/` | market loop, honest agents, look-alikes, manipulators |
| `bus/` | EventBus interface + in-memory implementation |
| `storage/` | SQLite schema, batch persister, read helpers |
| `detection/` | market state, rules, case grouping, features, ML |
| `narrator/` | rule corpus, BM25, LLM client, prompt, guardrails, background service |
| `dashboard/` | Streamlit app |
| `pipeline.py` | wires everything together |
| `evaluation.py` | precision/recall/F1, false-positive breakdown, intensity sweep |
| `cli.py` | `tradewatch run / train / eval / dashboard` |
