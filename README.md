# TradeWatch: AI trade surveillance copilot

A simulated exchange where some traders deliberately manipulate the market (spoofing,
layering, wash trading), a detection engine that flags it in real time, and an LLM that
writes a compliance-ready explanation citing the relevant surveillance rule. Because the
manipulation is injected, every run has ground truth, so detection quality is **measured**,
not claimed.

Everything is synthetic. No real market data, no real trading.

## Architecture

```mermaid
flowchart TB
    subgraph RUN["tradewatch run (one Python process)"]
        AG[Agents: market makers, noise, momentum,<br/>legit look-alikes, manipulators] --> ME[Matching engine<br/>price-time priority]
        ME --> BUS[EventBus]
        BUS --> P[Persister]
        BUS --> R[Rule engine]
        BUS --> ML[ML scorer<br/>Isolation Forest + autoencoder]
        R --> BUS
        ML --> BUS
        BUS --> C[Case grouper]
        BUS --> N[Narrator thread<br/>BM25 RAG + Gemini + guardrails]
    end
    P --> DB[(SQLite, WAL)]
    C --> DB
    N --> DB
    DB --> UI[Streamlit dashboard]
    DB --> EV[Evaluation vs ground truth]
```

**Key ideas:** the detector decides and the LLM only explains; every rule needs a link to an
opposite-side trade (that's what separates manipulation from an honest market maker); the
EventBus is an interface, so Redis Streams can replace it without touching any component.

## Results (seed 303, 10 simulated minutes, 28 injected episodes)

| Detector | Precision | Recall | F1 |
|---|---|---|---|
| SPOOF-001 | 1.00 | 1.00 | 1.00 |
| LAYER-001 | 1.00 | 0.88 | 0.93 |
| WASH-001 (same owner) | 1.00 | 0.83 | 0.91 |
| WASH-002 (collusive, no shared owner) | 0.80 | 0.67 | 0.73 |
| **All rules** | **0.96** | **0.86** | **0.91** |
| Isolation Forest (all patterns) | 0.74 | 0.50 | 0.60 |
| Autoencoder (all patterns) | 0.35 | 0.18 | 0.24 |

**Where ML earns its place: subtle manipulation.**

| Spoof size vs depth | Rules spoof recall | Isolation Forest spoof recall |
|---|---|---|
| 5.0x | 1.00 | 1.00 |
| 3.5x | 1.00 | 1.00 |
| 2.5x | 0.12 | 1.00 |
| 1.5x | 0.00 | 0.88 |

Rules have hard thresholds (size ≥ 3x depth), so they stop seeing spoofs below that.
The Isolation Forest still flags the account because its *combination* of behaviours is
unusual.

**Honest caveats**
- WASH-001 is near-perfect by construction: it uses beneficial-owner data, which real
  surveillance teams have from KYC.
- The ML models catch no wash trades. `same_owner_trade_frac` is always 0 in the clean
  training data, so Isolation Forest never learns to split on it: a feature that never
  varies in training is invisible to tree models. Rules cover this gap.
- Most ML false positives come from deliberately suspicious-looking honest agents
  ("legit look-alikes"), which is the point of including them.

Reproduce: `uv run tradewatch train` then `uv run tradewatch eval --ml` (writes `eval/results.md`).

## Quick start (Windows PowerShell, Python 3.11+ and uv)

```powershell
uv sync                                   # install dependencies
uv run pytest                             # 26 tests
uv run tradewatch train                   # train ML models on clean runs (~1 min)
uv run tradewatch run --ml --narrate      # simulate + detect + narrate -> tradewatch.db
uv run tradewatch dashboard               # open the dashboard
```

Live demo: run `uv run tradewatch run --speed 5 --ml --narrate` in one terminal and
`uv run tradewatch dashboard` in another.

**LLM narratives:** copy `.env.example` to `.env`. With `LLM_PROVIDER=none` you get
deterministic template narratives (fully offline). For Gemini, set `LLM_PROVIDER=gemini`,
`LLM_MODEL` (copy the exact model ID from Google AI Studio) and `GEMINI_API_KEY`.

## Rule corpus

`corpus/` holds **paraphrased summaries** of EU MAR Art. 12 / Annex I and SEBI PFUTP
Regulations 3 and 4, for development. Replace them with official text before relying on
citations (see `corpus/SOURCES.md`).

## Roadmap (v2)

Redis Streams adapter for the EventBus · TimescaleDB + pgvector · FastAPI + React dashboard
· Docker Compose · LSTM autoencoder (PyTorch) · momentum ignition · connection to the
pre-trade risk service (shared `Order` schema).
