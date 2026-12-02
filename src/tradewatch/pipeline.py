"""Wires every component together and runs the simulation loop.

    Market --> EventBus --> Persister (SQLite)
                       \\-> RuleEngine / MLScorer --> alerts --> CaseGrouper
                                                          \\--> Narrator (background thread)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from tradewatch.bus.bus import InMemoryBus
from tradewatch.common.config import RulesConfig, Settings, SimConfig
from tradewatch.detection.cases import CaseGrouper
from tradewatch.detection.rule_engine import RuleEngine
from tradewatch.sim.factory import build_agents
from tradewatch.sim.market import Market
from tradewatch.storage.db import connect
from tradewatch.storage.persister import Persister


@dataclass
class RunOptions:
    db_path: str | Path = "tradewatch.db"
    use_rules: bool = True
    use_ml: bool = False
    models_dir: str | Path = "models"
    use_narrator: bool = False
    progress: bool = False
    extra: dict[str, str] = field(default_factory=dict)


def run_simulation(
    sim: SimConfig, rules: RulesConfig, opts: RunOptions, settings: Settings | None = None,
) -> InMemoryBus:
    bus = InMemoryBus()
    conn = connect(opts.db_path, fresh=True)
    persister = Persister(conn, bus)
    market = Market(sim, bus)
    agents = build_agents(sim)
    for agent in agents:
        market.add_agent(agent)

    # Store which kind of agent owns each account, for false-positive analysis later.
    kinds = {acct: a.kind for a in agents for acct in a.accounts()}
    info = {"agent_kinds": json.dumps(kinds), "sim_config": sim.model_dump_json(), **opts.extra}
    conn.executemany("INSERT OR REPLACE INTO run_info VALUES (?, ?)", list(info.items()))

    if opts.use_rules:
        RuleEngine(bus, rules, sim.symbol)
    if opts.use_ml:
        from tradewatch.detection.ml.scorer import MLScorer
        MLScorer.from_dir(bus, rules.ml, opts.models_dir)
    cases = CaseGrouper(bus, rules.cases.group_window_s)
    narrator = None
    if opts.use_narrator:
        from tradewatch.narrator.service import Narrator
        narrator = Narrator.from_settings(bus, settings or Settings())
        narrator.start()

    steps = int(sim.duration_s * 1000 / sim.step_ms)
    step_wall = sim.step_ms / 1000 / sim.speed if sim.speed > 0 else 0.0
    for i in range(steps):
        t0 = time.perf_counter()
        market.step()
        if narrator is not None:
            narrator.drain()  # publish finished narratives on the main thread
        persister.flush()
        cases.flush(conn)
        conn.commit()
        if opts.progress and i % 600 == 0:
            print(f"  sim time {i * sim.step_ms / 1000:>6.0f}s  "
                  f"orders={bus.published['md.orders']}  alerts={bus.published['alerts.raw']}")
        if step_wall:
            time.sleep(max(0.0, step_wall - (time.perf_counter() - t0)))

    if narrator is not None:
        narrator.stop_and_drain()
        persister.flush()
    cases.flush(conn)
    conn.commit()
    conn.close()
    return bus
