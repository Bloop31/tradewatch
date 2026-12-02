"""Command-line entry point.

    tradewatch run         simulate + detect + narrate, writing to SQLite
    tradewatch train       train the ML anomaly models on clean runs
    tradewatch eval        precision / recall / F1 against ground truth (+ sweep)
    tradewatch dashboard   open the Streamlit dashboard
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from tradewatch.common.config import Settings, load_rules_config, load_sim_config


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="tradewatch")
    p.add_argument("--sim-config", default="config/sim.yaml")
    p.add_argument("--rules-config", default="config/rules.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a simulation with live detection")
    r.add_argument("--db", default=None, help="SQLite file (default: DB_PATH from .env)")
    r.add_argument("--seed", type=int, default=None)
    r.add_argument("--duration", type=float, default=None, help="simulated seconds")
    r.add_argument("--speed", type=float, default=None, help="0 = max speed, 1 = real time")
    r.add_argument("--ml", action="store_true", help="also run the ML detectors")
    r.add_argument("--narrate", action="store_true", help="write alert narratives")
    r.add_argument("--clean", action="store_true", help="no manipulators")

    t = sub.add_parser("train", help="train ML anomaly models")
    t.add_argument("--models", default="models")

    e = sub.add_parser("eval", help="evaluate against ground truth")
    e.add_argument("--ml", action="store_true")
    e.add_argument("--models", default="models")
    e.add_argument("--no-sweep", action="store_true")
    e.add_argument("--seed", type=int, default=303)

    sub.add_parser("dashboard", help="open the Streamlit dashboard")
    args = p.parse_args(argv)

    sim = load_sim_config(args.sim_config)
    rules = load_rules_config(args.rules_config)
    settings = Settings()

    if args.cmd == "run":
        from tradewatch.pipeline import RunOptions, run_simulation

        for field, value in (("seed", args.seed), ("duration_s", args.duration),
                             ("speed", args.speed)):
            if value is not None:
                setattr(sim, field, value)
        if args.clean:
            sim.manipulation.enabled = False
        db = args.db or settings.db_path
        print(f"Running {sim.duration_s:.0f}s of simulated trading -> {db}")
        bus = run_simulation(sim, rules, RunOptions(
            db_path=db, use_ml=args.ml, use_narrator=args.narrate, progress=True), settings)
        print(f"Done. {bus.published['md.orders']} order events, "
              f"{bus.published['md.trades']} trades, {bus.published['alerts.raw']} alerts.")
    elif args.cmd == "train":
        from tradewatch.detection.ml.train import train

        train(sim, rules, args.models)
    elif args.cmd == "eval":
        from tradewatch.evaluation import run_evaluation

        res = run_evaluation(sim, rules, seed=args.seed, use_ml=args.ml,
                             models_dir=args.models, sweep=not args.no_sweep)
        print(res.table.to_string(index=False))
        print("\nFull report: eval/results.md")
    elif args.cmd == "dashboard":
        app = Path(__file__).parent / "dashboard" / "app.py"
        return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
