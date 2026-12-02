"""Builds the agent population from the simulator config."""

from __future__ import annotations

import random

from tradewatch.common.config import SimConfig
from tradewatch.sim.agents import (
    Agent,
    FrequentPair,
    InstitutionalSeller,
    LadderQuoter,
    MarketMaker,
    MomentumTrader,
    NoiseTrader,
)
from tradewatch.sim.manipulators import Layerer, Spoofer, WashPair, schedule


def build_agents(cfg: SimConfig) -> list[Agent]:
    a = cfg.agents
    agents: list[Agent] = []
    agents += [MarketMaker(f"MM{i + 1}", a.mm_quote_size, a.mm_levels, a.mm_half_spread_ticks,
                           a.mm_requote_prob) for i in range(a.market_makers)]
    agents += [NoiseTrader(f"NT{i + 1}", a.noise_trade_prob, a.noise_size_max)
               for i in range(a.noise_traders)]
    agents += [MomentumTrader(f"MOM{i + 1}", a.momentum_lookback_steps)
               for i in range(a.momentum_traders)]
    agents += [InstitutionalSeller(f"INST{i + 1}") for i in range(a.institutional_sellers)]
    agents += [LadderQuoter(f"LAD{i + 1}") for i in range(a.ladder_quoters)]
    if a.frequent_pair:
        agents.append(FrequentPair("PAIR-A", "PAIR-B"))

    mc = cfg.manipulation
    if mc.enabled:
        # Separate RNGs per manipulator keep schedules stable when other agents change.
        r = [random.Random(cfg.seed * 1000 + k) for k in range(4)]
        d = cfg.duration_s
        agents.append(Spoofer("SPF1", schedule(r[0], mc.spoof_episodes, d), r[0],
                              mc.spoof_size_multiplier))
        agents.append(Layerer("LYR1", schedule(r[1], mc.layer_episodes, d), r[1],
                              mc.layer_count))
        agents.append(WashPair("WSH-A", "WSH-B", same_owner=True,
                               starts=schedule(r[2], mc.wash_owner_episodes, d), rng=r[2]))
        agents.append(WashPair("COL-A", "COL-B", same_owner=False,
                               starts=schedule(r[3], mc.wash_collusive_episodes, d), rng=r[3]))
    return agents
