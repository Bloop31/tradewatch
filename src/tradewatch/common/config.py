"""Typed configuration.

YAML files are parsed into Pydantic models, so a typo in a config key fails
loudly at start-up instead of silently using a default somewhere deep inside.
Secrets come from the environment (.env) via pydantic-settings, never from YAML.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict
from pydantic_settings import BaseSettings, SettingsConfigDict


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AgentsConfig(Strict):
    market_makers: int
    mm_quote_size: int
    mm_levels: int
    mm_half_spread_ticks: int
    mm_requote_prob: float
    noise_traders: int
    noise_trade_prob: float
    noise_size_max: int
    momentum_traders: int
    momentum_lookback_steps: int
    institutional_sellers: int
    ladder_quoters: int
    frequent_pair: bool


class ManipulationConfig(Strict):
    enabled: bool
    spoof_episodes: int
    layer_episodes: int
    wash_owner_episodes: int
    wash_collusive_episodes: int
    spoof_size_multiplier: float
    layer_count: int


class SimConfig(Strict):
    seed: int
    symbol: str
    tick_size_rupees: float
    start_price_ticks: int
    step_ms: int
    duration_s: float
    speed: float
    fair_value_vol_ticks: float
    impact_per_lot: float
    agents: AgentsConfig
    manipulation: ManipulationConfig


class SpoofingRuleConfig(Strict):
    rule_id: str
    size_vs_depth_min: float
    max_ticks_from_best: int
    max_lifetime_s: float
    max_fill_ratio: float
    opposite_exec_grace_s: float
    min_opposite_qty: int
    repeat_window_s: float
    repeat_count_high: int
    mid_move_ticks_high: int


class LayeringRuleConfig(Strict):
    rule_id: str
    window_s: float
    min_orders: int
    min_distinct_levels: int
    ladder_vs_depth_min: float
    cancel_within_s: float
    min_cancelled_frac: float
    max_opposite_order_ratio: float
    imbalance_shift_high: float


class WashRuleConfig(Strict):
    direct_rule_id: str
    pattern_rule_id: str
    cooldown_s: float
    window_s: float
    min_round_trips: int
    max_price_range_ticks: int
    max_net_over_gross: float
    min_pair_volume: int


class CasesConfig(Strict):
    group_window_s: float


class MLConfig(Strict):
    window_s: float
    step_s: float
    seq_len: int
    threshold_percentile: float
    cooldown_s: float


class RulesConfig(Strict):
    spoofing: SpoofingRuleConfig
    layering: LayeringRuleConfig
    wash: WashRuleConfig
    cases: CasesConfig
    ml: MLConfig


class Settings(BaseSettings):
    """Values from environment variables / .env (secrets live here)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: str = "none"
    llm_model: str = ""
    gemini_api_key: str = ""
    llm_requests_per_minute: float = 8.0
    db_path: str = "tradewatch.db"


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping")
    return data


def load_sim_config(path: str | Path = "config/sim.yaml") -> SimConfig:
    return SimConfig.model_validate(_read_yaml(Path(path)))


def load_rules_config(path: str | Path = "config/rules.yaml") -> RulesConfig:
    return RulesConfig.model_validate(_read_yaml(Path(path)))
