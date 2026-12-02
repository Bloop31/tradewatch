"""Phase 1 tests: configs load, typos fail loudly, the clock only moves forward."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from tradewatch.common.clock import SimClock, seconds
from tradewatch.common.config import load_rules_config, load_sim_config


def test_configs_load() -> None:
    sim = load_sim_config()
    rules = load_rules_config()
    assert sim.symbol == "TWX"
    assert rules.spoofing.rule_id == "SPOOF-001"


def test_unknown_config_key_fails(tmp_path: Path) -> None:
    bad = tmp_path / "sim.yaml"
    bad.write_text(Path("config/sim.yaml").read_text() + "\ntypo_key: 1\n")
    with pytest.raises(ValidationError):
        load_sim_config(bad)


def test_clock_only_moves_forward() -> None:
    clock = SimClock()
    clock.advance(seconds(1.5))
    assert clock.now == 1_500_000_000
    with pytest.raises(ValueError):
        clock.advance(-1)
