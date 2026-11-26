from pathlib import Path

import pytest

from hmarket.sim.config import SimConfig, config_from_dict, config_hash, dump_config, load_config

BASE = Path(__file__).resolve().parent.parent / "configs" / "base.yaml"


def test_defaults():
    cfg = SimConfig()
    assert cfg.n_ticks == 360
    assert cfg.ticks_per_minute == 12
    assert cfg.economy.endowment == 100.0
    assert cfg.economy.cost_ratio == 0.5
    assert cfg.end_warning_minutes is None


def test_base_yaml_matches_defaults():
    assert dump_config(load_config(BASE)) == dump_config(SimConfig())


def test_dotted_override():
    cfg = load_config(BASE, {"channels.ratings_enabled": False})
    assert cfg.channels.ratings_enabled is False


def test_invalid_end_warning_raises():
    with pytest.raises(ValueError):
        SimConfig(end_warning_minutes=30)
    with pytest.raises(ValueError):
        SimConfig(end_warning_minutes=0)


def test_round_trip_and_hash_stable():
    cfg = SimConfig()
    d = dump_config(cfg)
    assert dump_config(config_from_dict(d)) == d
    assert config_hash(cfg) == config_hash(cfg)
    assert len(config_hash(cfg)) == 12

