from pathlib import Path

import pytest

from hmarket.sim.config import LeverDist, SimConfig, config_from_dict, config_hash, dump_config, load_config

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



def test_yaml_partial_utility_keeps_other_channel_defaults(tmp_path):
    """C1: a YAML that fixes only buyers.utility.omega keeps status/eta/lam at their defaults."""
    import numpy as np

    from hmarket.sim.population import build_population

    p = tmp_path / "omega.yaml"
    p.write_text("buyers:\n  utility:\n    omega: {dist: fixed, value: 0.5}\n")
    cfg = load_config(p)
    assert set(cfg.buyers.utility) == {"theta", "omega", "status", "eta", "lam"}
    buyers = [s for s in build_population(cfg, np.random.default_rng(0)) if s.role == "buyer"]
    assert buyers
    for b in buyers:
        assert b.utility.omega == 0.5
        assert b.utility.status == 0 and b.utility.eta == 0 and b.utility.lam == 2.25


def test_yaml_merge_is_recursive_but_lever_dists_and_params_replace(tmp_path):
    p = tmp_path / "x.yaml"
    p.write_text("network:\n  type: barabasi_albert\n  params: {m: 3}\n"
                 "buyers:\n  utility:\n    theta: {dist: uniform}\n")
    cfg = load_config(p)
    assert cfg.network.params == {"m": 3}
    assert cfg.network.seller_reach == 0.5
    assert cfg.buyers.utility["theta"].dist == "uniform"
    assert cfg.buyers.utility["lam"].value == 2.25


def test_sample_utility_falls_back_to_default_utility():
    import numpy as np

    from hmarket.sim.config import LeverDist
    from hmarket.sim.population import _sample_utility

    u = _sample_utility({"omega": LeverDist("fixed", value=0.5)}, np.random.default_rng(0))
    assert (u.omega, u.status, u.eta, u.lam) == (0.5, 0.0, 0.0, 2.25)
    assert 0.8 <= u.theta <= 1.2


def test_schedule_validation():
    """M2: at_tick must lie in [0, n_ticks); the only trigger is end_warning; exactly one of
    at_tick / on_trigger."""
    from hmarket.sim.config import ScheduleSpec

    SimConfig(schedules=[ScheduleSpec("s0", "markup", 0.5, at_tick=0),
                         ScheduleSpec("s0", "markup", 0.5, at_tick=359)])
    for bad in (dict(at_tick=360), dict(at_tick=-1), dict(on_trigger="midpoint"),
                dict(), dict(at_tick=5, on_trigger="end_warning"), dict(at_tick=2.5)):
        with pytest.raises(ValueError):
            SimConfig(schedules=[ScheduleSpec("s0", "markup", 0.5, **bad)])
    with pytest.raises(ValueError):  # also when loaded from a dict
        config_from_dict({"n_ticks": 24, "schedules": [
            {"target": "s0", "lever": "markup", "value": 0.5, "at_tick": 24}]})


def test_new_defaults():
    cfg = SimConfig()
    assert cfg.economy.stock == 6
    assert cfg.economy.restock_per_minute == 4
    assert cfg.economy.money_risk_aversion == 0.0
    for k in ("facetious_prob", "facetious_scale", "gossip_rate", "sabotage_rate"):
        assert cfg.sellers.levers[k] == LeverDist("beta", 1.0, 9.0)
    assert cfg.llm.model == "qwen2.5:3b-instruct"


def test_yaml_lever_override_keeps_other_defaults(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("sellers:\n  levers:\n    sabotage_rate: {dist: fixed, value: 0.5}\n")
    cfg = load_config(f)
    assert cfg.sellers.levers["sabotage_rate"] == LeverDist("fixed", value=0.5)
    assert cfg.sellers.levers["facetious_prob"] == LeverDist("beta", 1.0, 9.0)


def test_default_lever_dicts_not_shared():
    a, b = SimConfig(), SimConfig()
    a.sellers.levers["gossip_rate"] = LeverDist("fixed", value=1.0)
    assert b.sellers.levers["gossip_rate"] == LeverDist("beta", 1.0, 9.0)


def test_run_length_none_is_n_ticks():
    from hmarket.sim.config import run_length
    assert run_length(SimConfig(n_ticks=120)) == 120


def test_run_length_deterministic_and_in_range():
    from hmarket.sim.config import run_length
    vals = [run_length(SimConfig(seed=s, n_ticks_range=[300, 420])) for s in range(50)]
    assert all(300 <= v <= 420 and v % 12 == 0 for v in vals)
    assert vals == [run_length(SimConfig(seed=s, n_ticks_range=(300, 420))) for s in range(50)]
    assert len(set(vals)) > 1


def test_range_validation():
    from hmarket.sim.config import ScheduleSpec
    for kw in (
        {"n_ticks_range": (301, 420)},
        {"n_ticks_range": (420, 300)},
        {"n_ticks_range": (300, 425)},
        {"n_ticks_range": (0, 120)},
        {"n_ticks_range": (-12, 120)},
        {"n_ticks_range": (120, 240),
         "schedules": [ScheduleSpec("preset:honest", "gossip_rate", 0.5, at_tick=120)]},
        {"n_ticks_range": (120, 240), "end_warning_minutes": 10},
    ):
        with pytest.raises(ValueError):
            SimConfig(**kw)
    cfg = SimConfig(n_ticks_range=[120, 240])
    assert cfg.n_ticks_range == (120, 240)
    assert dump_config(cfg)["n_ticks_range"] == [120, 240]
    assert config_hash(cfg) != config_hash(SimConfig())
