import numpy as np

from hmarket.sim.config import (
    BuyerPopulation, EconomyConfig, LeverDist, ScheduleSpec, SellerPopulation, SimConfig,
)
from hmarket.sim.population import (
    BUYER_LEVERS, LEVER_RANGES, SELLER_LEVERS, build_population, load_presets,
    resolve_schedules, sample_levers,
)


def test_levers_within_ranges():
    rng = np.random.default_rng(0)
    for role, names in (("buyer", BUYER_LEVERS), ("seller", SELLER_LEVERS)):
        for _ in range(50):
            lv = sample_levers(role, {}, None, rng)
            assert set(lv) == set(names)
            for k, v in lv.items():
                lo, hi = LEVER_RANGES[k]
                assert lo <= v <= hi
            if role == "seller":
                assert lv["reprice_cooldown"] == round(lv["reprice_cooldown"])


def test_preset_overrides():
    presets = load_presets()
    lv = sample_levers("seller", {}, presets["honest"], np.random.default_rng(1))
    assert lv["unit_honesty"] == 1 and lv["truthfulness"] == 1 and lv["markup"] == 0.5
    lv = sample_levers("buyer", {"activity": LeverDist("fixed", value=1)}, None, np.random.default_rng(1))
    assert lv["activity"] == 1


def test_ids_and_counts():
    cfg = SimConfig(buyers=BuyerPopulation(n=12))
    specs = build_population(cfg, np.random.default_rng(0))
    ids = [s.agent_id for s in specs]
    assert ids[:12] == [f"b{i:02d}" for i in range(12)]
    assert ids[12:] == [f"s{i}" for i in range(5)]
    assert all(s.utility is not None for s in specs[:12])
    assert 0.8 <= specs[0].utility.theta <= 1.2 and specs[0].utility.lam == 2.25


def test_cost_is_ratio_of_mean():
    cfg = SimConfig(economy=EconomyConfig(cost_ratio=0.4))
    for s in build_population(cfg, np.random.default_rng(0))[-5:]:
        assert abs(s.cost - 0.4 * s.value_mean) < 1e-12


def test_preset_value_dist_override():
    cfg = SimConfig(sellers=SellerPopulation(presets=["always_cheat", None, None, None, None]))
    specs = build_population(cfg, np.random.default_rng(0))
    s0 = next(s for s in specs if s.agent_id == "s0")
    assert s0.value_dist == {"type": "normal", "mu": 4, "sigma": 1.5}
    assert s0.value_mean < 5
    assert s0.levers["markup"] == 0.8


def test_schedule_preset_expansion():
    cfg = SimConfig(
        sellers=SellerPopulation(presets=["build_then_milk", None, "build_then_milk", None, None]),
        schedules=[
            ScheduleSpec("preset:build_then_milk", "truthfulness", 0.0, at_tick=100),
            ScheduleSpec("s1", "markup", 0.9, on_trigger="end_warning"),
        ],
    )
    specs = build_population(cfg, np.random.default_rng(0))
    res = resolve_schedules(cfg, specs)
    assert [a for a, _ in res] == ["s0", "s2", "s1"]


def test_llm_ids_kind():
    cfg = SimConfig(
        buyers=BuyerPopulation(n=4, llm_ids=["b01"]), sellers=SellerPopulation(llm_ids=["s2"])
    )
    kinds = {s.agent_id: s.kind for s in build_population(cfg, np.random.default_rng(0))}
    assert kinds["b01"] == "llm" and kinds["s2"] == "llm"
    assert kinds["b00"] == "lever" and kinds["s0"] == "lever"


def test_load_presets_independent_of_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert "honest" in load_presets()


# --------------------------------------------------------------------------- final fix wave
def test_unknown_lever_keys_rejected():
    """M1: a typo'd lever, utility or preset key is an error naming the key, not ignored."""
    import pytest

    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="sabotge_rate"):
        build_population(SimConfig(sellers=SellerPopulation(
            levers={"sabotge_rate": LeverDist("fixed", value=1.0)})), rng)
    with pytest.raises(ValueError, match="sabotage_rate"):  # a seller lever on buyers
        build_population(SimConfig(buyers=BuyerPopulation(
            levers={"sabotage_rate": LeverDist("fixed", value=1.0)})), rng)
    with pytest.raises(ValueError, match="omgea"):
        build_population(SimConfig(buyers=BuyerPopulation(
            utility={"omgea": LeverDist("fixed", value=0.5)})), rng)
    with pytest.raises(ValueError, match="sabotge_rate"):
        sample_levers("seller", {}, {"sabotge_rate": 1.0, "value_dist": {}}, rng)
    # value_dist is the one non-lever preset key
    sample_levers("seller", {}, {"value_dist": {"type": "normal", "mu": 4, "sigma": 1}}, rng)
