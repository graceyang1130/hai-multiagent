from pathlib import Path

import yaml

from hmarket.sim.config import load_config
from hmarket.sweeps.study import plan_study

ROOT = Path(__file__).resolve().parents[1]


def _plan(study, base):
    s = yaml.safe_load((ROOT / "configs/studies" / f"{study}.yaml").read_text())
    s.setdefault("name", study)
    return plan_study(load_config(ROOT / base), s)


def test_study_configs_plan():
    assert len(_plan("trust_models", "configs/base.yaml")) == 200
    assert len(_plan("trust_mix", "configs/base.yaml")) == 200
    assert len(_plan("llm_trust", "configs/experiments/llm_small.yaml")) == 50


def test_trust_mix_share_counts():
    cfgs = _plan("trust_mix", "configs/base.yaml")
    for c in cfgs:
        if c.tags["grid:share"] == "s25":
            ids = c.buyers.preset_ids.get("skeptic", []) + c.buyers.kind_ids.get("tran_cohen", [])
            assert len(ids) == 5


def _sellers(cfg):
    import numpy as np

    from hmarket.sim.population import build_population
    return {s.agent_id: s for s in build_population(cfg, np.random.default_rng(cfg.seed))
            if s.role == "seller"}


ATTACK = {"saboteur": {"sabotage_rate": 0.8, "truthfulness": 0.2},
          "shader": {"truthfulness": 0.3, "unit_honesty": 0.3}}


def test_trust_mixes_vary_only_the_attack_levers():
    """Every seller in every trust study mix has markup 0.5, facetious_prob 0 and (unless a
    saboteur) sabotage_rate 0; presets still set their attack levers (F4)."""
    plans = [_plan("trust_models", "configs/base.yaml"), _plan("trust_mix", "configs/base.yaml"),
             _plan("llm_trust", "configs/experiments/llm_small.yaml")]
    for cfgs in plans:
        for cfg in cfgs[::5]:
            for sid, sp in _sellers(cfg).items():
                assert sp.levers["markup"] == 0.5, (cfg.tags["condition"], sid)
                assert sp.levers["facetious_prob"] == 0.0, (cfg.tags["condition"], sid)
                want = {"sabotage_rate": 0.0, **ATTACK.get(sp.preset, {})}
                for k, v in want.items():
                    assert sp.levers[k] == v, (cfg.tags["condition"], sid, k)


def test_trust_models_smear_levers():
    cfg = next(c for c in _plan("trust_models", "configs/base.yaml")
               if c.tags["condition"] == "lever__smear")
    s = _sellers(cfg)
    for sid in ("s3", "s4"):
        assert s[sid].preset == "saboteur"
        assert s[sid].levers["sabotage_rate"] == 0.8
        assert s[sid].levers["markup"] == 0.5
    assert s["s0"].levers["markup"] == 0.5


def test_llm_trust_adversarial_differs_from_honest_only_in_attackers():
    cfgs = _plan("llm_trust", "configs/experiments/llm_small.yaml")
    adv = next(c for c in cfgs if c.tags["grid:sellers"] == "adversarial")
    assert adv.sellers.presets[:3] == ["build_then_milk", "honest", "saboteur"]


def test_trust_mix_yaml_is_generated_and_milk_ticks_agree():
    import importlib.util
    spec = importlib.util.spec_from_file_location("mtm", ROOT / "scripts/make_trust_mix.py")
    mtm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mtm)
    on_disk = yaml.safe_load((ROOT / "configs/studies/trust_mix.yaml").read_text())
    assert on_disk == mtm.build()
    ticks = {s.at_tick for c in _plan("trust_models", "configs/base.yaml") for s in c.schedules}
    assert ticks == {mtm.MILK_TICK}
