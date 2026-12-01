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
