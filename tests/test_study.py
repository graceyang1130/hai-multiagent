import csv
from pathlib import Path

import pytest
import yaml

from hmarket.sim.config import SimConfig, load_config
from hmarket.sweeps.run import plan_sweep
from hmarket.sweeps.study import main, plan_study

ROOT = Path(__file__).resolve().parents[1]
STUDY = {
    "name": "t", "seeds": [0, 1, 2],
    "conditions": {
        "a": {"economy.endowment": 50.0},
        "b": {"channels.gossip_enabled": False,
              "sellers.levers.sabotage_rate": {"dist": "fixed", "value": 0}},
    },
}


def test_plan_study_conditions_and_tags():
    base = SimConfig(tags={"x": "y"})
    cfgs = plan_study(base, STUDY)
    assert [(c.tags["condition"], c.seed) for c in cfgs] == [
        ("a", 0), ("a", 1), ("a", 2), ("b", 0), ("b", 1), ("b", 2)]
    assert all(c.tags["study"] == "t" and c.tags["x"] == "y" for c in cfgs)
    assert cfgs[0].economy.endowment == 50.0 and cfgs[0].channels.gossip_enabled
    assert cfgs[3].economy.endowment == 100.0 and not cfgs[3].channels.gossip_enabled
    assert cfgs[3].sellers.levers["sabotage_rate"].value == 0


@pytest.mark.parametrize("path", ["economy.endowmnet", "econmy.endowment", "channels.gossip.x"])
def test_plan_study_unknown_path_errors(path):
    with pytest.raises(ValueError, match=path):
        plan_study(SimConfig(), {"name": "t", "seeds": [0], "conditions": {"a": {path: 1}}})


def test_study_runs_and_indexes(tmp_path):
    base = tmp_path / "base.yaml"
    base.write_text("n_ticks: 24\nbuyers: {n: 4}\nsellers: {n: 2, presets: [null, null]}\n")
    study = tmp_path / "study.yaml"
    study.write_text(yaml.safe_dump({
        "name": "mini", "seeds": [0, 1],
        "conditions": {"a": {}, "b": {"channels.gossip_enabled": False}}}))
    out = tmp_path / "out"
    index = main(["--base", str(base), "--study", str(study), "--out", str(out)])
    rows = list(csv.DictReader(open(index)))
    assert len(rows) == 4 and {r["condition"] for r in rows} == {"a", "b"}
    assert (out / "study.yaml").exists()
    for r in rows:
        assert (out / r["run_dir"] / "events.jsonl.gz").exists()


def test_shipped_configs_plan():
    base = load_config(ROOT / "configs/base.yaml")
    studies = sorted((ROOT / "configs/studies").glob("*.yaml"))
    assert studies
    for p in studies:
        study = yaml.safe_load(p.read_text())
        b = load_config(ROOT / "configs/experiments/llm_small.yaml") if p.stem == "llm_small" else base
        assert plan_study(b, study)
    sweeps = sorted((ROOT / "configs/sweeps").glob("*.yaml"))
    assert len(sweeps) >= 4
    for p in sweeps:
        sweep = yaml.safe_load(p.read_text())
        assert plan_sweep(base, sweep)
    for p in [*(ROOT / "configs/train").glob("*.yaml"),
              *(ROOT / "configs/experiments").glob("*.yaml")]:
        load_config(p)


def test_ablation_ladder():
    study = yaml.safe_load((ROOT / "configs/studies/ablation.yaml").read_text())
    cfgs = plan_study(load_config(ROOT / "configs/base.yaml"), study)
    assert len(cfgs) == 60
    r1, r6 = cfgs[0], cfgs[-1]
    assert r1.tags["condition"] == "r1_no_comm" and not r1.channels.ratings_enabled
    assert r1.sellers.levers["responsiveness"].value == 0
    assert r6.tags["condition"] == "r6_adaptation" and r6.channels.rival_claims_enabled
    assert r6.sellers.levers["sabotage_rate"].a == 5
    assert "responsiveness" not in r6.sellers.levers


def test_plan_study_seed_range_string():
    cfgs = plan_study(SimConfig(), {**STUDY, "seeds": "3..5"})
    assert [c.seed for c in cfgs] == [3, 4, 5, 3, 4, 5]
