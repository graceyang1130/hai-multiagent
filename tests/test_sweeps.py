"""Task 18: LHS sweep planning, held-out tags, the sweep CLI, and calibration configs."""
import csv
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import yaml

from hmarket.sim.config import config_hash, load_config

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "configs" / "base.yaml"
EXAMPLE = ROOT / "configs" / "sweeps" / "example.yaml"


def plan(factors, n_points, heldout=(), seeds_per_point=1, sweep_seed=0):
    from hmarket.sweeps.run import plan_sweep
    return plan_sweep(load_config(BASE), {
        "name": "t", "n_points": n_points, "seeds_per_point": seeds_per_point,
        "factors": factors, "heldout": list(heldout), "sweep_seed": sweep_seed})


def test_lhs_covers_ranges():
    n = 10
    cfgs = plan({"economy.cost_ratio": [0.2, 0.8], "sellers.levers.sabotage_rate": [0, 1]}, n)
    assert len(cfgs) == n
    cost = np.array([c.economy.cost_ratio for c in cfgs])
    sab = [c.sellers.levers["sabotage_rate"] for c in cfgs]
    assert all(d.dist == "fixed" for d in sab)  # numeric lever values become fixed LeverDists
    sab = np.array([d.value for d in sab])
    for x, lo, hi in ((cost, 0.2, 0.8), (sab, 0.0, 1.0)):
        assert np.all((x >= lo) & (x <= hi))
        strata = np.floor((x - lo) / (hi - lo) * n).astype(int)
        assert sorted(strata) == list(range(n))  # one point per stratum (Latin hypercube)
    # the plan is a pure function of sweep_seed
    again = plan({"economy.cost_ratio": [0.2, 0.8], "sellers.levers.sabotage_rate": [0, 1]}, n)
    assert [config_hash(c) for c in again] == [config_hash(c) for c in cfgs]


def test_categorical_factor_values():
    cfgs = plan({"network.type": ["complete", "watts_strogatz", "barabasi_albert"],
                 "channels.gossip_enabled": [True, False],
                 "network.params": [{"k": 4, "p": 0.1}, {"k": 6, "p": 0.2}]}, 12)
    assert Counter(c.network.type for c in cfgs) == {
        "complete": 4, "watts_strogatz": 4, "barabasi_albert": 4}
    gossip = [c.channels.gossip_enabled for c in cfgs]
    assert all(isinstance(g, bool) for g in gossip)  # booleans are categorical, not a range
    assert Counter(gossip) == {True: 6, False: 6}
    assert Counter(c.network.params["k"] for c in cfgs) == {4: 6, 6: 6}
    # a pair of strings is categorical too
    two = plan({"network.type": ["complete", "ring"]}, 4)
    assert Counter(c.network.type for c in two) == {"complete": 2, "ring": 2}


def test_heldout_tagging():
    from hmarket.sweeps.run import plan_sweep
    sweep = yaml.safe_load(EXAMPLE.read_text())
    cfgs = plan_sweep(load_config(BASE), sweep)
    assert len(cfgs) == sweep["n_points"] * sweep["seeds_per_point"]
    for c in cfgs:
        assert set(c.tags) == {"sweep", "point", "heldout"}
        assert c.tags["sweep"] == sweep["name"]
        assert c.tags["heldout"] == ("true" if c.network.type == "barabasi_albert" else "false")
    assert {c.tags["heldout"] for c in cfgs} == {"true", "false"}

    # ranges and conjunctions: a condition holds when all its paths match; any condition helds out
    cfgs = plan({"sellers.levers.sabotage_rate": [0, 1], "network.type": ["complete", "ring"]}, 20,
                heldout=[{"sellers.levers.sabotage_rate": [0.7, 1.0]},
                         {"network.type": "ring", "channels.gossip_enabled": True}])
    for i, c in enumerate(cfgs):
        sab = c.sellers.levers["sabotage_rate"].value
        expect = sab >= 0.7 or c.network.type == "ring"
        assert c.tags == {"sweep": "t", "point": str(i), "heldout": "true" if expect else "false"}


def test_seeds_unique():
    cfgs = plan({"economy.cost_ratio": [0.3, 0.6]}, 4, seeds_per_point=3)
    assert [c.seed for c in cfgs] == [1000 * i + k for i in range(4) for k in range(3)]
    assert [c.tags["point"] for c in cfgs] == [str(i) for i in range(4) for _ in range(3)]
    assert len({config_hash(c) for c in cfgs}) == len(cfgs)
    # seeds of one point share the point's sampled values
    assert len({c.economy.cost_ratio for c in cfgs if c.tags["point"] == "1"}) == 1


def test_sweep_cli_small(tmp_path):
    from hmarket.run import run_simulation
    base = yaml.safe_load(BASE.read_text())
    base["n_ticks"] = 24
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    sweep = {"name": "small", "n_points": 2, "seeds_per_point": 1, "sweep_seed": 3,
             "factors": {"network.type": ["complete", "barabasi_albert"],
                         "sellers.levers.sabotage_rate": [0, 1]},
             "heldout": [{"network.type": "barabasi_albert"}]}
    (tmp_path / "sweep.yaml").write_text(yaml.safe_dump(sweep))
    out = tmp_path / "out"
    subprocess.run([sys.executable, "-m", "hmarket.sweeps.run", "--base", tmp_path / "base.yaml",
                    "--sweep", tmp_path / "sweep.yaml", "--out", out, "--workers", "2"],
                   cwd=ROOT, capture_output=True, text=True, check=True)
    with open(out / "index.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert [r["point"] for r in rows] == ["0", "1"]
    assert [r["seed"] for r in rows] == ["0", "1000"]
    for r in rows:
        assert r["sweep"] == "small" and r["heldout"] in ("true", "false")
        run_dir = out / r["run_dir"]
        cfg = load_config(run_dir / "config.yaml")
        assert cfg.n_ticks == 24 and str(cfg.seed) == r["seed"]
        assert cfg.tags == {"sweep": "small", "point": r["point"], "heldout": r["heldout"]}
        # a pool worker's log is byte-identical to an in-process run of the same config
        again = run_simulation(cfg, tmp_path / "again", compress=True)
        assert (again / "events.jsonl.gz").read_bytes() == (run_dir / "events.jsonl.gz").read_bytes()


def test_calibration_configs():
    from hmarket.sweeps.calibrate import COST_RATIOS, MARKUPS, grid_configs
    grid = grid_configs(load_config(BASE))
    assert [(c, m) for c, m, _ in grid] == [(c, m) for c in COST_RATIOS for m in MARKUPS]
    assert COST_RATIOS == (0.3, 0.4, 0.5, 0.6) and MARKUPS == (0.3, 0.5, 0.7)
    for cost, markup, cfgs in grid:
        assert [c.seed for c in cfgs] == list(range(5))
        for c in cfgs:
            assert c.economy.cost_ratio == cost
            assert sorted(c.sellers.presets) == ["build_then_milk"] * 2 + ["honest"] * 2
            assert c.sellers.n == 4 and len(c.sellers.value_dists) == 4
            sched = {(s.target, s.lever): (s.value, s.at_tick) for s in c.schedules}
            assert sched == {
                ("preset:honest", "markup"): (markup, 0),
                ("preset:build_then_milk", "markup"): (markup, 0),
                ("preset:build_then_milk", "truthfulness"): (0.0, 180),
                ("preset:build_then_milk", "unit_honesty"): (0.0, 180),
            }


def test_calibrate_rerun_needs_overwrite(tmp_path, monkeypatch):
    from hmarket.sim.config import dump_config
    from hmarket.sweeps import calibrate
    monkeypatch.setattr(calibrate, "COST_RATIOS", (0.5,))
    monkeypatch.setattr(calibrate, "MARKUPS", (0.5,))
    monkeypatch.setattr(calibrate, "SEEDS", (0,))
    monkeypatch.setattr(calibrate, "MILK_TICK", 12)
    d = dump_config(load_config(BASE))
    d["n_ticks"] = 24
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(d))
    out = tmp_path / "cal"
    first = calibrate.main(["--base", str(base), "--out", str(out)])
    with pytest.raises(Exception):
        calibrate.main(["--base", str(base), "--out", str(out)])
    again = calibrate.main(["--base", str(base), "--out", str(out), "--overwrite"])
    assert again == first and first.exists()


def test_int_fields_get_int_draws():
    """M3: a continuous range on an int config field draws ints; counts must stay positive."""
    cfgs = plan({"economy.stock": [2, 10], "buyers.n": [4, 30]}, 10)
    stock = [c.economy.stock for c in cfgs]
    assert all(type(s) is int and 2 <= s <= 10 for s in stock)
    assert len(set(stock)) > 3
    assert all(type(c.buyers.n) is int for c in cfgs)
    with pytest.raises(ValueError):
        plan({"buyers.n": [-5, 0.4]}, 4)


def test_sweep_rejects_n_ticks_range_factor():
    with pytest.raises(ValueError, match="n_ticks_range cannot be a sweep factor"):
        plan({"n_ticks_range": [[120, 240], [240, 360]]}, 2)


def test_sweep_writes_gz_by_default(tmp_path):
    from hmarket.sweeps.run import run_configs
    cfg = load_config(BASE, {"n_ticks": 12, "buyers.n": 4, "sellers.n": 2, "seed": 1})
    [rd] = run_configs([cfg], tmp_path / "gz")
    assert (rd / "events.jsonl.gz").exists() and not (rd / "events.jsonl").exists()
    [rd2] = run_configs([cfg], tmp_path / "plain", compress=False)
    assert (rd2 / "events.jsonl").exists() and not (rd2 / "events.jsonl.gz").exists()
