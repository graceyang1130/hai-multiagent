"""Shared helpers for the train tests (imported as `from _helpers import ...`)."""
from pathlib import Path

from hmarket.sim.config import SimConfig, config_from_dict, dump_config
from hmarket.sweeps.run import plan_sweep, run_configs, write_index


def make_runs(tmp_path: Path, stock: int = 6) -> tuple[list[Path], SimConfig]:
    d = dump_config(SimConfig(n_ticks=48))
    d["economy"]["stock"] = stock
    base = config_from_dict(d)
    sweep = {"name": "bc", "n_points": 4, "seeds_per_point": 1, "sweep_seed": 0,
             "factors": {"network.type": ["complete", "watts_strogatz"]},
             "heldout": [{"network.type": "watts_strogatz"}]}
    cfgs = plan_sweep(base, sweep)
    dirs = run_configs(cfgs, tmp_path, compress=True)
    write_index(cfgs, dirs, tmp_path)
    return dirs, base
