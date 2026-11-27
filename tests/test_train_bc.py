"""Task 8: behavior cloning from lever-agent logs into an SB3 policy."""
import json
from pathlib import Path

import pytest

pytest.importorskip("stable_baselines3")

from hmarket.data.dataset import load_transitions, split  # noqa: E402
from hmarket.sim.config import SimConfig, dump_config, config_from_dict  # noqa: E402
from hmarket.sweeps.run import plan_sweep, run_configs, write_index  # noqa: E402
from hmarket.train.bc import train_bc  # noqa: E402

KEYS = {"role", "n_train", "n_val", "epochs", "train_loss", "val_loss", "val_acc", "seed",
        "obs_dim", "nvec"}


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


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    return make_runs(tmp_path_factory.mktemp("bc"))


@pytest.mark.parametrize("role", ["buyer", "seller"])
def test_bc_trains_and_saves(runs, tmp_path, role):
    from stable_baselines3 import PPO
    dirs, cfg = runs
    res = train_bc(dirs, role, cfg, tmp_path, epochs=2)
    assert set(res) == KEYS
    assert json.loads((tmp_path / "train.json").read_text())["role"] == role
    PPO.load(tmp_path / "model.zip")
    assert len(res["train_loss"]) == 2 and res["train_loss"][-1] <= res["train_loss"][0]


def test_bc_excludes_heldout(runs, tmp_path):
    dirs, cfg = runs
    df = load_transitions(dirs, roles={"buyer"})
    train_df, held = split(df)
    assert len(held) > 0
    res = train_bc(dirs, "buyer", cfg, tmp_path, epochs=1)
    assert res["n_train"] + res["n_val"] == len(train_df)


def test_bc_obs_dim_mismatch_raises(tmp_path):
    dirs, _ = make_runs(tmp_path / "runs", stock=3)
    with pytest.raises(ValueError, match="obs_dim"):
        train_bc(dirs, "buyer", SimConfig(n_ticks=48), tmp_path / "o", epochs=1)
