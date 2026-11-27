"""Task 8: behavior cloning from lever-agent logs into an SB3 policy."""
import json

import pytest

pytest.importorskip("stable_baselines3")

from hmarket.data.dataset import load_transitions, split  # noqa: E402
from hmarket.sim.config import SimConfig, config_hash  # noqa: E402
from hmarket.train.bc import train_bc  # noqa: E402
from _helpers import make_runs  # noqa: E402

KEYS = {"role", "n_train", "n_val", "epochs", "train_loss", "val_loss", "val_acc", "seed",
        "obs_dim", "nvec", "val_majority_baseline", "runs", "config_hash"}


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
    assert 0 < res["val_majority_baseline"] <= 1
    assert sorted(res["runs"]) == sorted(str(d) for d in dirs)
    assert res["config_hash"] == config_hash(cfg)
    assert json.loads((tmp_path / "train.json").read_text())["runs"] == res["runs"]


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
