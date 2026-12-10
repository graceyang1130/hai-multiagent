"""Task 9: PPO training for one learned agent, optionally initialized from a BC model."""
import json

import pytest

pytest.importorskip("stable_baselines3")

from hmarket.sim.config import SimConfig  # noqa: E402
from hmarket.train.bc import train_bc  # noqa: E402
from hmarket.train.ppo import train_ppo  # noqa: E402
from _helpers import make_runs  # noqa: E402

KEYS = {"agent", "role", "steps", "seed", "wall_time_s", "episode_rewards", "obs_dim", "nvec",
        "init", "device", "torch_version"}
KW = dict(n_steps=32, batch_size=16)


def cfg():
    return SimConfig(n_ticks=48)


@pytest.fixture(scope="module")
def bc_models(tmp_path_factory):
    root = tmp_path_factory.mktemp("ppo_bc")
    dirs, base = make_runs(root / "runs")
    for role in ("buyer", "seller"):
        train_bc(dirs, role, base, root / role, epochs=1)
    return root


def test_ppo_trains_and_saves(tmp_path):
    res = train_ppo(cfg(), "b00", 64, tmp_path, **KW)
    assert set(res) == KEYS
    assert set(json.loads((tmp_path / "train.json").read_text())) == KEYS
    assert res["role"] == "buyer" and res["init"] is None
    assert res["device"] == "cpu"
    assert (tmp_path / "model.zip").exists() and (tmp_path / "config.yaml").exists()


def test_ppo_does_not_fall_back_when_cuda_requested(tmp_path, monkeypatch):
    from torch import cuda

    monkeypatch.setattr(cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA requested"):
        train_ppo(cfg(), "b00", 64, tmp_path, device="cuda", **KW)
    assert not (tmp_path / "model.zip").exists()


def test_ppo_init_from_bc(bc_models, tmp_path):
    from stable_baselines3 import PPO
    init = bc_models / "buyer" / "model.zip"
    train_ppo(cfg(), "b00", 0, tmp_path, init=init, **KW)
    bc = PPO.load(init, device="cpu").policy.state_dict()
    new = PPO.load(tmp_path / "model.zip", device="cpu").policy.state_dict()
    assert all((bc[k] == new[k]).all() for k in bc)


def test_ppo_init_mismatch_raises(bc_models, tmp_path):
    with pytest.raises(ValueError, match="space"):
        train_ppo(cfg(), "b00", 0, tmp_path, init=bc_models / "seller" / "model.zip", **KW)
