"""Task 7: the MultiDiscrete action table and the single-agent env."""
import numpy as np
import pytest

from hmarket.sim.config import BuyerPopulation, LeverDist, SimConfig
from hmarket.train.actions import ActionTable
from hmarket.train.env import SingleAgentEnv
from hmarket.wrappers.rl_env import MarketParallelEnv

ROLES = {"buyer": "b00", "seller": "s0"}


def cfg_for(**kw) -> SimConfig:
    return SimConfig(**kw)


def test_action_table_nvec():
    cfg = cfg_for()
    assert ActionTable("buyer", cfg).nvec.tolist() == [33, 33, 11, 12]
    assert ActionTable("seller", cfg).nvec.tolist() == [9] * 6 + [9] * 6 + [6]
    assert ActionTable("buyer", cfg).nvec.dtype == np.int64


@pytest.mark.parametrize("role", ["buyer", "seller"])
def test_action_roundtrip(role):
    t = ActionTable(role, cfg_for())
    rng = np.random.default_rng(0)
    for _ in range(200):
        x = rng.integers(0, t.nvec)
        assert (t.from_env(t.to_env(x)) == x).all()


@pytest.mark.parametrize("role", ["buyer", "seller"])
def test_to_env_in_bounds(role):
    cfg = cfg_for()
    a = ROLES[role]
    space = MarketParallelEnv(cfg, [a]).action_space(a)
    t = ActionTable(role, cfg)
    rng = np.random.default_rng(1)
    samples = [rng.integers(0, t.nvec) for _ in range(200)] + [np.zeros_like(t.nvec), t.nvec - 1]
    for x in samples:
        assert space.contains(t.to_env(x)), x


@pytest.mark.parametrize("role", ["buyer", "seller"])
def test_episode_reward_equals_engine_total(role):
    a = ROLES[role]
    cfg = cfg_for(n_ticks=48)
    env = SingleAgentEnv(cfg, a)
    rng = np.random.default_rng(2)
    obs, info = env.reset(seed=5)
    total, done, n = 0.0, False, 0
    while not done:
        assert env.observation_space.contains(obs)
        obs, r, done, trunc, info = env.step(rng.integers(0, env.table.nvec))
        total += r
        n += 1
        assert not trunc
    assert info["episode_seed"] == 5
    # the engine's run_end event carries `dict(self._totals)`
    assert total == pytest.approx(env.penv.engine._totals[a], abs=1e-9)
    assert n > 0


def test_never_awake_retries_then_raises():
    never = cfg_for(n_ticks=12, buyers=BuyerPopulation(
        levers={"activity": LeverDist("fixed", value=0.0)}))
    with pytest.raises(RuntimeError):
        SingleAgentEnv(never, "b00").reset(seed=1)
    rare = cfg_for(n_ticks=12, buyers=BuyerPopulation(
        levers={"activity": LeverDist("fixed", value=0.05)}))
    env = SingleAgentEnv(rare, "b00")
    obs, info = env.reset(seed=1)
    assert obs[4] == 1.0  # awake flag
    assert "episode_seed" in info


@pytest.mark.parametrize("role", ["buyer", "seller"])
def test_sb3_check_env(role):
    pytest.importorskip("stable_baselines3")
    from stable_baselines3.common.env_checker import check_env
    check_env(SingleAgentEnv(cfg_for(n_ticks=24), ROLES[role]))
