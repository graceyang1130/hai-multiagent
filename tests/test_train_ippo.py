import json
import math

import numpy as np
import pytest

pytest.importorskip("stable_baselines3")

from hmarket.sim.config import SimConfig  # noqa: E402
from hmarket.train.ippo import _advantages, train_ippo  # noqa: E402


def test_advantages_follow_buyer_not_tick_order():
    # Buyer 0 acts three times, buyer 1 once. Its positive reward must not affect buyer 0.
    rewards = np.array([0.0, 11.0, 0.0, -3.0], dtype=np.float32)
    values = np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    got = _advantages(rewards, values, [[0, 2, 3], [1], []])
    decay = 0.99 * 0.95
    last = -3 - 5
    middle = 0.99 * 5 - 4 + decay * last
    np.testing.assert_allclose(got, [0.99 * 4 - 2 + decay * middle, 11 - 3, middle, last],
                               atol=1e-6)


def test_tensorboard_events_match_completed_training(tmp_path):
    ea = pytest.importorskip("tensorboard.backend.event_processing.event_accumulator")
    out = tmp_path / "ippo"
    buyers = train_ippo(SimConfig(n_ticks=24), out, 15, 0, "cpu", tensorboard=True)
    train = json.loads((out / "train.json").read_text())
    events = ea.EventAccumulator(str(out / "tensorboard")).Reload()
    rewards = events.Scalars("rollout/mean_buyer_reward")
    assert len(rewards) == len(train["episode_rewards"]) > 1
    assert [e.value for e in rewards] == pytest.approx(
        [r / len(buyers) for r in train["episode_rewards"]], abs=1e-6)
    steps = [e.step for e in rewards]
    assert steps == sorted(set(steps)) and steps[-1] == train["decisions"]
    for tag in ("ppo/policy_loss", "ppo/value_loss", "ppo/entropy", "ppo/approx_kl",
                "speed/decisions_per_second"):
        scalars = events.Scalars(tag)
        assert [e.step for e in scalars] == steps
        assert all(math.isfinite(e.value) for e in scalars)
