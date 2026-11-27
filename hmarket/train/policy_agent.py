"""A trained SB3 policy as a normal simulation agent (for `agent_overrides`)."""
from __future__ import annotations

import numpy as np
import torch

from hmarket.agents.base import BaseAgent
from hmarket.sim.config import SimConfig
from hmarket.sim.population import AgentSpec
from hmarket.sim.types import Decision, Observation
from hmarket.train.actions import ActionTable
from hmarket.wrappers.rl_env import decode_action, encode_observation, obs_dim, rate_once


def load_policy(path):
    from stable_baselines3 import PPO
    return PPO.load(path, device="cpu")


class PolicyAgent(BaseAgent):
    """Acts with the model on the same observation encoding the env uses. Raises ValueError at
    construction if the model's spaces do not match the config.

    `deterministic=False` (default, ruling R37) samples every MultiDiscrete head from the
    policy's distribution with the agent's own RNG (`self.rng`), so runs are reproducible per
    seed. `deterministic=True` takes the per-head argmax via `model.predict`; with the 33-way
    choice head that is almost always "wait" even when buying holds most of the probability."""

    def __init__(self, spec: AgentSpec, rng: np.random.Generator, model, cfg: SimConfig,
                 max_listings: int = 32, max_inbox: int = 16, deterministic: bool = False):
        super().__init__(spec, rng)
        self.model, self.cfg = model, cfg
        self.max_listings, self.max_inbox, self.deterministic = max_listings, max_inbox, deterministic
        self.table = ActionTable(spec.role, cfg, max_listings)
        want = obs_dim(max_listings, max_inbox, cfg.economy.stock)
        got = model.observation_space.shape[0]
        if got != want:
            raise ValueError(f"obs_dim mismatch: model {got} vs config {want}")
        nvec = getattr(model.action_space, "nvec", None)
        if nvec is None or list(nvec) != self.table.nvec.tolist():
            raise ValueError(f"action space mismatch: model {getattr(nvec, 'tolist', lambda: nvec)()} "
                             f"vs {self.table.nvec.tolist()} for a {spec.role}")
        self._rated: dict = {}

    def act(self, obs: Observation) -> Decision:
        eco = self.cfg.economy
        vec = encode_observation(obs, self.max_listings, self.max_inbox,
                                 n_sellers=self.cfg.sellers.n, awake=True,
                                 endowment=eco.endowment, stock=eco.stock, spec=self.spec,
                                 value_hi=eco.value_range[1])
        action = self._select(vec)
        dec = decode_action(self.table.to_env(action), obs, self.role, self.max_listings,
                            spec=self.spec, cfg=self.cfg)
        rate_once(dec, obs, self._rated, self.agent_id)  # rate each purchase at most once
        return dec

    def _select(self, vec: np.ndarray) -> np.ndarray:
        if self.deterministic:
            return self.model.predict(vec, deterministic=True)[0]
        policy = self.model.policy
        with torch.no_grad():
            t, _ = policy.obs_to_tensor(vec)
            dist = policy.get_distribution(t)
        action = []
        for head in dist.distribution:  # one Categorical per MultiDiscrete component
            p = head.probs[0].double().cpu().numpy()
            p = p / p.sum()
            k = int(np.searchsorted(np.cumsum(p), self.rng.random(), side="right"))
            action.append(min(k, len(p) - 1))
        return np.array(action)
