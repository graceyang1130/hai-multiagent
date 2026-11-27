"""A trained SB3 policy as a normal simulation agent (for `agent_overrides`)."""
from __future__ import annotations

import numpy as np

from hmarket.agents.base import BaseAgent
from hmarket.sim.config import SimConfig
from hmarket.sim.population import AgentSpec
from hmarket.sim.types import Decision, Observation
from hmarket.train.actions import ActionTable
from hmarket.wrappers.rl_env import decode_action, encode_observation, obs_dim


def load_policy(path):
    from stable_baselines3 import PPO
    return PPO.load(path, device="cpu")


class PolicyAgent(BaseAgent):
    """Acts with `model.predict` on the same observation encoding the env uses. Raises
    ValueError at construction if the model's spaces do not match the config."""

    def __init__(self, spec: AgentSpec, rng: np.random.Generator, model, cfg: SimConfig,
                 max_listings: int = 32, max_inbox: int = 16, deterministic: bool = True):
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
        self._rated = None

    def act(self, obs: Observation) -> Decision:
        eco = self.cfg.economy
        vec = encode_observation(obs, self.max_listings, self.max_inbox,
                                 n_sellers=self.cfg.sellers.n, awake=True,
                                 endowment=eco.endowment, stock=eco.stock, spec=self.spec,
                                 value_hi=eco.value_range[1])
        action, _ = self.model.predict(vec, deterministic=self.deterministic)
        dec = decode_action(self.table.to_env(action), obs, self.role, self.max_listings,
                            spec=self.spec, cfg=self.cfg)
        if dec.ratings:  # rate each purchase at most once
            order = obs.purchases[-1].order
            if self._rated == order:
                dec.ratings = []
            else:
                self._rated = order
        return dec
