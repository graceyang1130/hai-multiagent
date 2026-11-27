"""`SingleAgentEnv`: one controlled agent of a `MarketParallelEnv` as a gymnasium env.

The other agents are lever agents. Actions are `MultiDiscrete(ActionTable.nvec)`; observations are
the parallel env's. One `step` is one decision of the agent: it keeps ticking (empty action dict)
while the agent is asleep and the run is not over, summing the rewards. `reset` also advances
through the asleep ticks to the agent's first wake; if the run ends before that it retries with
the next drawn seed, at most `MAX_RESET_TRIES` times, then raises RuntimeError.

Reward accounting (spec 10.1): the step rewards of an episode sum to the engine's `run_end` total
for the agent. Reward earned before the first wake is held and added to the first step's reward;
reward after the last wake lands on the terminal step. `info` has `episode_seed` and
`ticks_advanced` (engine ticks that step, or reset, consumed).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from hmarket.sim.config import SimConfig
from hmarket.train.actions import ActionTable
from hmarket.wrappers.rl_env import MarketParallelEnv

MAX_RESET_TRIES = 10


class SingleAgentEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: SimConfig, agent: str, max_listings: int = 32, max_inbox: int = 16):
        super().__init__()
        self.cfg, self.agent = cfg, agent
        self.penv = MarketParallelEnv(cfg, [agent], max_listings, max_inbox)
        self.table = ActionTable(self.penv._roles[agent], cfg, max_listings)
        self.observation_space = self.penv.observation_space(agent)
        self.action_space = spaces.MultiDiscrete(self.table.nvec)
        self._held = 0.0
        self._done = True
        self._seed = cfg.seed

    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        for _ in range(MAX_RESET_TRIES):
            ep_seed = int(seed) if seed is not None else int(
                self.np_random.integers(0, 2**31 - 1))
            seed = None  # retries draw fresh seeds
            obs, infos = self.penv.reset(seed=ep_seed)
            held, ticks, done = 0.0, 0, False
            while not infos[self.agent]["awake"]:
                obs, rew, term, _, infos = self.penv.step({})
                held += rew[self.agent]
                ticks += 1
                if term[self.agent]:
                    done = True
                    break
            if not done:
                self._held, self._done, self._seed = held, False, ep_seed
                return obs[self.agent], {"episode_seed": ep_seed, "ticks_advanced": ticks}
        raise RuntimeError(f"agent {self.agent!r} never woke in {MAX_RESET_TRIES} runs")

    def step(self, action):
        if self._done:
            raise RuntimeError("episode is over; call reset()")
        a, reward, ticks = self.agent, self._held, 0
        self._held = 0.0
        acts = {a: self.table.to_env(action)}
        while True:
            obs, rew, term, _, infos = self.penv.step(acts)
            acts = {}
            reward += rew[a]
            ticks += 1
            if term[a] or infos[a]["awake"]:
                break
        self._done = bool(term[a])
        return (obs[a], float(reward), self._done, False,
                {"episode_seed": self._seed, "ticks_advanced": ticks})
