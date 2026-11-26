"""Agent factory: builds the agent for one AgentSpec from the run config."""
from __future__ import annotations

import numpy as np

from hmarket.agents.base import Agent, NullAgent
from hmarket.agents.lever_buyer import LeverBuyer
from hmarket.agents.lever_seller import LeverSeller
from hmarket.sim.config import SimConfig
from hmarket.sim.population import AgentSpec


def make_agent(spec: AgentSpec, rng: np.random.Generator, cfg: SimConfig, llm_client=None,
               *, theta_bar: float = 1.0) -> Agent:
    """Kind `lever` -> LeverBuyer / LeverSeller, `null` -> NullAgent, `llm` -> LLMAgent (Task 15).

    `theta_bar` is the mean θ of the run's buyers, given to lever sellers (Ruling R8); the
    engine's default factory passes it. Lever agents get `cfg.channels` (Ruling R11)."""
    if spec.kind == "null":
        return NullAgent(spec, rng)
    if spec.kind == "llm":
        raise NotImplementedError("LLM agents arrive in Task 15")
    if spec.kind != "lever":
        raise ValueError(f"unknown agent kind {spec.kind!r} for {spec.agent_id}")
    eco = cfg.economy
    if spec.role == "buyer":
        return LeverBuyer(spec, rng, eco.value_range, cfg.sellers.n, channels=cfg.channels)
    return LeverSeller(spec, rng, eco.value_range, theta_bar=theta_bar,
                       restock_per_minute=eco.restock_per_minute, channels=cfg.channels)
