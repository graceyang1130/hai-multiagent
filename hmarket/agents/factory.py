"""Agent factory: builds the agent for one AgentSpec from the run config."""
from __future__ import annotations

import numpy as np

from hmarket.agents.base import Agent, NullAgent
from hmarket.agents.lever_buyer import LeverBuyer
from hmarket.agents.lever_seller import LeverSeller
from hmarket.agents.tran_cohen_buyer import TranCohenBuyer
from hmarket.sim.config import SimConfig
from hmarket.sim.population import AgentSpec, load_personas
from hmarket.wrappers.llm_agent import LLMAgent


def make_agent(spec: AgentSpec, rng: np.random.Generator, cfg: SimConfig, llm_client=None,
               *, theta_bar: float = 1.0) -> Agent:
    """Kind `lever` -> LeverBuyer / LeverSeller, `null` -> NullAgent, `tran_cohen` -> TranCohenBuyer (buyers only), `llm` -> LLMAgent.

    `theta_bar` is the mean θ of the run's buyers, given to lever sellers (Ruling R8); the
    engine's default factory passes it. Lever and LLM agents get `cfg.channels` (Ruling R11).
    LLM agents need `llm_client`."""
    if spec.kind == "null":
        return NullAgent(spec, rng)
    eco = cfg.economy
    if spec.kind == "llm":
        if llm_client is None:
            raise ValueError(f"{spec.agent_id} is an llm agent but no llm_client was given")
        info = load_personas()[spec.persona] if spec.persona else {"text": "", "advisor": False}
        persona = info["text"]
        return LLMAgent(spec, rng, llm_client, persona=persona, value_range=eco.value_range,
                        channels=cfg.channels, end_warning_minutes=cfg.end_warning_minutes,
                        money_risk_aversion=eco.money_risk_aversion, endowment=eco.endowment,
                        advisor=bool(info.get("advisor")), n_sellers=cfg.sellers.n,
                        one_purchase_per_minute=eco.one_purchase_per_minute,
                        seller_repricing_enabled=eco.seller_repricing_enabled)
    if spec.kind == "tran_cohen":
        if spec.role != "buyer":
            raise ValueError(f"kind 'tran_cohen' is for buyers only, not {spec.agent_id}")
        return TranCohenBuyer(spec, rng, eco.value_range, channels=cfg.channels)
    if spec.kind != "lever":
        raise ValueError(f"unknown agent kind {spec.kind!r} for {spec.agent_id}")
    if spec.role == "buyer":
        return LeverBuyer(spec, rng, eco.value_range, cfg.sellers.n, channels=cfg.channels)
    return LeverSeller(spec, rng, eco.value_range, theta_bar=theta_bar,
                       restock_per_minute=eco.restock_per_minute, channels=cfg.channels,
                       seller_repricing_enabled=eco.seller_repricing_enabled)
