"""Agent protocol, shared base class, and the no-op agent."""
from __future__ import annotations

from typing import Protocol

import numpy as np

from hmarket.sim.population import AgentSpec
from hmarket.sim.types import Decision, Observation


class Agent(Protocol):
    agent_id: str
    role: str
    levers: dict[str, float]

    def act(self, obs: Observation) -> Decision: ...

    def set_lever(self, name: str, value: float) -> None: ...


class BaseAgent:
    """Stores the spec, a private copy of the levers, and the agent's own rng."""

    def __init__(self, spec: AgentSpec, rng: np.random.Generator):
        self.spec = spec
        self.agent_id = spec.agent_id
        self.role = spec.role
        self.levers: dict[str, float] = dict(spec.levers)
        self.rng = rng

    def set_lever(self, name: str, value: float) -> None:
        if name not in self.levers:
            raise ValueError(f"{self.agent_id} has no lever {name!r}")
        self.levers[name] = float(value)

    def act(self, obs: Observation) -> Decision:
        raise NotImplementedError


class NullAgent(BaseAgent):
    def act(self, obs: Observation) -> Decision:
        return Decision()
