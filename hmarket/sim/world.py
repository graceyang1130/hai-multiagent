"""Mutable world state owned by the engine (ground truth; never handed to agents)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from hmarket.sim.config import SimConfig
from hmarket.sim.distributions import ValueDist, make_dist
from hmarket.sim.network import Network
from hmarket.sim.population import AgentSpec
from hmarket.sim.types import Listing, Message, PurchaseRecord, Unit

FLAGS = ("new_minute", "end_warning")


@dataclass
class World:
    cash: dict[str, float]
    # Units a seller holds (listed or not); a sold unit is removed.
    units: dict[int, Unit] = field(default_factory=dict)
    listings: dict[int, Listing] = field(default_factory=dict)
    # Ratings per seller, in arrival order.
    board: dict[str, list[float]] = field(default_factory=dict)
    inbox: dict[str, list[Message]] = field(default_factory=dict)
    # Sent but not yet delivered, in send order.
    pending: list[Message] = field(default_factory=list)
    purchases: dict[str, list[PurchaseRecord]] = field(default_factory=dict)
    bought_this_minute: set[str] = field(default_factory=set)
    # (tick, seller_id) per sale.
    sales_log: list[tuple[int, str]] = field(default_factory=list)
    # Per agent: flags set by the clock, consumed when the agent next observes.
    heard_flags: dict[str, dict[str, bool]] = field(default_factory=dict)
    next_unit_id: int = 0
    next_msg_id: int = 0
    next_rumor_id: int = 0
    # Per-seller unit cost and value distribution, and the rng units are drawn from.
    costs: dict[str, float] = field(default_factory=dict)
    dists: dict[str, ValueDist] = field(default_factory=dict)
    rng: np.random.Generator | None = None

    def held(self, seller_id: str) -> list[Unit]:
        return [u for _, u in sorted(self.units.items()) if u.seller_id == seller_id]

    def restock(self, seller_id: str, stock: int, per_minute: int) -> list[Unit]:
        """Add up to `per_minute` new (unlisted) units without exceeding `stock` held."""
        n = min(per_minute, stock - len(self.held(seller_id)))
        if n <= 0:
            return []
        values = self.dists[seller_id].sample(self.rng, n)
        new = []
        for v in values:
            u = Unit(self.next_unit_id, seller_id, float(v), self.costs[seller_id])
            self.units[u.unit_id] = u
            self.next_unit_id += 1
            new.append(u)
        return new


def build_world(cfg: SimConfig, specs: list[AgentSpec], network: Network,
                rng: np.random.Generator) -> World:
    """Empty world: buyers hold their endowment, sellers hold nothing until the first restock."""
    ids = sorted(sp.agent_id for sp in specs)
    by_id = {sp.agent_id: sp for sp in specs}
    sellers = [a for a in ids if by_id[a].role == "seller"]
    missing = [a for a in ids if by_id[a].role == "buyer" and a not in network.graph]
    if missing:
        raise ValueError(f"buyers missing from network: {missing}")
    return World(
        cash={a: (cfg.economy.endowment if by_id[a].role == "buyer" else 0.0) for a in ids},
        inbox={a: [] for a in ids},
        purchases={a: [] for a in ids if by_id[a].role == "buyer"},
        heard_flags={a: {f: False for f in FLAGS} for a in ids},
        costs={s: float(by_id[s].cost) for s in sellers},
        dists={s: make_dist(by_id[s].value_dist, cfg.economy.value_range) for s in sellers},
        rng=rng,
    )
