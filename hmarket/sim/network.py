from __future__ import annotations

from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from hmarket.sim.config import NetworkConfig
from hmarket.sim.types import MsgKind


@dataclass
class Network:
    graph: nx.Graph
    reach: dict[str, list[str]]
    latency: dict[frozenset[str], int] = field(default_factory=dict)
    seller_to_seller: bool = False

    def neighbors(self, buyer_id: str) -> list[str]:
        return sorted(self.graph.neighbors(buyer_id))

    def latency_between(self, a: str, b: str) -> int:
        return self.latency[frozenset((a, b))]

    def can_send(self, sender: str, recipient: str, kind: MsgKind,
                 bought_from: set[str]) -> bool:
        g = self.graph
        s_is_buyer, r_is_buyer = sender in g, recipient in g
        if kind in (MsgKind.gossip, MsgKind.forward):
            return s_is_buyer and r_is_buyer and g.has_edge(sender, recipient)
        if kind == MsgKind.complaint:
            return s_is_buyer and recipient in bought_from
        if kind in (MsgKind.ad, MsgKind.claim, MsgKind.rival_claim):
            return recipient in self.reach.get(sender, ())
        if kind == MsgKind.seller_chat:
            return (self.seller_to_seller and sender in self.reach
                    and recipient in self.reach and sender != recipient)
        if kind == MsgKind.offer:
            return s_is_buyer and recipient in self.reach
        if kind == MsgKind.offer_reply:
            return sender in self.reach and r_is_buyer
        return False


def _make_graph(cfg: NetworkConfig, n: int, seed: int) -> nx.Graph:
    p = cfg.params
    t = cfg.type
    if t == "complete":
        return nx.complete_graph(n)
    if t == "ring":
        return nx.watts_strogatz_graph(n, p.get("k", 4), 0.0, seed=seed)
    if t == "watts_strogatz":
        return nx.connected_watts_strogatz_graph(n, p.get("k", 4), p.get("p", 0.1), seed=seed)
    if t == "barabasi_albert":
        return nx.barabasi_albert_graph(n, p.get("m", 2), seed=seed)
    if t == "sbm":
        sizes = p.get("sizes") or [n - n // 2, n // 2]
        if sum(sizes) != n:
            raise ValueError("sbm sizes must sum to number of buyers")
        k = len(sizes)
        probs = [[p["p_in"] if i == j else p["p_out"] for j in range(k)] for i in range(k)]
        return nx.stochastic_block_model(sizes, probs, seed=seed)
    raise ValueError(f"unknown network type {t!r}")


def build_network(cfg: NetworkConfig, buyer_ids: list[str], seller_ids: list[str],
                  seller_to_seller: bool, rng: np.random.Generator) -> Network:
    n = len(buyer_ids)
    seed = int(rng.integers(0, 2**31 - 1))
    raw = _make_graph(cfg, n, seed)
    graph = nx.Graph()
    graph.add_nodes_from(buyer_ids)
    graph.add_edges_from((buyer_ids[u], buyer_ids[v]) for u, v in raw.edges)

    k = round(cfg.seller_reach * n)
    reach = {
        s: sorted(buyer_ids[i] for i in rng.choice(n, size=k, replace=False))
        for s in seller_ids
    }

    pairs: set[frozenset[str]] = {frozenset(e) for e in graph.edges}
    for s in seller_ids:
        pairs.update(frozenset((s, b)) for b in buyer_ids)  # reach, ads, complaints, offers
    if seller_to_seller:
        pairs.update(frozenset((a, b)) for i, a in enumerate(seller_ids)
                     for b in seller_ids[i + 1:])
    lo, hi = cfg.latency_ticks
    latency = {pr: int(rng.integers(lo, hi + 1)) for pr in sorted(pairs, key=sorted)}
    return Network(graph, reach, latency, seller_to_seller)
