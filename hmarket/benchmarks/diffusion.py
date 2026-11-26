"""Reference values for belief and information diffusion."""
from __future__ import annotations

import networkx as nx
import numpy as np
from scipy.optimize import brentq


def degroot_consensus(T: np.ndarray, x0: np.ndarray, tol: float = 1e-10,
                      max_iter: int = 100_000) -> np.ndarray:
    """Iterate x <- T x until it stops moving; returns the limit."""
    x = np.asarray(x0, dtype=float)
    for _ in range(max_iter):
        nxt = T @ x
        if np.max(np.abs(nxt - x)) < tol:
            return nxt
        x = nxt
    return x


def influence_weights(G: nx.Graph) -> np.ndarray:
    """Left unit eigenvector of the row-normalized adjacency matrix (nodes in G's order)."""
    A = nx.to_numpy_array(G)
    T = A / A.sum(axis=1, keepdims=True)
    w, v = np.linalg.eig(T.T)
    p = np.real(v[:, np.argmax(np.real(w))])
    return p / p.sum()


def maki_thompson_reach() -> float:
    """Final share that hears the rumor: 1 - x with ln x + 2(1 - x) = 0, x in (0, 1)."""
    x = brentq(lambda x: np.log(x) + 2 * (1 - x), 1e-9, 1 - 1e-6)
    return float(1 - x)


def independent_cascade_spread(G: nx.Graph, p: float, seeds: list, n_sims: int, rng) -> float:
    """Mean number of activated nodes (seeds included) under independent cascade."""
    total = 0
    for _ in range(n_sims):
        active = set(seeds)
        frontier = list(seeds)
        while frontier:
            nxt = []
            for u in frontier:
                for v in G.neighbors(u):
                    if v not in active and rng.random() < p:
                        active.add(v)
                        nxt.append(v)
            frontier = nxt
        total += len(active)
    return total / n_sims
