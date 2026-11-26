"""Welfare upper bound: the best feasible assignment of units to buyers."""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from hmarket.metrics.load import RunData


def welfare_upper_bound(units: list[tuple[float, float]], buyers: list[tuple[float, float]],
                        cap: int = 30, rel_gap: float = 1e-3, time_limit: float = 30.0) -> float:
    """Max sum of (theta_i * value_u - cost_u) over assignments x_iu in {0,1}.

    Each unit goes to at most one buyer, each buyer takes at most `cap` units and spends at most
    their cash. Negative-surplus pairs are dropped before solving.

    The cash constraints make this a multiple knapsack, which is slow to close exactly on
    degenerate data, so the solver stops at `rel_gap` (or `time_limit` seconds) and the function
    returns the solver's proven dual bound: a valid upper bound within `rel_gap` of the optimum.
    """
    pairs = [(i, u, th * units[u][0] - units[u][1])
             for i, (th, _) in enumerate(buyers) for u in range(len(units))]
    pairs = [p for p in pairs if p[2] > 0]
    if not pairs:
        return 0.0
    n = len(pairs)
    A = lil_matrix((len(units) + 2 * len(buyers), n))
    ub = np.zeros(A.shape[0])
    ub[:len(units)] = 1
    ub[len(units):len(units) + len(buyers)] = cap
    for i, (th, cash) in enumerate(buyers):
        ub[len(units) + len(buyers) + i] = cash
    for k, (i, u, _) in enumerate(pairs):
        A[u, k] = 1
        A[len(units) + i, k] = 1
        A[len(units) + len(buyers) + i, k] = units[u][1]
    res = milp(-np.array([p[2] for p in pairs]), integrality=np.ones(n), bounds=Bounds(0, 1),
               constraints=LinearConstraint(A.tocsr(), -np.inf, ub),
               options={"mip_rel_gap": rel_gap, "time_limit": time_limit})
    return float(-res.mip_dual_bound)


def from_run(run: RunData) -> float:
    """Upper bound for a run: every restocked unit, every buyer's theta and total cash.

    Cash is the endowment plus income over all minutes. A buyer buys at most once a minute, so
    the per-buyer cap is the number of minutes.
    """
    units = [(u["value"], u["cost"]) for e in run.of("restock") for u in e["units"]]
    eco = run.config.get("economy", {})
    minutes = math.ceil(run.config.get("n_ticks", 360) / run.ticks_per_minute)
    cash = eco.get("endowment", 100.0) + eco.get("income_per_minute", 0.0) * minutes
    buyers = [(run.theta(b), cash) for b in run.buyers]
    return welfare_upper_bound(units, buyers, cap=minutes)
