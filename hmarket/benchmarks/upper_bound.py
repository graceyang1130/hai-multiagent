"""Welfare upper bound: the best feasible assignment of units to buyers."""
from __future__ import annotations

import contextlib
import ctypes
import math
import os
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from hmarket.metrics.load import RunData


@contextlib.contextmanager
def _quiet_stdout():
    """Send fd 1 to /dev/null for the duration. HiGHS prints debug lines from C++ straight to
    fd 1, whatever the `disp` option, into the C stdio buffer (so they used to appear after the
    pytest summary); C buffers are flushed before fd 1 is restored, so nothing leaks."""
    try:
        libc = ctypes.CDLL(None)
    except OSError:  # no C library handle (e.g. Windows): flush Python only
        libc = None
    sys.stdout.flush()
    if libc is not None:
        libc.fflush(None)
    saved, devnull = os.dup(1), os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        yield
    finally:
        sys.stdout.flush()
        if libc is not None:
            libc.fflush(None)
        os.dup2(saved, 1)
        os.close(saved)
        os.close(devnull)


def trivial_bound(units: list[tuple[float, float]], buyers: list[tuple[float, float]]) -> float:
    """Σ over units of the best positive surplus max_i(theta_i * value_u - cost_u): an upper bound
    that ignores cash and the per-buyer cap (always valid, usually loose)."""
    if not buyers:
        return 0.0
    best = max(th for th, _ in buyers)
    return float(sum(max(0.0, best * v - c) for v, c in units))


def welfare_upper_bound(units: list[tuple[float, float]], buyers: list[tuple[float, float]],
                        cap: int = 30, rel_gap: float = 1e-3, time_limit: float = 30.0,
                        info: dict | None = None) -> float:
    """Max sum of (theta_i * value_u - cost_u) over assignments x_iu in {0,1}.

    Each unit goes to at most one buyer, each buyer takes at most `cap` units and spends at most
    their cash. Negative-surplus pairs are dropped before solving.

    The cash constraints make this a multiple knapsack, which is slow to close exactly on
    degenerate data, so the solver stops at `rel_gap` (or `time_limit` seconds) and the function
    returns the solver's proven dual bound: a valid upper bound within `rel_gap` of the optimum.
    If the solver returns no finite dual bound (e.g. the time limit hit first), the function
    falls back to `trivial_bound` (still valid, looser); `info["fallback"]` (when an `info` dict
    is given) records which happened. It never returns inf or NaN.
    """
    if info is not None:
        info["fallback"] = False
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
    with _quiet_stdout():
        res = milp(-np.array([p[2] for p in pairs]), integrality=np.ones(n), bounds=Bounds(0, 1),
                   constraints=LinearConstraint(A.tocsr(), -np.inf, ub),
                   options={"mip_rel_gap": rel_gap, "time_limit": time_limit, "disp": False})
    bound = getattr(res, "mip_dual_bound", None)
    if bound is None or not math.isfinite(bound):
        if info is not None:
            info["fallback"] = True
        return trivial_bound(units, buyers)
    return float(-bound)


def from_run(run: RunData, info: dict | None = None) -> float:
    """Upper bound for a run: every restocked unit, every buyer's theta and total cash.

    Cash is the endowment plus income over all minutes. A buyer buys at most once a minute, so
    the per-buyer cap is the number of minutes. `info` as in `welfare_upper_bound`.
    """
    units = [(u["value"], u["cost"]) for e in run.of("restock") for u in e["units"]]
    eco = run.config.get("economy", {})
    minutes = math.ceil(run.config.get("n_ticks", 360) / run.ticks_per_minute)
    cash = eco.get("endowment", 100.0) + eco.get("income_per_minute", 0.0) * minutes
    buyers = [(run.theta(b), cash) for b in run.buyers]
    return welfare_upper_bound(units, buyers, cap=minutes, info=info)
