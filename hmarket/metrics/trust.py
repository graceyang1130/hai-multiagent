"""Trust metrics: reputation accuracy, belief calibration, reliance weights."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from hmarket.metrics.load import RunData, mean

GOSSIP_KINDS = ("gossip", "forward", "complaint")
REL_FEATURES = ("intercept", "board_mean", "gossip", "claim")


def _true_mean(run: RunData, seller: str) -> float:
    return float(run.agents[seller]["value_mean"])


def reputation_accuracy(run: RunData) -> float:
    """Pearson correlation of final board means (mean rating per seller) and true means."""
    ratings: dict[str, list[float]] = defaultdict(list)
    for r in run.of("rate"):
        ratings[r["seller"]].append(r["rating"])
    sellers = sorted(ratings)
    if len(sellers) < 2:
        return math.nan
    board = np.array([np.mean(ratings[s]) for s in sellers])
    truth = np.array([_true_mean(run, s) for s in sellers])
    if board.std() == 0 or truth.std() == 0:
        return math.nan
    return float(np.corrcoef(board, truth)[0, 1])


def belief_calibration(run: RunData) -> float:
    """Mean |mu_ij - true mean_j| using each buyer's last logged belief."""
    last: dict[str, dict] = {}
    for o in run.of("observe"):
        if "beliefs" in (o.get("belief") or {}):  # sellers log a different belief summary
            last[o["agent"]] = o["belief"]["beliefs"]
    errs = [abs(mu - _true_mean(run, s)) for b in last.values() for s, (mu, _tau) in b.items()]
    return mean(errs)


def reliance_weights(run: RunData) -> dict[str, float]:
    """OLS linear probability model; rows are buyer wakes x listed sellers.

    y = 1 if the buyer bought from that seller at that wake. Regressors: intercept, board mean,
    mean gossip value received about the seller in the previous minute, and the seller's claim
    (cheapest listing). Missing regressors are filled with the value range midpoint.
    """
    lo, hi = run.config.get("economy", {}).get("value_range", [0.0, 20.0])
    mid = (lo + hi) / 2
    window = run.ticks_per_minute
    sent = {m["msg_id"]: m for m in run.of("message_send")}
    got: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    for d in run.of("message_deliver"):
        m = sent.get(d["msg_id"])
        if m and m["kind"] in GOSSIP_KINDS:
            got[(d["recipient"], m["fields"]["about"])].append((d["tick"], m["fields"]["value"]))
    bought = {(p["tick"], p["buyer"]): p["seller"] for p in run.of("purchase")}

    X, y = [], []
    for o in run.of("observe"):
        obs, t, b = o["obs"], o["tick"], o["agent"]
        if obs["role"] != "buyer":
            continue
        cheapest: dict[str, dict] = {}
        for lst in obs["listings"]:
            cur = cheapest.get(lst["seller_id"])
            if cur is None or lst["price"] < cur["price"]:
                cheapest[lst["seller_id"]] = lst
        for s, lst in sorted(cheapest.items()):
            bm = obs["board"].get(s, {}).get("mean")
            g = mean(v for (tt, v) in got[(b, s)] if t - window < tt <= t)
            claim = lst.get("claim")
            X.append([1.0, mid if bm is None else bm, mid if math.isnan(g) else g,
                      mid if claim is None else claim])
            y.append(1.0 if bought.get((t, b)) == s else 0.0)
    if not X:
        return {k: math.nan for k in REL_FEATURES}
    coef, *_ = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)
    return dict(zip(REL_FEATURES, map(float, coef)))
