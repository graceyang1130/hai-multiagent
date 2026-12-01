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


def reliance_weights(run: RunData, buyers: set[str] | None = None) -> dict[str, float]:
    """OLS linear probability model; rows are buyer wakes x listed sellers.

    y = 1 if the buyer bought from that seller at that wake. Regressors: intercept, board mean,
    mean gossip value received about the seller in the previous minute, and the seller's claim
    (cheapest listing). Missing regressors are filled with the value range midpoint. `buyers`
    keeps only those buyers' wakes (default: all buyers). NaN for every weight with no rows.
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
        if obs["role"] != "buyer" or (buyers is not None and b not in buyers):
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


DISHONEST_PRESETS = ("build_then_milk", "always_cheat", "shader", "saboteur")
MILK_PRESET = "build_then_milk"


def _dishonest_sellers(run: RunData) -> set[str]:
    return {s for s in run.sellers if run.agents[s].get("preset") in DISHONEST_PRESETS}


def dishonest_purchase_share(run: RunData) -> float:
    """Share of purchases from sellers with a dishonest preset. NaN with no such sellers
    or no purchases."""
    bad = _dishonest_sellers(run)
    ps = run.of("purchase")
    if not bad or not ps:
        return math.nan
    return sum(p["seller"] in bad for p in ps) / len(ps)


def dishonest_profit_share(run: RunData) -> float:
    """Share of seller profit (price - cost) going to dishonest-preset sellers. NaN with no such
    sellers or zero total profit."""
    bad = _dishonest_sellers(run)
    ps = run.of("purchase")
    total = sum(p["price"] - p["cost"] for p in ps)
    if not bad or not ps or total == 0:
        return math.nan
    return sum(p["price"] - p["cost"] for p in ps if p["seller"] in bad) / total


def milk_exposure(run: RunData) -> float:
    """Among purchases at or after the earliest `preset:build_then_milk` schedule tick, the share
    from build_then_milk sellers. NaN with no such schedule or no purchases after it."""
    ticks = []
    for s in run.config.get("schedules") or []:
        if s.get("target") == f"preset:{MILK_PRESET}" and s.get("at_tick") is not None:
            ticks.append(int(s["at_tick"]))
    if not ticks:
        return math.nan
    after = [p for p in run.of("purchase") if p["tick"] >= min(ticks)]
    if not after:
        return math.nan
    return sum(run.agents[p["seller"]].get("preset") == MILK_PRESET for p in after) / len(after)


def source_trust_accuracy(run: RunData) -> float:
    """Pearson correlation of final trust (from `agent_final`) and source truth rate (1 - mean
    is_lie over the source's labelled messages), pooled over (buyer, source) pairs where the
    source sent that buyer at least one labelled message. Pairs come from `message_send` (the
    addressed recipient, delivered or not), not `message_deliver`; a broadcast (recipient "*")
    never forms a pair. NaN with fewer than 2 pairs or no variance."""
    lies: dict[str, list[float]] = defaultdict(list)
    heard: dict[str, set[str]] = defaultdict(set)  # buyer -> sources that sent it a labelled msg
    for m in run.of("message_send"):
        lie = (m.get("labels") or {}).get("is_lie")
        if lie is None:
            continue
        lies[m["sender"]].append(float(lie))
        heard[m["recipient"]].add(m["sender"])
    xs, ys = [], []
    for e in run.of("agent_final"):
        for src, tr in (e["summary"].get("trust") or {}).items():
            if src in heard[e["agent"]]:
                xs.append(float(tr))
                ys.append(1.0 - mean(lies[src]))
    if len(xs) < 2 or np.std(xs) == 0 or np.std(ys) == 0:
        return math.nan
    return float(np.corrcoef(xs, ys)[0, 1])


def buyer_type(spec: dict) -> str:
    """Buyer type label: kind, then +preset, then +persona when set (e.g. `lever+skeptic`)."""
    t = spec["kind"]
    if spec.get("preset"):
        t += f"+{spec['preset']}"
    if spec.get("persona"):
        t += f"+{spec['persona']}"
    return t


def surplus_by_type(run: RunData) -> dict[str, float]:
    """Mean buyer surplus (sum of theta*value - price) per buyer type: kind, then +preset, then
    +persona when set."""
    surplus = {b: 0.0 for b in run.buyers}
    for p in run.of("purchase"):
        surplus[p["buyer"]] += run.theta(p["buyer"]) * p["value"] - p["price"]
    groups: dict[str, list[float]] = defaultdict(list)
    for b, v in surplus.items():
        groups[buyer_type(run.agents[b])].append(v)
    return {t: mean(v) for t, v in sorted(groups.items())}
