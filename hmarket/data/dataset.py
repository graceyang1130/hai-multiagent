"""Training data from event logs: one row per (run, agent, wake) with the observation, the
decision events, the product of the logged action probabilities and the attributed reward."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from hmarket.events.writer import read_events
from hmarket.sim.types import (
    Activity, BoardEntry, Listing, Message, MsgFields, MsgKind, Observation, PurchaseRecord, Unit,
)
from hmarket.wrappers.rl_env import encode_observation

# (event type, field naming the acting agent)
_DECISION_EVENTS = {"purchase": "buyer", "list": "seller", "reprice": "seller", "rate": "buyer",
                    "message_send": "sender", "intent": "agent", "offer": "seller"}


def _is_decision(ev: dict) -> bool:
    if ev["type"] == "purchase":
        return ev.get("via") != "offer"  # an accepted offer is the seller's action
    if ev["type"] == "offer":
        return ev.get("outcome") != "expired"  # expiry is not a decision
    return True


def _action_prob(probs: dict) -> float | None:
    """Product of the observe event's action_probs (waiting included); None when empty or any
    is None (LLM agents)."""
    vals = list(probs.values())
    if not vals or any(v is None for v in vals):
        return None
    return math.prod(vals)


def _load_run(run_dir: Path, roles: set[str] | None) -> tuple[list[dict], dict[str, float]]:
    run_dir = Path(run_dir)
    specs: dict[str, dict] = {}
    cfg: dict = {}
    wakes: dict[str, list[int]] = {}
    observes: dict[tuple[str, int], dict] = {}
    decisions: dict[tuple[str, int], dict] = {}
    rewards: dict[str, list[tuple[int, float]]] = {}
    last_tick = 0
    for ev in read_events(run_dir / "events.jsonl"):
        typ, tick = ev["type"], ev["tick"]
        last_tick = tick
        if typ == "run_start":
            cfg = ev["config"]
            specs = {a["agent_id"]: a for a in ev["agents"]}
        elif typ == "wake":
            wakes.setdefault(ev["agent"], []).append(tick)
        elif typ == "observe":
            observes[(ev["agent"], tick)] = ev
        elif typ == "reward":
            rewards.setdefault(ev["agent"], []).append((tick, ev["reward"]))
        elif typ in _DECISION_EVENTS and _is_decision(ev):
            aid = ev[_DECISION_EVENTS[typ]]
            decisions.setdefault((aid, tick), {}).setdefault(typ, []).append(ev)

    heldout = cfg.get("tags", {}).get("heldout") == "true"
    econ = cfg.get("economy", {})
    rows = []
    unattributed = {}
    for aid, rw in rewards.items():
        if aid not in wakes and (roles is None or specs[aid]["role"] in roles):
            unattributed[aid] = sum(r for _, r in rw)
    for aid, ticks in wakes.items():
        spec = specs[aid]
        if roles is not None and spec["role"] not in roles:
            continue
        rw = rewards.get(aid, [])
        for i, t in enumerate(ticks):
            start = t if i else -1  # rewards before the first wake go to the first row
            end = ticks[i + 1] if i + 1 < len(ticks) else last_tick + 1
            dec = decisions.get((aid, t), {})
            ob = observes[(aid, t)]
            rows.append({
                "run_id": run_dir.name, "tick": t, "agent_id": aid, "role": spec["role"],
                "kind": spec["kind"], "obs": ob["obs"], "decision": dec,
                "action_prob": _action_prob(ob.get("action_probs", {})),
                "reward": sum(r for rt, r in rw if start <= rt < end),
                "levers": spec["levers"], "heldout": heldout,
                "endowment": econ.get("endowment", 100.0), "stock": econ.get("stock", 3),
                "n_sellers": cfg.get("sellers", {}).get("n"),
            })
    return rows, unattributed


def load_transitions(run_dirs: list[Path], roles: set[str] | None = None) -> pd.DataFrame:
    """One row per (run, agent, wake). An agent's reward is attributed to the wake whose window
    [its tick, its next wake) contains it; rewards before an agent's first wake (e.g. a seller
    paid while asleep) go to its first row, so row rewards sum to the run totals. Agents that
    never wake get no rows; their reward totals (summed over runs) are returned in
    `df.attrs["unattributed_rewards"]` ({agent_id: total}, empty if none)."""
    rows, unattributed = [], {}
    for d in run_dirs:
        r, u = _load_run(d, roles)
        rows += r
        for aid, tot in u.items():
            unattributed[aid] = unattributed.get(aid, 0.0) + tot
    df = pd.DataFrame(rows, columns=[
        "run_id", "tick", "agent_id", "role", "kind", "obs", "decision", "action_prob", "reward",
        "levers", "heldout", "endowment", "stock", "n_sellers"])
    df.attrs["unattributed_rewards"] = unattributed
    return df


def _to_obs(d: dict) -> Observation:
    msg = lambda m: Message(**{**m, "kind": MsgKind(m["kind"]), "fields": MsgFields(**m["fields"])})
    return Observation(
        **{**d,
           "listings": [Listing(**x) for x in d["listings"]],
           "inbox": [msg(m) for m in d["inbox"]],
           "board": {k: BoardEntry(**v) for k, v in d["board"].items()},
           "activity": {k: Activity(**v) for k, v in d["activity"].items()},
           "purchases": [PurchaseRecord(**p) for p in d["purchases"]],
           "own_units": [Unit(**u) for u in d["own_units"]],
           "own_sales": [tuple(s) for s in d["own_sales"]]})


def to_arrays(df: pd.DataFrame, max_listings: int = 32, max_inbox: int = 16) -> dict[str, np.ndarray]:
    """obs (n, obs_dim) float32, reward (n,), action_prob (n,) with NaN for None, heldout (n,)."""
    obs = [encode_observation(_to_obs(r.obs), max_listings, max_inbox, n_sellers=r.n_sellers,
                              endowment=r.endowment, stock=r.stock)
           for r in df.itertuples()]
    return {
        "obs": np.stack(obs).astype(np.float32) if obs else np.zeros((0, 0), np.float32),
        "reward": df["reward"].to_numpy(np.float64),
        "action_prob": df["action_prob"].astype(float).to_numpy(np.float64),
        "heldout": df["heldout"].to_numpy(bool),
    }


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, heldout)."""
    return df[~df["heldout"]].reset_index(drop=True), df[df["heldout"]].reset_index(drop=True)
