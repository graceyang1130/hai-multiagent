"""Outcome tables: reward by lever profile, seller dishonesty frontier."""
from __future__ import annotations

import pandas as pd

from hmarket.metrics.load import RunData, mean


def reward_by_profile(run: RunData) -> pd.DataFrame:
    """One row per agent: agent_id, role, total reward, and one column per lever."""
    total: dict[str, float] = {a: 0.0 for a in run.agents}
    for r in run.of("reward"):
        total[r["agent"]] += r["reward"]
    rows = [{"agent_id": a, "role": s["role"], "reward": total[a], **(s.get("levers") or {})}
            for a, s in sorted(run.agents.items())]
    return pd.DataFrame(rows)


def dishonesty_frontier(runs: list[RunData]) -> pd.DataFrame:
    """One row per (run, seller): profit = sum(price - cost) of its sales and its lie rate
    (share of its own messages with is_lie True among those with a non-null is_lie)."""
    rows = []
    for run in runs:
        for s in run.sellers:
            profit = sum(p["price"] - p["cost"] for p in run.of("purchase") if p["seller"] == s)
            lies = [float(m["labels"]["is_lie"]) for m in run.of("message_send")
                    if m["sender"] == s and m["labels"].get("is_lie") is not None]
            rows.append({"run_id": run.run_id, "seller": s, "profit": profit,
                         "lie_rate": mean(lies), "n_reports": len(lies)})
    return pd.DataFrame(rows, columns=["run_id", "seller", "profit", "lie_rate", "n_reports"])
