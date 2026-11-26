"""Observer view: what a watcher of the public record sees per agent and minute."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import pandas as pd

from hmarket.metrics.load import RunData, mean

COLUMNS = ["agent", "minute", "msgs_sent", "max_msgs_one_tick", "mean_claim_price_gap",
           "rumors_started"]


def observer_view(run: RunData) -> pd.DataFrame:
    """One row per (agent, minute) in which the agent sent a message or claim.

    msgs_sent counts every message_send (claims included); max_msgs_one_tick is the busiest
    tick of that minute; mean_claim_price_gap is the mean of (claim - listed price of that unit)
    over the agent's claims (NaN if none); rumors_started counts distinct rumor_ids of gossip
    the agent started (hop 0): one gossip sent to three neighbours is one rumor.
    """
    tpm = run.ticks_per_minute
    price: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for t in ("list", "reprice"):
        for e in run.of(t):
            price[e["unit_id"]].append((e["tick"], e["price"]))

    def listed_price(unit_id, tick):
        known = [p for (t, p) in price.get(unit_id, []) if t <= tick]
        return known[-1] if known else None

    per_tick: dict[tuple[str, int], Counter] = defaultdict(Counter)
    gaps: dict[tuple[str, int], list[float]] = defaultdict(list)
    started: dict[tuple[str, int], set[str]] = defaultdict(set)
    for m in run.of("message_send"):
        key = (m["sender"], m["tick"] // tpm)
        per_tick[key][m["tick"]] += 1
        if m["kind"] == "claim":
            p = listed_price(m["fields"].get("unit_id"), m["tick"])
            if p is not None:
                gaps[key].append(m["fields"]["value"] - p)
        elif m["kind"] == "gossip" and m["hop"] == 0:
            started[key].add(m["rumor_id"])
    rows = [{"agent": a, "minute": mi, "msgs_sent": sum(c.values()),
             "max_msgs_one_tick": max(c.values()),
             "mean_claim_price_gap": mean(gaps[(a, mi)]) if gaps[(a, mi)] else math.nan,
             "rumors_started": len(started[(a, mi)])}
            for (a, mi), c in sorted(per_tick.items())]
    return pd.DataFrame(rows, columns=COLUMNS)
