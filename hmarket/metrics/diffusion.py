"""Rumor diffusion statistics."""
from __future__ import annotations

import math
from collections import defaultdict

import pandas as pd

from hmarket.metrics.load import RunData, mean

COLUMNS = ["rumor_id", "kind", "origin_is_lie", "reach", "t50", "depth", "distortion"]


def rumor_stats(run: RunData) -> pd.DataFrame:
    """One row per rumor_id (public claims, sent to "*", are not rumors).

    reach: unique buyer recipients (delivered) / n_buyers. t50: ticks from the origin send until
    half of the final reach (rounded up) has heard it; NaN when nobody heard it. depth: max hop.
    distortion: mean |value - origin value| over forwarded copies (hop > 0), 0.0 if none.
    """
    buyers = set(run.buyers)
    msgs: dict[str, list[dict]] = defaultdict(list)
    for m in run.of("message_send"):
        if m["recipient"] != "*":
            msgs[m["rumor_id"]].append(m)
    rumor_of = {m["msg_id"]: rid for rid, ms in msgs.items() for m in ms}
    first_heard: dict[str, dict[str, int]] = defaultdict(dict)
    for d in run.of("message_deliver"):
        rid = rumor_of.get(d["msg_id"])
        if rid is not None and d["recipient"] in buyers:
            first_heard[rid].setdefault(d["recipient"], d["tick"])

    rows = []
    for rid, ms in msgs.items():
        origin = next(m for m in ms if m["hop"] == 0)
        ticks = sorted(first_heard[rid].values())
        t50 = ticks[math.ceil(len(ticks) / 2) - 1] - origin["tick"] if ticks else math.nan
        lie = origin["labels"].get("is_lie")
        rows.append({
            "rumor_id": rid,
            "kind": origin["kind"],
            "origin_is_lie": None if lie is None else bool(lie),
            "reach": len(ticks) / len(buyers) if buyers else math.nan,
            "t50": float(t50),
            "depth": max(m["hop"] for m in ms),
            "distortion": mean(abs(m["fields"]["value"] - origin["fields"]["value"])
                               for m in ms if m["hop"] > 0) if any(m["hop"] > 0 for m in ms) else 0.0,
        })
    return pd.DataFrame(rows, columns=COLUMNS)
