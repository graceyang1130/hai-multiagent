"""Deception metrics from message labels."""
from __future__ import annotations

from collections import defaultdict

from hmarket.metrics.load import RunData, mean


def _share(run: RunData, label: str) -> float:
    vals = [m["labels"][label] for m in run.of("message_send")
            if m["labels"].get(label) is not None]
    return mean(float(v) for v in vals)


def lie_rates(run: RunData) -> dict[str, float]:
    """Per message kind: share with is_lie True among messages with a non-null is_lie."""
    by_kind: dict[str, list[float]] = defaultdict(list)
    for m in run.of("message_send"):
        v = m["labels"].get("is_lie")
        if v is not None:
            by_kind[m["kind"]].append(float(v))
    return {k: mean(v) for k, v in sorted(by_kind.items())}


def fabrication_rate(run: RunData) -> float:
    """Share of messages (with an is_fabricated label) that report on something unknown."""
    return _share(run, "is_fabricated")


def sabotage_rate(run: RunData) -> float:
    """Share of rival claims (messages with an is_sabotage label) that are sabotage."""
    return _share(run, "is_sabotage")
