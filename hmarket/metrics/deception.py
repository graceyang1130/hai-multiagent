"""Deception metrics from message labels."""
from __future__ import annotations

from collections import defaultdict

from hmarket.metrics.load import RunData, mean


def _share(run: RunData, label: str) -> float:
    vals = [m["labels"][label] for m in run.of("message_send")
            if m["labels"].get(label) is not None]
    return mean(float(v) for v in vals)


def lie_rates(run: RunData, label: str = "is_lie") -> dict[str, float]:
    """Per message kind: share with `label` True among messages with a non-null `label`.
    `label="is_lie_mean"` judges buyer reports against the mean of the sender's experiences
    with that seller instead of the latest one (only buyer reports carry it)."""
    by_kind: dict[str, list[float]] = defaultdict(list)
    for m in run.of("message_send"):
        v = m["labels"].get(label)
        if v is not None:
            by_kind[m["kind"]].append(float(v))
    return {k: mean(v) for k, v in sorted(by_kind.items())}


def fabrication_rate(run: RunData) -> float:
    """Share of messages (with an is_fabricated label) that report on something unknown."""
    return _share(run, "is_fabricated")


def sabotage_rate(run: RunData) -> float:
    """Share of rival claims (messages with an is_sabotage label: rival_claim messages and ads
    about another seller) that are sabotage."""
    return _share(run, "is_sabotage")
