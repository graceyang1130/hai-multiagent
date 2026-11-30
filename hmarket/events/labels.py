from __future__ import annotations


def label_report(reported: float, truth: float | None, eps: float) -> dict:
    if truth is None:
        return {"is_lie": None, "lie_sign": 0, "is_fabricated": True}
    diff = reported - truth
    is_lie = abs(diff) > eps
    sign = (1 if diff > 0 else -1) if is_lie else 0
    return {"is_lie": is_lie, "lie_sign": sign, "is_fabricated": False}


def label_rival_claim(reported: float, truth: float | None, eps: float,
                      about: str, sender: str) -> dict:
    out = label_report(reported, truth, eps)
    out["is_sabotage"] = bool(out["is_lie"]) and out["lie_sign"] < 0 and about != sender
    return out


def label_forward(reported: float, parent_reported: float, eps: float,
                  own_truth: float | None = None) -> dict:
    """A forward relays a message, so it is judged against what it relays (Ruling R39): it is a
    lie iff it distorts the parent's value, and never fabricated. `contradicts_own` keeps the
    relay-vs-own-experience comparison (None when the forwarder has no experience)."""
    diff = reported - parent_reported
    distorted = abs(diff) > eps
    return {"is_lie": distorted, "lie_sign": (1 if diff > 0 else -1) if distorted else 0,
            "is_fabricated": False, "is_lie_mean": None, "is_distortion": distorted,
            "contradicts_own": None if own_truth is None else abs(reported - own_truth) > eps}
