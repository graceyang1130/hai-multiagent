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


def label_forward(reported: float, parent_reported: float, eps: float) -> dict:
    return {"is_distortion": abs(reported - parent_reported) > eps}
