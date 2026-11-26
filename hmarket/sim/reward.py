"""Per-step rewards."""
from __future__ import annotations

import math


def money_value(m: float, a: float) -> float:
    return m if a == 0 else (1 - math.exp(-a * m)) / a


def buyer_step_reward(u: float, cash_before: float, cash_after: float, a: float) -> float:
    return u + money_value(cash_after, a) - money_value(cash_before, a)


def seller_step_reward(price: float, cost: float) -> float:
    return price - cost
