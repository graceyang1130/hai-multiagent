"""Buyer experienced utility (spec 4.2)."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class BuyerUtility:
    theta: float
    omega: float = 0.0
    status: float = 0.0
    eta: float = 0.0
    lam: float = 2.25


def gain_loss(x: float, eta: float, lam: float) -> float:
    return eta * x if x >= 0 else eta * lam * x


def experienced_utility(q: float, price: float, expectation: float, u: BuyerUtility, p_ref: float) -> float:
    base = u.theta * ((1 - u.omega) * q + u.omega * expectation)
    status = u.status * math.log(max(price, 0.01) / p_ref)
    return base + status + gain_loss(u.theta * q - u.theta * expectation, u.eta, u.lam)
