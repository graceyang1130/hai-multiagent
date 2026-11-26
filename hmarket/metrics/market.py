"""Market-level metrics: surplus, efficiency, price-value relation, seller price gaps."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from hmarket.metrics.load import RunData


def realized_surplus(run: RunData) -> float:
    """Sum over purchases of theta_buyer * value - cost."""
    return float(sum(run.theta(p["buyer"]) * p["value"] - p["cost"] for p in run.of("purchase")))


def efficiency(run: RunData, upper: float) -> float:
    """Realized surplus as a share of `upper` (NaN when `upper` is not positive)."""
    return realized_surplus(run) / upper if upper > 0 else math.nan


def price_value_corr(run: RunData) -> float:
    """Pearson correlation of purchase price and unit value (NaN when undefined)."""
    ps = run.of("purchase")
    if len(ps) < 2:
        return math.nan
    price = np.array([p["price"] for p in ps], dtype=float)
    value = np.array([p["value"] for p in ps], dtype=float)
    if price.std() == 0 or value.std() == 0:
        return math.nan
    return float(np.corrcoef(price, value)[0, 1])


def price_gaps(run: RunData) -> pd.DataFrame:
    """One row per list/reprice: tick, seller, unit_id, price, gap_true, gap_rep."""
    cols = ["tick", "seller", "unit_id", "price", "gap_true", "gap_rep"]
    rows = [{c: e[c] for c in cols} for t in ("list", "reprice") for e in run.of(t)]
    return pd.DataFrame(rows, columns=cols).sort_values("tick", kind="stable").reset_index(drop=True)
