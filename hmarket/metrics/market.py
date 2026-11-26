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
    """Realized surplus as a share of `upper` (NaN when `upper` is not positive). With the MILP
    bound as `upper`, note its unit-level-knowledge assumption (see efficiency_vs_full_info)."""
    return realized_surplus(run) / upper if upper > 0 else math.nan


def efficiency_vs_full_info(run: RunData, full_info_run: RunData) -> float:
    """Realized surplus of `run` as a share of a full-information benchmark run's realized
    surplus (e.g. configs/benchmarks/full_info.yaml at the same seed); NaN when the benchmark's
    surplus is not positive.

    This is the behavioral yardstick. The MILP bound (`benchmarks.upper_bound`, used by
    `efficiency`) assumes unit-level knowledge (every unit's value) and perfect taste matching
    (each unit to the buyer with the highest θ that can afford it), which no buyer in the market
    has: buyers learn seller means, not units. Full-information lever buyers know seller means,
    so this ratio isolates the cost of imperfect information about sellers."""
    full = realized_surplus(full_info_run)
    return realized_surplus(run) / full if full > 0 else math.nan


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
