"""Fixed binning of `MarketParallelEnv`'s Dict actions into one MultiDiscrete vector.

Stable-Baselines3 cannot take the mixed Discrete/Box Dict action space, so each continuous field
is snapped to a bin table.

Buyer vector `[max_listings+1, max_listings+1, 11, 12]`: choice, gossip (both as in the Dict
action), gossip_value (bin i -> `value_bins[i]`), rate (bin 0 -> -1.0 = no rating, bin i>0 ->
`value_bins[i-1]`). Seller vector `[9]*stock + [9]*stock + [n_sellers+1]`: price_mult bin per
own-unit slot, claim_inflation bin per slot, sabotage target (0 = none).

`from_env(to_env(x)) == x` for every valid vector x; `from_env` of an arbitrary action snaps each
field to its nearest bin (a rate below 0 means bin 0).
"""
from __future__ import annotations

import numpy as np

from hmarket.sim.config import SimConfig

PRICE_MULT_BINS = (0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0)
INFLATION_BINS = tuple(range(9))
N_VALUE_BINS = 11


def _nearest(bins: np.ndarray, x) -> int:
    return int(np.argmin(np.abs(bins - float(x))))


class ActionTable:
    def __init__(self, role: str, cfg: SimConfig, max_listings: int = 32):
        if role not in ("buyer", "seller"):
            raise ValueError(f"role must be 'buyer' or 'seller', got {role!r}")
        self.role, self.max_listings = role, max_listings
        self.stock, self.n_sellers = cfg.economy.stock, cfg.sellers.n
        lo, hi = cfg.economy.value_range
        self.value_bins = np.linspace(lo, hi, N_VALUE_BINS)
        self.price_bins = np.array(PRICE_MULT_BINS)
        self.inflation_bins = np.array(INFLATION_BINS, float)
        if role == "buyer":
            self.nvec = np.array([max_listings + 1, max_listings + 1, N_VALUE_BINS,
                                  N_VALUE_BINS + 1], np.int64)
        else:
            k = self.stock
            self.nvec = np.array([len(PRICE_MULT_BINS)] * k + [len(INFLATION_BINS)] * k
                                 + [self.n_sellers + 1], np.int64)

    def to_env(self, md) -> dict:
        md = np.asarray(md, np.int64)
        if md.shape != self.nvec.shape or (md < 0).any() or (md >= self.nvec).any():
            raise ValueError(f"action {md.tolist()} outside nvec {self.nvec.tolist()}")
        f32 = np.float32
        if self.role == "buyer":
            c, g, v, r = (int(i) for i in md)
            return {"choice": c, "gossip": g,
                    "gossip_value": np.array([self.value_bins[v]], f32),
                    "rate": np.array([-1.0 if r == 0 else self.value_bins[r - 1]], f32)}
        k = self.stock
        return {"price_mult": self.price_bins[md[:k]].astype(f32),
                "claim_inflation": self.inflation_bins[md[k:2 * k]].astype(f32),
                "sabotage": int(md[2 * k])}

    def from_env(self, action: dict) -> np.ndarray:
        if self.role == "buyer":
            rate = float(np.asarray(action["rate"]).ravel()[0])
            return np.array([
                int(action["choice"]), int(action["gossip"]),
                _nearest(self.value_bins, np.asarray(action["gossip_value"]).ravel()[0]),
                0 if rate < 0 else 1 + _nearest(self.value_bins, rate)], np.int64)
        pm = [_nearest(self.price_bins, x) for x in np.asarray(action["price_mult"]).ravel()]
        ci = [_nearest(self.inflation_bins, x)
              for x in np.asarray(action["claim_inflation"]).ravel()]
        return np.array(pm + ci + [int(action["sabotage"])], np.int64)
