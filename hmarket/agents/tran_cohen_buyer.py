"""Tran & Cohen reputation-threshold buyer (design spec section 2; constants are ours).

Per seller: reputation r in [-1, 1] (starts 0) and expected value f (starts at the value-range
midpoint). After each purchase of realized value q = utility / θ and surplus v = utility - price:
f <- f + ALPHA (q - f); r moves toward +1 by MU when v >= 0, toward -1 by NU (negative) when
v < 0, using (1 - r) when r >= 0 and (1 + r) when r < 0.
Choice (no purchase yet this minute): with probability EXPLORE, or when no reputable seller has
an affordable listing, buy a uniformly random affordable listing from a seller that is not
disreputable; otherwise buy the affordable listing from a reputable seller with the highest
θ·f - price, only if positive. Never buys from a disreputable seller; waits when nothing
qualifies. Rates every purchase truthfully with q (ratings enabled); sends no messages.
"""
from __future__ import annotations

import numpy as np

from hmarket.agents.base import BaseAgent
from hmarket.sim.config import ChannelConfig
from hmarket.sim.population import AgentSpec
from hmarket.sim.types import Decision, Observation

ALPHA = 0.3
MU = 0.2
NU = -0.4
REPUTABLE = 0.4
DISREPUTABLE = -0.4
EXPLORE = 0.1


class TranCohenBuyer(BaseAgent):
    def __init__(self, spec: AgentSpec, rng: np.random.Generator,
                 value_range: tuple[float, float], channels: ChannelConfig | None = None):
        super().__init__(spec, rng)
        ch = channels if channels is not None else ChannelConfig()
        self._can_rate = ch.ratings_enabled
        lo, hi = value_range
        self.lo, self.hi = float(lo), float(hi)
        self.theta = spec.utility.theta if spec.utility is not None else 1.0
        self.reputation: dict[str, float] = {}
        self.expected: dict[str, float] = {}
        self._n: dict[str, int] = {}
        self._n_seen = 0
        self._seller_ids: list[str] = []

    def _ensure(self, seller: str) -> None:
        if seller not in self.reputation:
            self.reputation[seller] = 0.0
            self.expected[seller] = (self.lo + self.hi) / 2
            self._n[seller] = 0

    def act(self, obs: Observation) -> Decision:
        dec = Decision()
        self._seller_ids = list(obs.seller_ids)
        for s in obs.seller_ids:
            self._ensure(s)
        new = obs.purchases[self._n_seen:]
        self._n_seen = len(obs.purchases)
        for rec in new:
            q = rec.utility / self.theta
            self._learn(rec.seller_id, q, rec.utility - rec.price)
            if self._can_rate:
                dec.ratings.append((rec.seller_id, float(min(self.hi, max(self.lo, q)))))
        if not obs.bought_this_minute:
            self._choose(obs, dec)
        return dec

    def _learn(self, s: str, q: float, v: float) -> None:
        self._ensure(s)
        self.expected[s] += ALPHA * (q - self.expected[s])
        r = self.reputation[s]
        rate = MU if v >= 0 else NU
        self.reputation[s] = r + rate * ((1 - r) if r >= 0 else (1 + r))
        self._n[s] += 1

    def _choose(self, obs: Observation, dec: Decision) -> None:
        options = [lst for lst in obs.listings if lst.price <= obs.cash]
        for lst in options:
            self._ensure(lst.seller_id)
        ok = [lst for lst in options if self.reputation[lst.seller_id] > DISREPUTABLE]
        reputable = [lst for lst in ok if self.reputation[lst.seller_id] >= REPUTABLE]
        lst = None
        if not ok:
            return
        if not reputable or self.rng.random() < EXPLORE:
            lst = ok[int(self.rng.integers(len(ok)))]
        else:
            best = max(reputable, key=lambda x: self.theta * self.expected[x.seller_id] - x.price)
            if self.theta * self.expected[best.seller_id] - best.price > 0:
                lst = best
        if lst is not None:
            dec.purchase = lst.unit_id
            dec.purchase_expectation = float(self.expected[lst.seller_id])

    def belief_summary(self) -> dict:
        """{"beliefs": {seller: [f, n]}, "reputation": {seller: r}} (JSON-safe floats)."""
        return {"beliefs": {s: [float(self.expected[s]), int(self._n[s])]
                            for s in self._seller_ids if s in self.reputation},
                "reputation": {s: float(self.reputation[s])
                               for s in self._seller_ids if s in self.reputation}}

    def final_summary(self) -> dict:
        return self.belief_summary()
