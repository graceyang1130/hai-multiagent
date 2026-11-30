"""Buyer cognition primitives (spec 5.1): Normal beliefs about sellers, Beta trust in sources,
and the certainty equivalent used for willingness to pay."""
from __future__ import annotations

import math

import numpy as np
from scipy.special import logsumexp


class BeliefBook:
    """Per seller, a Normal belief (μ, τ) about value on the q̂ scale, starting from the prior."""

    def __init__(self, prior_mu: float = 10.0, prior_tau: float = 1 / 25):
        self.prior_mu = float(prior_mu)
        self.prior_tau = float(prior_tau)
        self._b: dict[str, tuple[float, float]] = {}

    def _get(self, seller: str) -> tuple[float, float]:
        return self._b.setdefault(seller, (self.prior_mu, self.prior_tau))

    def mu(self, seller: str) -> float:
        return self._get(seller)[0]

    def tau(self, seller: str) -> float:
        return self._get(seller)[1]

    def set(self, seller: str, mu: float, tau: float) -> None:
        self._b[seller] = (float(mu), float(tau))

    def update(self, seller: str, y: float, tau_s: float, w: float) -> None:
        """Precision-weighted update: τ' = τ + w·τ_s, μ' = (τμ + wτ_s·y)/τ'."""
        mu, tau = self._get(seller)
        wt = float(w) * float(tau_s)
        if wt <= 0:
            return
        tau2 = tau + wt
        self._b[seller] = ((tau * mu + wt * float(y)) / tau2, tau2)

    def decay(self, memory: float) -> None:
        """Forgetting toward the prior: τ ← τ0 + memory·(τ − τ0), never below τ0, for every
        seller held (μ unchanged). Evidence fades; a seller never observed again ends at the
        prior precision, not at zero (which would make its belief infinitely vague)."""
        p = self.prior_tau
        self._b = {s: (mu, max(p, p + memory * (tau - p))) for s, (mu, tau) in self._b.items()}


class TrustBook:
    """Per source, Beta(a, b) starting at Beta(1, 1); trust = a/(a + b)."""

    def __init__(self):
        self._ab: dict[str, tuple[float, float]] = {}

    def _get(self, source: str) -> tuple[float, float]:
        return self._ab.get(source, (1.0, 1.0))

    def score(self, source: str, accurate: bool) -> None:
        a, b = self._get(source)
        self._ab[source] = (a + 1.0, b) if accurate else (a, b + 1.0)

    def trust(self, source: str) -> float:
        a, b = self._get(source)
        return a / (a + b)

    def with_evidence(self) -> dict[str, float]:
        """trust of every source with evidence (a or b above the prior of 1)."""
        return {s: a / (a + b) for s, (a, b) in sorted(self._ab.items()) if a > 1.0 or b > 1.0}

    def decay(self, memory: float) -> None:
        """Old counts decay by `memory`: the evidence above the Beta(1, 1) prior shrinks."""
        self._ab = {s: (1.0 + memory * (a - 1.0), 1.0 + memory * (b - 1.0))
                    for s, (a, b) in self._ab.items()}


def certainty_equivalent(samples: np.ndarray, rho: float) -> float:
    """Exponential-utility CE of an empirical distribution: −(1/ρ)·(logsumexp(−ρx) − ln n);
    the mean when ρ < 1e-9. Stable for heavy lower tails (no overflow)."""
    x = np.asarray(samples, dtype=float)
    if rho < 1e-9:
        return float(x.mean())
    return float(-(logsumexp(-rho * x) - math.log(x.size)) / rho)
