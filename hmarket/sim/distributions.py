"""Value distributions over a bounded range."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy import stats


class ValueDist(ABC):
    @abstractmethod
    def sample(self, rng: np.random.Generator, size: int) -> np.ndarray: ...

    @abstractmethod
    def mean(self) -> float: ...


class TruncNormal(ValueDist):
    def __init__(self, mu: float, sigma: float, lo: float, hi: float):
        self._d = stats.truncnorm((lo - mu) / sigma, (hi - mu) / sigma, loc=mu, scale=sigma)

    def sample(self, rng, size):
        return np.asarray(self._d.rvs(size=size, random_state=rng), dtype=float)

    def mean(self):
        return float(self._d.mean())


class ScaledBeta(ValueDist):
    def __init__(self, a: float, b: float, lo: float, hi: float):
        self.a, self.b, self.lo, self.hi = a, b, lo, hi

    def sample(self, rng, size):
        return self.lo + (self.hi - self.lo) * rng.beta(self.a, self.b, size=size)

    def mean(self):
        return self.lo + (self.hi - self.lo) * self.a / (self.a + self.b)


class Mixture(ValueDist):
    def __init__(self, components: list[ValueDist], weights: list[float]):
        w = np.asarray(weights, dtype=float)
        if len(components) != len(w) or (w < 0).any() or w.sum() <= 0:
            raise ValueError("invalid mixture weights")
        self.components = components
        self.weights = w / w.sum()

    def sample(self, rng, size):
        idx = rng.choice(len(self.components), size=size, p=self.weights)
        out = np.empty(size, dtype=float)
        for k, comp in enumerate(self.components):
            m = idx == k
            n = int(m.sum())
            if n:
                out[m] = comp.sample(rng, n)
        return out

    def mean(self):
        return float(sum(w * c.mean() for w, c in zip(self.weights, self.components)))


def make_dist(spec: dict, value_range: tuple[float, float]) -> ValueDist:
    lo, hi = value_range
    t = spec["type"]
    if t == "normal":
        return TruncNormal(spec["mu"], spec["sigma"], lo, hi)
    if t == "beta":
        return ScaledBeta(spec["a"], spec["b"], lo, hi)
    if t == "mixture":
        return Mixture([make_dist(c, value_range) for c in spec["components"]], spec["weights"])
    if t == "scam":
        p = spec["scam_p"]
        return Mixture(
            [
                TruncNormal(spec["mu"], spec["sigma"], lo, hi),
                TruncNormal(spec["scam_mu"], 1.0, lo, hi),
            ],
            [1 - p, p],
        )
    raise ValueError(f"unknown distribution type: {t}")
