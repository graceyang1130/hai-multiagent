"""Logit-Bertrand markup benchmark."""
from __future__ import annotations


def logit_bertrand_markup(rationality: float, alpha: float, share: float) -> float:
    """Equilibrium markup 1 / (lambda * alpha * (1 - s))."""
    return 1.0 / (rationality * alpha * (1.0 - share))
