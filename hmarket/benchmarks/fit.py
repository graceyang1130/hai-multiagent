"""Maximum-likelihood fits: logit (QRE) rationality and EWA learning."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp


def fit_logit_rationality(choice_sets: list[tuple[np.ndarray, int]]) -> float:
    """MLE of lambda in P(j) = softmax(lambda * score)_j over [0.01, 20]."""
    sets = [(np.asarray(s, dtype=float), c) for s, c in choice_sets]

    def nll(lam):
        return -sum(lam * s[c] - logsumexp(lam * s) for s, c in sets)
    return float(minimize_scalar(nll, bounds=(0.01, 20.0), method="bounded").x)


def _ewa_nll(params, chosen, payoffs):
    phi, delta, rho, lam = params
    n, k = payoffs.shape
    A, N, nll = np.zeros(k), 1.0, 0.0
    for t in range(n):
        nll -= lam * A[chosen[t]] - logsumexp(lam * A)
        N_new = rho * N + 1.0
        w = delta + (1 - delta) * (np.arange(k) == chosen[t])
        A = (phi * N * A + w * payoffs[t]) / N_new
        N = N_new
    return nll


def fit_ewa(strategies: np.ndarray, chosen: np.ndarray, payoffs: np.ndarray) -> dict[str, float]:
    """Fit EWA (Camerer & Ho 1999) by MLE.

    `payoffs[t, j]` is what strategy j would have paid in round t; `chosen[t]` is the position
    in `strategies` that was played. Returns phi, delta, rho in [0, 1] and lam in [0.01, 20].
    """
    chosen = np.asarray(chosen, dtype=int)
    payoffs = np.asarray(payoffs, dtype=float)
    assert payoffs.shape[1] == len(strategies)
    best = None
    for x0 in ([0.9, 0.5, 0.5, 1.0], [0.5, 0.2, 0.2, 3.0]):
        r = minimize(_ewa_nll, x0, args=(chosen, payoffs), method="L-BFGS-B",
                     bounds=[(0, 1), (0, 1), (0, 1), (0.01, 20)])
        if best is None or r.fun < best.fun:
            best = r
    return dict(zip(("phi", "delta", "rho", "lam"), map(float, best.x)))
