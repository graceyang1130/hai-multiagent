import math

import networkx as nx
import numpy as np
import pytest

from hmarket.benchmarks import diffusion, fit, markup, upper_bound


def test_upper_bound_simple():
    assert upper_bound.welfare_upper_bound([(15, 5), (5, 4)], [(1.0, 100.0)], cap=1) == pytest.approx(10.0)


def test_upper_bound_respects_cash():
    units = [(15, 5), (14, 5)]
    assert upper_bound.welfare_upper_bound(units, [(1.0, 5.0)], cap=2) == pytest.approx(10.0)
    assert upper_bound.welfare_upper_bound(units, [(1.0, 10.0)], cap=2) == pytest.approx(19.0)


def test_upper_bound_drops_negative_and_empty():
    assert upper_bound.welfare_upper_bound([(3, 5)], [(1.0, 100.0)]) == 0.0
    assert upper_bound.welfare_upper_bound([], [(1.0, 100.0)]) == 0.0


def test_markup_formula():
    assert markup.logit_bertrand_markup(2.0, 0.5, 0.5) == pytest.approx(2.0)
    assert markup.logit_bertrand_markup(1.0, 1.0, 0.0) == pytest.approx(1.0)


def test_maki_thompson_value():
    assert diffusion.maki_thompson_reach() == pytest.approx(0.797, abs=1e-3)


def pi(T):
    w, v = np.linalg.eig(T.T)
    p = np.real(v[:, np.argmax(np.real(w))])
    return p / p.sum()


def test_degroot_converges():
    T = np.array([[0.5, 0.5, 0.0], [0.25, 0.5, 0.25], [0.0, 0.5, 0.5]])
    x = diffusion.degroot_consensus(T, np.array([0.0, 1.0, 5.0]))
    assert np.allclose(x, x[0], atol=1e-6)
    assert x[0] == pytest.approx(pi(T) @ [0.0, 1.0, 5.0])


def test_influence_weights_star():
    w = diffusion.influence_weights(nx.star_graph(3))
    assert w.sum() == pytest.approx(1.0)
    assert w[0] == pytest.approx(0.5)


def test_ic_spread_complete_graph_p1_is_n():
    G = nx.complete_graph(7)
    assert diffusion.independent_cascade_spread(G, 1.0, [0], 5, np.random.default_rng(0)) == 7
    assert diffusion.independent_cascade_spread(G, 0.0, [0], 5, np.random.default_rng(0)) == 1


def test_fit_logit_recovers_lambda():
    rng = np.random.default_rng(1)
    sets = []
    for _ in range(3000):
        s = rng.uniform(0, 3, size=4)
        p = np.exp(2.0 * s) / np.exp(2.0 * s).sum()
        sets.append((s, int(rng.choice(4, p=p))))
    assert abs(fit.fit_logit_rationality(sets) - 2.0) < 0.3


def test_fit_ewa_runs_and_bounds():
    rng = np.random.default_rng(2)
    n, k = 200, 3
    payoffs = rng.uniform(0, 1, size=(n, k))
    chosen = rng.integers(0, k, size=n)
    out = fit.fit_ewa(np.arange(k), chosen, payoffs)
    assert set(out) == {"phi", "delta", "rho", "lam"}
    assert all(math.isfinite(v) for v in out.values())
    assert 0 <= out["phi"] <= 1 and 0 <= out["delta"] <= 1 and 0 <= out["rho"] <= 1
    assert 0 < out["lam"] <= 20
