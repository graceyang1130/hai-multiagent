import numpy as np
import pytest

from hmarket.sim.config import SimConfig
from hmarket.sim.distributions import make_dist

VR = (0.0, 20.0)
SPECS = SimConfig().sellers.value_dists + [{"type": "beta", "a": 2, "b": 2}]


@pytest.mark.parametrize("spec", SPECS)
def test_samples_in_range(spec):
    d = make_dist(spec, VR)
    q = d.sample(np.random.default_rng(0), 5000)
    assert q.shape == (5000,)
    assert q.min() >= 0 and q.max() <= 20


def test_mixture_mean():
    d = make_dist(SimConfig().sellers.value_dists[2], VR)
    assert d.mean() == pytest.approx(10.0, abs=0.2)


def test_scam_left_tail():
    d = make_dist(SimConfig().sellers.value_dists[3], VR)
    q = d.sample(np.random.default_rng(1), 20000)
    assert np.mean(q < 5) == pytest.approx(0.25, abs=0.03)


def test_means_match_samples():
    for spec in SPECS:
        d = make_dist(spec, VR)
        q = d.sample(np.random.default_rng(2), 40000)
        assert q.mean() == pytest.approx(d.mean(), abs=0.1)
