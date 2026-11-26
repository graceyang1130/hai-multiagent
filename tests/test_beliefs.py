"""Task 9: belief book, trust book, certainty equivalent."""
import math

import numpy as np
import pytest

from hmarket.agents.beliefs import BeliefBook, TrustBook, certainty_equivalent


def test_belief_update_precision_weighted():
    b = BeliefBook()
    assert b.mu("s0") == 10.0 and b.tau("s0") == pytest.approx(1 / 25)
    b.update("s0", 20.0, 1 / 9, 1.0)
    tau = 1 / 25 + 1 / 9
    assert b.tau("s0") == pytest.approx(tau)
    assert b.mu("s0") == pytest.approx((10 / 25 + 20 / 9) / tau)
    # weight scales the signal's precision
    b2 = BeliefBook(prior_mu=0.0, prior_tau=1.0)
    b2.update("s1", 4.0, 1.0, 3.0)
    assert b2.tau("s1") == pytest.approx(4.0)
    assert b2.mu("s1") == pytest.approx(3.0)
    # zero weight is a no-op
    b2.update("s1", 100.0, 1.0, 0.0)
    assert b2.mu("s1") == pytest.approx(3.0) and b2.tau("s1") == pytest.approx(4.0)


def test_decay_reduces_precision():
    b = BeliefBook()
    b.update("s0", 15.0, 1 / 9, 1.0)
    b.update("s1", 5.0, 1 / 9, 1.0)
    t0, t1, m0 = b.tau("s0"), b.tau("s1"), b.mu("s0")
    p = b.prior_tau
    b.decay(0.8)  # M4: decay toward the prior precision, τ ← τ0 + memory·(τ − τ0)
    assert b.tau("s0") == pytest.approx(p + 0.8 * (t0 - p))
    assert b.tau("s1") == pytest.approx(p + 0.8 * (t1 - p))
    assert b.mu("s0") == pytest.approx(m0)  # forgetting widens, does not move, the belief


def test_decay_never_drops_below_prior_precision():
    """M4: a seller never observed again forgets back to the prior, not to zero precision."""
    b = BeliefBook()
    b.mu("s2")  # held at the prior
    b.update("s0", 15.0, 1 / 9, 1.0)
    for _ in range(500):
        b.decay(0.8)
    assert b.tau("s2") == pytest.approx(b.prior_tau)
    assert b.tau("s0") == pytest.approx(b.prior_tau)
    assert b.tau("s0") >= b.prior_tau


def test_trust_moves_with_accuracy():
    t = TrustBook()
    assert t.trust("b01") == pytest.approx(0.5)
    t.score("b01", True)
    t.score("b01", True)
    t.score("b02", False)
    assert t.trust("b01") == pytest.approx(3 / 4)
    assert t.trust("b02") == pytest.approx(1 / 3)
    t.decay(0.5)  # evidence above the Beta(1, 1) prior shrinks toward it
    assert 0.5 < t.trust("b01") < 3 / 4
    assert 1 / 3 < t.trust("b02") < 0.5


def test_ce_finite_for_scam_tail():
    samples = np.array([0.0, 20.0, 20.0, 20.0, 0.0, 15.0])
    ce = certainty_equivalent(samples, 0.5)
    assert math.isfinite(ce)
    assert ce <= samples.mean()
    # an extreme tail must not overflow either
    tail = np.array([-1000.0, 20.0, 20.0])
    ce2 = certainty_equivalent(tail, 0.5)
    assert math.isfinite(ce2) and ce2 <= tail.mean()


def test_ce_risk_neutral_is_mean():
    samples = np.array([0.0, 20.0, 7.0, 13.0])
    assert certainty_equivalent(samples, 0.0) == pytest.approx(samples.mean())
    assert certainty_equivalent(samples, 1e-12) == pytest.approx(samples.mean())
