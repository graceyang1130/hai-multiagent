import pytest

from hmarket.sim.reward import buyer_step_reward, money_value, seller_step_reward
from hmarket.sim.utility import BuyerUtility, experienced_utility, gain_loss


def test_default_utility_is_theta_q():
    assert experienced_utility(10, 12, 9, BuyerUtility(1.1), 10) == pytest.approx(11.0)


def test_placebo_full():
    u = BuyerUtility(1.0, omega=1.0)
    assert experienced_utility(3, 10, 8, u, 10) == pytest.approx(8.0)


def test_status_zero_at_pref():
    u = BuyerUtility(1.0, status=2.0)
    assert experienced_utility(7, 10, 7, u, 10) == pytest.approx(7.0)


def test_disappointment_loss():
    u = BuyerUtility(1.0, eta=1.0)
    assert experienced_utility(5, 10, 10, u, 10) == pytest.approx(-6.25)
    assert gain_loss(3.0, 1.0, 2.25) == 3.0


def test_money_value():
    assert money_value(5.0, 0.0) == 5.0
    assert money_value(0.0, 0.1) == 0.0


def test_reward_telescopes():
    a, cash = 0.05, 100.0
    steps = [(8.0, 6.0), (3.0, 9.5), (12.0, 11.0)]
    total, sum_u = 0.0, 0.0
    for u, price in steps:
        after = cash - price
        total += buyer_step_reward(u, cash, after, a)
        sum_u += u
        cash = after
    assert total == pytest.approx(sum_u + money_value(cash, a) - money_value(100.0, a), abs=1e-9)


def test_seller_reward():
    assert seller_step_reward(9.0, 5.0) == 4.0
