"""Task 2: the Tran & Cohen reputation-threshold buyer."""
import numpy as np
import pytest

from hmarket.agents import tran_cohen_buyer as tc
from hmarket.agents.tran_cohen_buyer import TranCohenBuyer
from hmarket.run import run_simulation
from hmarket.sim.config import ChannelConfig, SimConfig, config_from_dict, dump_config
from hmarket.sim.population import AgentSpec
from hmarket.sim.types import Listing, Observation, PurchaseRecord
from hmarket.sim.utility import BuyerUtility


def make_buyer(theta=1.0, seed=0, channels=None) -> TranCohenBuyer:
    spec = AgentSpec("b00", "buyer", "tran_cohen", {}, None, utility=BuyerUtility(theta))
    return TranCohenBuyer(spec, np.random.default_rng(seed), (0.0, 20.0), channels=channels)


def make_obs(listings=(), purchases=(), cash=100.0, **kw) -> Observation:
    base = dict(agent_id="b00", role="buyer", cash=cash, new_minute=True, end_warning=False,
                listings=list(listings), inbox=[], board={}, activity={},
                purchases=list(purchases), bought_this_minute=False, neighbors=[],
                seller_ids=["s0", "s1"])
    base.update(kw)
    return Observation(**base)


def rec(order, seller, price, utility):
    return PurchaseRecord(order, seller, order, price, utility, 10.0)


def test_reputation_update_asymmetric():
    b = make_buyer()
    b.act(make_obs(purchases=[rec(0, "s0", 5.0, 10.0)]))  # v = 5 >= 0
    assert b.reputation["s0"] == pytest.approx(0.2)
    b.act(make_obs(purchases=[rec(0, "s0", 5.0, 10.0), rec(1, "s0", 5.0, 2.0)]))  # v = -3
    assert b.reputation["s0"] == pytest.approx(0.2 + (-0.4) * (1 - 0.2))


def test_never_buys_disreputable():
    b = make_buyer()
    b.act(make_obs())
    b.reputation.update({"s0": -0.5, "s1": -0.5})
    lst = [Listing(0, "s0", 5.0, None), Listing(1, "s1", 5.0, None)]
    for _ in range(200):
        assert b.act(make_obs(listings=lst)).purchase is None


def test_prefers_reputable_best_surplus(monkeypatch):
    monkeypatch.setattr(tc, "EXPLORE", 0.0)
    b = make_buyer(theta=1.0)
    b.act(make_obs())
    b.reputation.update({"s0": 0.5, "s1": 0.5})
    b.expected.update({"s0": 15.0, "s1": 8.0})
    lst = [Listing(0, "s1", 5.0, None), Listing(1, "s0", 5.0, None)]
    assert b.act(make_obs(listings=lst)).purchase == 1


def test_waits_when_nothing_affordable():
    b = make_buyer()
    lst = [Listing(0, "s0", 50.0, None), Listing(1, "s1", 60.0, None)]
    assert b.act(make_obs(listings=lst, cash=10.0)).purchase is None


def test_rates_truthfully_when_enabled():
    b = make_buyer(channels=ChannelConfig())
    dec = b.act(make_obs(purchases=[rec(0, "s0", 5.0, 12.0)]))
    assert dec.ratings == [("s0", 12.0)]
    assert dec.messages == []
    off = make_buyer(channels=ChannelConfig(ratings_enabled=False))
    assert off.act(make_obs(purchases=[rec(0, "s0", 5.0, 12.0)])).ratings == []


def test_belief_summary_shape():
    b = make_buyer()
    b.act(make_obs(purchases=[rec(0, "s0", 5.0, 10.0)]))
    s = b.belief_summary()
    assert s["beliefs"]["s0"] == [pytest.approx(10.0 + 0.3 * (10.0 - 10.0)), 1]
    assert s["beliefs"]["s1"][1] == 0
    assert s["reputation"]["s0"] == pytest.approx(0.2)
    assert b.final_summary() == s


def test_runs_in_engine_deterministically(tmp_path):
    d = dump_config(SimConfig(n_ticks=120))
    d["buyers"]["kind"] = "tran_cohen"
    cfg = config_from_dict(d)
    logs = []
    for k in range(2):
        run = run_simulation(cfg, tmp_path / str(k), compress=False)
        logs.append((run / "events.jsonl").read_bytes())
    assert logs[0] == logs[1]
    assert b'"type":"purchase"' in logs[0]
