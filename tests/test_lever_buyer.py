"""Task 9: the lever buyer (choice, reports, gossip intake, forwarding through the engine)."""
import json
from collections import defaultdict

import numpy as np
import pytest

from hmarket.agents.base import BaseAgent
from hmarket.agents.beliefs import BeliefBook
from hmarket.agents.lever_buyer import BOARD, TAU_PRICE, LeverBuyer
from hmarket.events.writer import dumps
from hmarket.sim.config import (
    BuyerPopulation, ChannelConfig, LeverDist, NetworkConfig, SellerPopulation, SimConfig,
)
from hmarket.sim.engine import Engine
from hmarket.sim.population import BUYER_LEVERS, AgentSpec
from hmarket.sim.types import (
    Activity, Decision, Listing, Message, MsgFields, MsgKind, Observation, PurchaseRecord,
)
from hmarket.sim.utility import BuyerUtility

# Neutral levers: no exploration, no risk aversion, no side channels, truthful, no forgetting.
NEUTRAL = {
    "activity": 1.0, "gossip_rate": 0.0, "truthfulness": 1.0, "forward_rate": 0.0,
    "novelty_boost": 0.0, "rumor_susceptibility": 1.0, "open_mindedness": 1.0,
    "echo_dedup": 0.0, "herding": 0.0, "price_signal_reliance": 0.0, "exploration": 0.0,
    "rating_rate": 0.0, "complain_rate": 0.0, "claim_reliance": 0.0, "rationality": 1.0,
    "risk_aversion": 0.0, "memory": 1.0,
}
assert set(NEUTRAL) == set(BUYER_LEVERS)


def make_buyer(seed=0, theta=1.0, **levers) -> LeverBuyer:
    spec = AgentSpec("b00", "buyer", "lever", {**NEUTRAL, **levers}, None,
                     utility=BuyerUtility(theta))
    return LeverBuyer(spec, np.random.default_rng(seed), (0.0, 20.0), 2)


def make_obs(**kw) -> Observation:
    base = dict(agent_id="b00", role="buyer", cash=100.0, new_minute=False, end_warning=False,
                listings=[], inbox=[], board={}, activity={}, purchases=[],
                bought_this_minute=False, neighbors=["b01", "b02"], seller_ids=["s0", "s1"])
    base.update(kw)
    return Observation(**base)


def msg(msg_id, rumor_id, sender, about, value, kind=MsgKind.gossip) -> Message:
    return Message(msg_id, kind, sender, "b00", MsgFields(about, value), "", rumor_id, sender,
                   0, None, -1, -1)


def reported_values(dec: Decision) -> list[float]:
    vals = [m.fields.value for m in dec.messages if m.kind == MsgKind.gossip]
    return vals + [v for _, v in dec.ratings]


# --------------------------------------------------------------------------- choice
def test_empty_market_waits():
    b = make_buyer()
    dec = b.act(make_obs())
    assert dec.purchase is None
    assert dec.action_probs["purchase"] == 1.0


def test_buys_obvious_bargain():
    bought = 0
    for seed in range(50):
        b = make_buyer(seed, rationality=5.0)
        b.beliefs.update("s0", 15.0, 10.0, 1.0)  # believed to be about 15
        dec = b.act(make_obs(listings=[Listing(7, "s0", 1.0, None)]))
        if dec.purchase == 7:
            bought += 1
            assert dec.action_probs["purchase"] > 0.9
            assert dec.purchase_expectation == pytest.approx(b.beliefs.mu("s0"))
    assert bought / 50 > 0.9


def test_no_choice_after_buying_this_minute():
    b = make_buyer(rationality=5.0)
    b.beliefs.update("s0", 15.0, 10.0, 1.0)
    dec = b.act(make_obs(listings=[Listing(7, "s0", 1.0, None)], bought_this_minute=True))
    assert dec.purchase is None and "purchase" not in dec.action_probs


# --------------------------------------------------------------------------- reports
REC = PurchaseRecord(order=0, seller_id="s0", unit_id=3, price=5.0, utility=12.0, expectation=10.0)


def test_truthful_reports_honest():
    for seed in range(30):
        b = make_buyer(seed, truthfulness=1.0, gossip_rate=1.0, rating_rate=1.0)
        dec = b.act(make_obs(purchases=[REC]))
        vals = reported_values(dec)
        assert vals, "gossip_rate = rating_rate = 1 must report"
        assert all(abs(m - 12.0) < 1 for m in vals)
        assert dec.intent["about"] == "s0" and dec.intent["own_qhat"] == pytest.approx(12.0)
        json.loads(dumps({"intent": dec.intent}))  # JSON-serializable
        # gossip goes to ceil(deg/2) = 1 neighbor
        assert len([m for m in dec.messages if m.kind == MsgKind.gossip]) == 1
        # reported once: the next observation (same history) reports nothing new
        again = b.act(make_obs(purchases=[REC]))
        assert not reported_values(again) and again.intent is None


def test_liar_understates_scarce_seller():
    diffs = []
    for seed in range(40):
        b = make_buyer(seed, truthfulness=0.0, gossip_rate=1.0, rationality=5.0)
        sold_out = {"s0": Activity(2, True), "s1": Activity(0, False)}
        for _ in range(5):  # five observed minutes, s0 sold out in all of them
            b.act(make_obs(new_minute=True, activity=sold_out))
        dec = b.act(make_obs(purchases=[REC], activity=sold_out))
        diffs += [m - 12.0 for m in reported_values(dec)]
    assert diffs and np.mean(diffs) < -1


def test_complaint_when_disappointed():
    rec = PurchaseRecord(0, "s0", 3, 5.0, utility=4.0, expectation=12.0)
    dec = make_buyer(complain_rate=1.0).act(make_obs(purchases=[rec]))
    (c,) = [m for m in dec.messages if m.kind == MsgKind.complaint]
    assert c.recipient == "s0" and c.fields.about == "s0" and c.fields.value == pytest.approx(4.0)
    # met expectations -> no complaint
    dec = make_buyer(complain_rate=1.0).act(make_obs(purchases=[REC]))
    assert not [m for m in dec.messages if m.kind == MsgKind.complaint]


# --------------------------------------------------------------------------- gossip intake
def test_susceptibility_zero_ignores_gossip():
    b = make_buyer(rumor_susceptibility=0.0)
    b.act(make_obs(inbox=[msg("m1", "r1", "b01", "s0", 19.0)]))
    assert b.beliefs.mu("s0") == pytest.approx(10.0)
    b = make_buyer(rumor_susceptibility=1.0)
    b.act(make_obs(inbox=[msg("m1", "r1", "b01", "s0", 19.0)]))
    assert b.beliefs.mu("s0") > 10.0


def test_echo_dedup():
    b = make_buyer(echo_dedup=1.0)
    b.act(make_obs(inbox=[msg("m1", "r1", "b01", "s0", 19.0)]))
    mu1 = b.beliefs.mu("s0")
    assert mu1 > 10.0
    b.act(make_obs(inbox=[msg("m2", "r1", "b02", "s0", 19.0, kind=MsgKind.forward)]))
    assert b.beliefs.mu("s0") == pytest.approx(mu1)
    # without dedup the echo moves the belief again
    b = make_buyer(echo_dedup=0.0)
    b.act(make_obs(inbox=[msg("m1", "r1", "b01", "s0", 19.0)]))
    b.act(make_obs(inbox=[msg("m2", "r1", "b02", "s0", 19.0, kind=MsgKind.forward)]))
    assert b.beliefs.mu("s0") > mu1


# --------------------------------------------------------------------------- forwarding (engine)
class ListingSeller(BaseAgent):
    """Lists every unlisted unit it holds at a fixed low price."""

    def act(self, obs):
        listed = {lst.unit_id for lst in obs.listings}
        return Decision(prices={u.unit_id: 3.0 for u in obs.own_units if u.unit_id not in listed})


class MemWriter:
    def __init__(self):
        self.events = []

    def write(self, ev):
        self.events.append(json.loads(dumps(ev)))


@pytest.mark.parametrize("max_hops", [10, 3])
def test_forwarding_terminates_on_cycle(max_hops):
    """A ring of 6 LeverBuyers (k=2: each buyer has 2 neighbors, so the ring is one cycle) that
    always gossip and forward_rate 1, fed by one seller that keeps cheap units listed. Each rumor
    starts as a gossip from a buyer who bought; every buyer decides once per rumor id and never
    forwards back to the sender or another known hearer, so a rumor can go round the cycle at
    most once: <= 6 forwards, each by a different buyer, every hop <= max_hops."""
    buyer_levers = {k: LeverDist("fixed", value=v) for k, v in NEUTRAL.items()}
    buyer_levers.update(
        forward_rate=LeverDist("fixed", value=1.0), gossip_rate=LeverDist("fixed", value=1.0),
        novelty_boost=LeverDist("fixed", value=1.0), truthfulness=LeverDist("fixed", value=0.5),
    )
    cfg = SimConfig(
        n_ticks=240,
        buyers=BuyerPopulation(n=6, levers=buyer_levers),
        sellers=SellerPopulation(n=1, presets=[None],
                                 value_dists=[{"type": "normal", "mu": 15, "sigma": 2}],
                                 levers={"activity": LeverDist("fixed", value=1.0)}),
        network=NetworkConfig(type="ring", params={"k": 2}, max_hops=max_hops),
    )

    def factory(spec, rng):
        if spec.role == "buyer":
            return LeverBuyer(spec, rng, cfg.economy.value_range, cfg.sellers.n)
        return ListingSeller(spec, rng)

    log = MemWriter()
    eng = Engine(cfg, factory, writer=log)
    eng.run()
    ev = log.events
    assert all(len(eng.network.neighbors(b)) == 2 for b in eng.specs if b.startswith("b"))

    gossips = [e for e in ev if e["type"] == "message_send" and e["kind"] == "gossip"]
    forwards = [e for e in ev if e["type"] == "message_send" and e["kind"] == "forward"]
    assert gossips and forwards
    by_rumor = defaultdict(list)
    for e in forwards:
        by_rumor[e["rumor_id"]].append(e)
    for rid, fs in by_rumor.items():
        assert len(fs) <= 6, rid
        assert len({e["sender"] for e in fs}) == len(fs), rid  # each buyer forwards once
        assert all(1 <= e["hop"] <= max_hops for e in fs), rid
    assert max(len(fs) for fs in by_rumor.values()) >= 2  # rumors do travel

    # The buyer respects the engine contract (reports only on experienced sellers, forwards only
    # received messages to neighbors). Allowed rejections: the hop cap the buyer cannot see, and
    # `unit_gone` when two buyers pick the same unit in one tick (apply order is random).
    reasons = {e["reason"] for e in ev if e["type"] == "invalid_decision"}
    assert reasons <= {"max_hops", "unit_gone"}
    assert ("max_hops" in reasons) == (max_hops < 6)


# --------------------------------------------------------------------------- R10, R11, summary
def test_herding_applied_once_per_minute():
    act = {"s0": Activity(3, False), "s1": Activity(1, False)}
    b = make_buyer(herding=1.0)
    b.act(make_obs(new_minute=True, activity=act))
    mu, tau = b.beliefs.mu("s0"), b.beliefs.tau("s0")
    assert mu > 10.0  # s0 has the larger share of sales
    b.act(make_obs(activity=act))  # same minute, same activity
    assert b.beliefs.mu("s0") == pytest.approx(mu) and b.beliefs.tau("s0") == pytest.approx(tau)
    b.act(make_obs(new_minute=True, activity=act))  # next minute: applied again
    assert b.beliefs.tau("s0") > tau


def test_price_signal_applied_once_per_minute():
    recs = [PurchaseRecord(i, "s1", i, p, utility=q, expectation=10.0)
            for i, (p, q) in enumerate([(2.0, 4.0), (6.0, 8.0), (10.0, 12.0)])]
    b = make_buyer(price_signal_reliance=1.0)
    b.act(make_obs(purchases=recs, bought_this_minute=True))  # learn the purchases first
    tau = b.beliefs.tau("s0")
    lst = [Listing(9, "s0", 14.0, None)]
    b.act(make_obs(new_minute=True, purchases=recs, listings=lst, bought_this_minute=True))
    tau1 = b.beliefs.tau("s0")
    assert tau1 > tau
    b.act(make_obs(purchases=recs, listings=lst, bought_this_minute=True))
    assert b.beliefs.tau("s0") == pytest.approx(tau1)


def _channel_run(channels, pass_channels):
    levers = {k: LeverDist("fixed", value=v) for k, v in NEUTRAL.items()}
    for k in ("gossip_rate", "rating_rate", "complain_rate", "forward_rate"):
        levers[k] = LeverDist("fixed", value=1.0)
    cfg = SimConfig(
        n_ticks=120, channels=channels,
        buyers=BuyerPopulation(n=6, levers=levers),
        sellers=SellerPopulation(n=1, presets=[None],
                                 value_dists=[{"type": "normal", "mu": 8, "sigma": 4}],
                                 levers={"activity": LeverDist("fixed", value=1.0)}),
        network=NetworkConfig(type="ring", params={"k": 2}),
    )

    def factory(spec, rng):
        if spec.role == "buyer":
            return LeverBuyer(spec, rng, cfg.economy.value_range, cfg.sellers.n,
                              channels=cfg.channels if pass_channels else None)
        return ListingSeller(spec, rng)

    log = MemWriter()
    Engine(cfg, factory, writer=log).run()
    return log.events


def test_respects_disabled_channels():
    off = ChannelConfig(ratings_enabled=False, gossip_enabled=False, complaints_enabled=False)

    def disabled(ev):
        return [e for e in ev if e["type"] == "invalid_decision"
                and e["reason"] == "channel_disabled" and e["agent"].startswith("b")]

    blind = _channel_run(off, pass_channels=False)  # without the config the buyer tries anyway
    assert {e["action"].split("[")[0] for e in disabled(blind)} == {"ratings", "messages"}
    ev = _channel_run(off, pass_channels=True)
    assert any(e["type"] == "purchase" for e in ev)
    assert disabled(ev) == []
    assert not [e for e in ev if e["type"] in ("rate", "message_send")]


def test_belief_summary_json_safe():
    b = make_buyer()
    b.act(make_obs(inbox=[msg("m1", "r1", "b01", "s0", 19.0)]))
    summary = b.belief_summary()
    assert json.loads(dumps(summary)) == summary
    assert set(summary["beliefs"]) == {"s0", "s1"}
    mu, tau = summary["beliefs"]["s0"]
    assert mu == pytest.approx(b.beliefs.mu("s0")) and tau == pytest.approx(b.beliefs.tau("s0"))


# --------------------------------------------------------------------------- fix round 1
@pytest.mark.parametrize("value, up", [(13.0, True), (19.0, False)])
def test_trust_scored_once_per_source(value, up):
    """A sender that reported twice on s0 is scored once, on its latest report (q̂ = 12)."""
    b = make_buyer()
    b.act(make_obs(inbox=[msg("m1", "r1", "b01", "s0", value)]))
    b.act(make_obs(inbox=[msg("m2", "r2", "b01", "s0", value)]))
    b.act(make_obs(purchases=[REC]))
    assert b.trust.trust("b01") == pytest.approx(2 / 3 if up else 1 / 3)


def test_board_scored_once_per_purchase():
    from hmarket.sim.types import BoardEntry
    b = make_buyer()
    b.act(make_obs(board={"s0": BoardEntry(12.5, 1, [12.5])}))
    b.act(make_obs(board={"s0": BoardEntry(12.0, 2, [12.5, 11.5])}))
    b.act(make_obs(purchases=[REC]))
    assert b.trust.trust(BOARD) == pytest.approx(2 / 3)


def test_price_signal_one_update_per_seller():
    recs = [PurchaseRecord(i, "s1", i, p, utility=q, expectation=10.0)
            for i, (p, q) in enumerate([(2.0, 4.0), (6.0, 8.0), (10.0, 12.0)])]  # q̂ = 2 + p
    lst = [Listing(7, "s0", 10.0, None), Listing(8, "s0", 12.0, None),
           Listing(9, "s0", 14.0, None)]
    b = make_buyer(price_signal_reliance=0.5)
    b.act(make_obs(purchases=recs, bought_this_minute=True))
    ref = BeliefBook(prior_mu=b.beliefs.mu("s0"), prior_tau=b.beliefs.tau("s0"))
    ref.update("s0", 2.0 + 12.0, TAU_PRICE, 0.5)  # one update at the mean listed price
    b.act(make_obs(new_minute=True, purchases=recs, listings=lst, bought_this_minute=True))
    assert b.beliefs.mu("s0") == pytest.approx(ref.mu("s0"))
    assert b.beliefs.tau("s0") == pytest.approx(ref.tau("s0"))


def test_full_information_initializes_beliefs():
    """Given true means (full_information), beliefs start at μ = true mean, τ = 1/SIGMA_E²,
    once: later observations do not reset them."""
    from hmarket.agents.lever_buyer import SIGMA_E
    b = make_buyer()
    b.act(make_obs(true_means={"s0": 15.0, "s1": 6.0}))
    assert b.beliefs.mu("s0") == pytest.approx(15.0)
    assert b.beliefs.mu("s1") == pytest.approx(6.0)
    assert b.beliefs.tau("s0") == pytest.approx(1 / SIGMA_E**2)
    b.beliefs.update("s0", 5.0, 1.0, 1.0)
    moved = b.beliefs.mu("s0")
    b.act(make_obs(true_means={"s0": 15.0, "s1": 6.0}))
    assert b.beliefs.mu("s0") == pytest.approx(moved)


def _recs(pq):
    return [PurchaseRecord(i, "s1", i, p, utility=q, expectation=10.0)
            for i, (p, q) in enumerate(pq)]


def _expectation_for(price, reliance, seed=0, pq=((2.0, 4.0), (6.0, 8.0), (10.0, 12.0))):
    """purchase_expectation when buying s0's only listing at `price`, after own purchases `pq`
    (from s1, so s0's belief is untouched by them); by default on the line q̂ = 2 + p."""
    recs = _recs(pq)
    b = make_buyer(seed, rationality=5.0, price_signal_reliance=reliance)
    b.beliefs.update("s0", 18.0, 10.0, 1.0)  # believed high, so the listing is bought
    b.act(make_obs(purchases=recs, bought_this_minute=True))
    mu = b.beliefs.mu("s0")
    dec = b.act(make_obs(purchases=recs, listings=[Listing(7, "s0", price, None)]))
    assert dec.purchase == 7
    return dec.purchase_expectation, mu


def test_purchase_expectation_rises_with_price():
    """R16: with a fitted price line, E = μ + r·((a + b·p) − μ); a pricier listing from the same
    seller raises the expectation. Without reliance it is μ."""
    lo, mu = _expectation_for(4.0, 0.5)
    hi, _ = _expectation_for(8.0, 0.5)
    assert lo == pytest.approx(mu + 0.5 * ((2.0 + 4.0) - mu))
    assert hi == pytest.approx(mu + 0.5 * ((2.0 + 8.0) - mu))
    assert hi > lo
    flat, mu0 = _expectation_for(8.0, 0.0)
    assert flat == pytest.approx(mu0)


def test_purchase_expectation_without_price_model_is_belief():
    b = make_buyer(rationality=5.0, price_signal_reliance=1.0)
    b.beliefs.update("s0", 18.0, 10.0, 1.0)
    dec = b.act(make_obs(listings=[Listing(7, "s0", 8.0, None)]))
    assert dec.purchase == 7
    assert dec.purchase_expectation == pytest.approx(b.beliefs.mu("s0"))


def test_price_line_needs_price_spread():
    """R17: own-purchase prices spanning < 1 fit no price line, so no R16 term."""
    pq = ((5.0, 2.0), (5.3, 10.0), (5.6, 18.0))  # steep but near-collinear prices (ptp 0.6)
    e, mu = _expectation_for(8.0, 1.0, pq=pq)
    assert e == pytest.approx(mu)


@pytest.mark.parametrize("price, bound", [(8.0, 20.0), (1.0, 0.0)])
def test_steep_price_line_clipped_to_value_range(price, bound):
    """R17: the line q̂ = 10·p − 40 predicts 40 at p = 8 and −30 at p = 1; the prediction is
    clipped to [0, 20], so with reliance 1 the expectation is exactly the bound."""
    pq = ((4.0, 0.0), (5.0, 10.0), (6.0, 20.0))
    e, _ = _expectation_for(price, 1.0, pq=pq)
    assert e == pytest.approx(bound)


def test_price_signal_prediction_clipped():
    """R17: the once-per-minute price-signal update uses the clipped prediction too."""
    recs = _recs(((4.0, 0.0), (5.0, 10.0), (6.0, 20.0)))
    b = make_buyer(price_signal_reliance=0.5)
    b.act(make_obs(purchases=recs, bought_this_minute=True))
    ref = BeliefBook(prior_mu=b.beliefs.mu("s0"), prior_tau=b.beliefs.tau("s0"))
    ref.update("s0", 20.0, TAU_PRICE, 0.5)  # 10·8 − 40 = 40, clipped to 20
    b.act(make_obs(new_minute=True, purchases=recs, listings=[Listing(7, "s0", 8.0, None)],
                   bought_this_minute=True))
    assert b.beliefs.mu("s0") == pytest.approx(ref.mu("s0"))


def test_purchase_expectation_clipped_to_value_range():
    """R18: the final expectation (after claim shift and price term) stays in the value range."""
    b = make_buyer(rationality=5.0, claim_reliance=1.0)
    dec = b.act(make_obs(listings=[Listing(7, "s0", 8.0, 1000.0)]))  # wildly inflated claim
    assert dec.purchase == 7
    assert dec.purchase_expectation == pytest.approx(20.0)


# --------------------------------------------------------------------------- final fix wave
def test_filtered_lie_still_scored_for_trust():
    """I9: a report outside the open-mindedness window does not move the belief, but it is still
    recorded, so a big lie lowers the sender's trust once the buyer's own purchase (q̂ = 12)
    shows it was wrong."""
    b = make_buyer(open_mindedness=0.1)  # window 0.1 · 20 = 2 around μ = 10
    b.act(make_obs(inbox=[msg("m1", "r1", "b01", "s0", 19.0)]))
    assert b.beliefs.mu("s0") == pytest.approx(10.0)  # filtered out of the belief
    b.act(make_obs(purchases=[REC]))
    assert b.trust.trust("b01") == pytest.approx(1 / 3)
