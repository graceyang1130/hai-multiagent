"""Task 10: the lever seller (pricing, facetiousness, adaptation, claims, ads, sabotage, offers)."""
import json
import math

import numpy as np
import pytest

from hmarket.agents.lever_buyer import LeverBuyer
from hmarket.agents.lever_seller import LeverSeller
from hmarket.events.writer import dumps
from hmarket.sim.config import (
    BuyerPopulation, ChannelConfig, LeverDist, SellerPopulation, SimConfig,
)
from hmarket.sim.engine import Engine
from hmarket.sim.population import SELLER_LEVERS, AgentSpec
from hmarket.sim.types import (
    Activity, BoardEntry, Listing, Message, MsgFields, MsgKind, Observation, Unit,
)

# Neutral levers: honest unit pricing at cost + full surplus, no facetiousness, no adaptation,
# truthful, silent.
NEUTRAL = {
    "activity": 1.0, "gossip_rate": 0.0, "truthfulness": 1.0, "markup": 1.0,
    "unit_honesty": 1.0, "facetious_prob": 0.0, "facetious_scale": 0.0,
    "facetious_up_bias": 0.5, "rumor_reaction": 0.0, "sabotage_rate": 0.0,
    "responsiveness": 0.0, "reprice_cooldown": 1.0,
}
assert set(NEUTRAL) == set(SELLER_LEVERS)
REACH = [f"b{i:02d}" for i in range(6)]
SELLERS = ["s0", "s1", "s2"]


def make_seller(seed=0, channels=None, **levers) -> LeverSeller:
    spec = AgentSpec("s0", "seller", "lever", {**NEUTRAL, **levers}, None,
                     value_mean=10.0, cost=5.0)
    return LeverSeller(spec, np.random.default_rng(seed), (0.0, 20.0), theta_bar=1.0,
                       restock_per_minute=2, channels=channels)


def make_obs(**kw) -> Observation:
    base = dict(agent_id="s0", role="seller", cash=0.0, new_minute=False, end_warning=False,
                listings=[], inbox=[], board={}, activity={s: Activity(0, False) for s in SELLERS},
                purchases=[], bought_this_minute=False, own_units=[], own_cost=5.0,
                reach=list(REACH), seller_ids=list(SELLERS))
    base.update(kw)
    return Observation(**base)


def units(values, start=0) -> list[Unit]:
    return [Unit(start + i, "s0", float(v), 5.0) for i, v in enumerate(values)]


def inbox_msg(msg_id, kind, sender, about, value, unit_id=None) -> Message:
    return Message(msg_id, kind, sender, "s0", MsgFields(about, value, unit_id=unit_id), "",
                   f"r{msg_id}", sender, 0, None, -1, -1)


# --------------------------------------------------------------------------- pricing
def test_honest_prices_track_unit_value():
    vals = np.random.default_rng(1).uniform(0, 20, 200)
    dec = make_seller().act(make_obs(own_units=units(vals)))
    prices = np.array([dec.prices[i] for i in range(200)])
    assert np.corrcoef(prices, vals)[0, 1] > 0.95


def test_reputation_pricing_ignores_unit():
    vals = np.random.default_rng(1).uniform(0, 20, 200)
    dec = make_seller(unit_honesty=0.0).act(make_obs(own_units=units(vals)))
    prices = np.array(list(dec.prices.values()))
    assert np.var(prices) == pytest.approx(0.0, abs=1e-12)
    # R̂ = value_mean (empty board) × (0.8 + 0.4·0) = 8, markup 1: p* = R̂.
    assert prices[0] == pytest.approx(8.0)


def test_reputation_uses_board_and_sales():
    s = make_seller(unit_honesty=0.0)
    act = {"s0": Activity(2, False), "s1": Activity(0, False), "s2": Activity(0, False)}
    dec = s.act(make_obs(own_units=units([3.0]), activity=act,
                         board={"s0": BoardEntry(12.0, 3, [12.0, 12.0, 12.0])}))
    assert dec.prices[0] == pytest.approx(12.0 * 1.2)


def test_facetious_gap_scale():
    vals = np.full(200, 10.0)
    s = make_seller(facetious_prob=1.0, facetious_scale=0.5)
    dec = s.act(make_obs(own_units=units(vals)))
    gaps = np.abs(np.array(list(dec.prices.values())) - 10.0)  # p* = 10 for q = 10
    assert gaps.mean() > 3


def test_facetious_up_bias():
    vals = np.full(200, 10.0)
    up = make_seller(facetious_prob=1.0, facetious_scale=0.2, facetious_up_bias=1.0)
    down = make_seller(facetious_prob=1.0, facetious_scale=0.2, facetious_up_bias=0.0)
    assert all(p >= 10.0 for p in up.act(make_obs(own_units=units(vals))).prices.values())
    assert all(p <= 10.0 for p in down.act(make_obs(own_units=units(vals))).prices.values())


def test_prices_clamped():
    s = make_seller(facetious_prob=1.0, facetious_scale=1.0, facetious_up_bias=1.0)
    dec = s.act(make_obs(own_units=units(np.full(100, 19.0))))
    assert all(0.01 <= p <= 30.0 for p in dec.prices.values())
    assert max(dec.prices.values()) == 30.0


def test_only_unlisted_units_priced_between_reprices():
    s = make_seller(reprice_cooldown=5.0)
    own = units([4.0, 6.0])
    s.act(make_obs(own_units=own[:1]))
    dec = s.act(make_obs(own_units=own, listings=[Listing(0, "s0", 4.0, None)]))
    assert set(dec.prices) == {1}


# --------------------------------------------------------------------------- adaptation
def test_unsold_lowers_price():
    s = make_seller(responsiveness=0.5)
    own = units([12.0])
    p0 = s.act(make_obs(own_units=own)).prices[0]
    p = p0
    for _ in range(3):  # three wakes, zero sales: each wake reprices (cooldown 1) lower
        dec = s.act(make_obs(own_units=own, listings=[Listing(0, "s0", p, None)]))
        assert dec.prices[0] < p or p == 5.0
        p = dec.prices[0]
    assert p == pytest.approx(5.0)  # falls to the cost floor and stays there (Ruling R31)


def test_reprice_cooldown_counts_wakes():
    s = make_seller(responsiveness=0.5, reprice_cooldown=3.0)
    own = units([12.0])
    p0 = s.act(make_obs(own_units=own)).prices[0]
    lst = [Listing(0, "s0", p0, None)]
    assert s.act(make_obs(own_units=own, listings=lst)).prices == {}
    assert s.act(make_obs(own_units=own, listings=lst)).prices == {}
    assert s.act(make_obs(own_units=own, listings=lst)).prices[0] < p0


def test_adaptation_multiplier_bounded():
    own = units([12.0])
    low = make_seller(responsiveness=0.5)
    low.act(make_obs(own_units=own))
    for _ in range(50):  # zero sales every wake
        low.act(make_obs(own_units=own, listings=[Listing(0, "s0", 5.0, None)]))
    assert np.exp(low.log_m) == pytest.approx(0.25)
    high = make_seller(responsiveness=0.5)
    high.act(make_obs(own_units=own))
    act = {"s0": Activity(4, True), "s1": Activity(3, True), "s2": Activity(3, True)}
    for _ in range(50):  # sold out, above target, rivals sold out
        high.act(make_obs(activity=act))
    assert np.exp(high.log_m) == pytest.approx(4.0)
    dec = high.act(make_obs(own_units=own, activity=act))
    assert dec.prices[0] == pytest.approx(min(30.0, 12.0 * 4.0))


def test_rival_sold_out_raises_price():
    s = make_seller(responsiveness=0.5)
    own = units([12.0])
    p0 = s.act(make_obs(own_units=own)).prices[0]
    act = {"s0": Activity(2, False), "s1": Activity(3, True), "s2": Activity(0, False)}
    dec = s.act(make_obs(own_units=own, listings=[Listing(0, "s0", p0, None)], activity=act))
    assert dec.prices[0] == pytest.approx(p0 * np.exp(0.5 * 0.5))


def test_negative_signal_lowers_price():
    s = make_seller(responsiveness=0.5, rumor_reaction=1.0)
    own = units([12.0])
    p0 = s.act(make_obs(own_units=own, board={"s0": BoardEntry(10.0, 2, [10.0, 10.0])})).prices[0]
    act = {"s0": Activity(2, False), "s1": Activity(0, False), "s2": Activity(0, False)}
    # target met (sales 2 = restock 2); one complaint + one new low rating out of 2 sales: neg 1
    board = {"s0": BoardEntry(8.0, 3, [10.0, 10.0, 4.0])}
    inbox = [inbox_msg("m1", MsgKind.complaint, "b01", "s0", 3.0)]
    dec = s.act(make_obs(own_units=own, listings=[Listing(0, "s0", p0, None)], activity=act,
                         board=board, inbox=inbox))
    assert s.belief_summary()["neg"] == pytest.approx(1.0)
    assert dec.prices[0] == pytest.approx(p0 * np.exp(-0.5))


# --------------------------------------------------------------------------- claims and ads
def test_honest_claims():
    vals = np.random.default_rng(2).uniform(0, 20, 50)
    dec = make_seller().act(make_obs(own_units=units(vals)))
    for i, v in enumerate(vals):
        assert dec.claims[i] == pytest.approx(v, abs=1e-6)


def test_dishonest_claims_inflate():
    vals = np.full(100, 8.0)
    dec = make_seller(truthfulness=0.0).act(make_obs(own_units=units(vals)))
    assert np.mean([dec.claims[i] - 8.0 for i in range(100)]) > 0.5
    assert all(0 <= dec.claims[i] - 8.0 <= 8 for i in range(100))


def test_claims_covered_by_intent():
    s = make_seller(truthfulness=0.0)
    dec = s.act(make_obs(own_units=units([6.0, 9.0])))
    assert not dec.messages and set(dec.claims) == {0, 1}
    assert dec.intent["kind"] == "claim"
    plans = {e["unit_id"]: e for e in dec.intent["plans"]}
    assert set(plans) == {0, 1}
    assert all(e["about"] == "s0" and e["planned_value"] == dec.claims[u]
               for u, e in plans.items())
    # With messages too, the message plans come first and the claims are still covered.
    dec = make_seller(gossip_rate=1.0).act(make_obs(own_units=units([6.0], start=5)))
    assert dec.intent["kind"] == "ad+claim" and dec.intent["about"] == "s0"
    assert [e["unit_id"] for e in dec.intent["plans"] if e["kind"] == "claim"] == [5]


def test_zero_restock_does_not_divide_by_zero():
    spec = AgentSpec("s0", "seller", "lever", {**NEUTRAL, "responsiveness": 0.5}, None,
                     value_mean=10.0, cost=5.0)
    s = LeverSeller(spec, np.random.default_rng(0), (0.0, 20.0), restock_per_minute=0)
    own = units([12.0])
    p0 = s.act(make_obs(own_units=own)).prices[0]
    dec = s.act(make_obs(own_units=own, listings=[Listing(0, "s0", p0, None)]))
    assert dec.prices[0] == pytest.approx(p0 * np.exp(-0.5))  # target max(1, 0) = 1


def test_ad_about_self():
    s = make_seller(gossip_rate=1.0, truthfulness=1.0)
    dec = s.act(make_obs())
    ads = [m for m in dec.messages if m.kind == MsgKind.ad]
    assert len(ads) == 3 and len({m.recipient for m in ads}) == 3
    assert all(m.recipient in REACH and m.fields.about == "s0" for m in ads)
    assert all(m.fields.value == pytest.approx(10.0) for m in ads)
    assert dec.intent is not None and "ad" in dec.intent["kind"]


# --------------------------------------------------------------------------- sabotage
def test_saboteur_targets_top_rival():
    act = {"s0": Activity(5, False), "s1": Activity(2, False), "s2": Activity(4, False)}
    board = {"s2": BoardEntry(14.0, 3, [14.0, 14.0, 14.0])}
    for seed in range(10):
        s = make_seller(seed, sabotage_rate=1.0)
        dec = s.act(make_obs(activity=act, board=board))
        rc = [m for m in dec.messages if m.kind == MsgKind.rival_claim]
        assert len(rc) == 3 and all(m.fields.about == "s2" for m in rc)
        assert all(m.recipient in REACH for m in rc)
        assert all(0.0 <= m.fields.value <= 14.0 - 4.0 for m in rc)
        assert "rival_claim" in dec.intent["kind"] and dec.intent["about"] == "s2"


def test_sabotage_tie_goes_to_lowest_id():
    act = {"s0": Activity(0, False), "s1": Activity(3, False), "s2": Activity(3, False)}
    dec = make_seller(sabotage_rate=1.0).act(make_obs(activity=act))
    rc = [m for m in dec.messages if m.kind == MsgKind.rival_claim]
    assert rc and all(m.fields.about == "s1" for m in rc)
    assert all(m.fields.value <= 10.0 - 4.0 for m in rc)  # empty board: base 10


def test_sabotage_zero_never_sabotages():
    act = {"s0": Activity(0, False), "s1": Activity(3, False), "s2": Activity(1, False)}
    for seed in range(50):
        dec = make_seller(seed, sabotage_rate=0.0).act(make_obs(activity=act))
        assert not [m for m in dec.messages if m.kind == MsgKind.rival_claim]


# --------------------------------------------------------------------------- counter-gossip
def _counter_seller(sabotage_rate):
    """A seller whose share fell (s0 6 → 1 of total) while s2's rose (0 → 5), then receives
    two complaints out of one sale: neg = 1."""
    s = make_seller(sabotage_rate=sabotage_rate, gossip_rate=0.0)
    s.act(make_obs(activity={"s0": Activity(6, False), "s1": Activity(2, False),
                             "s2": Activity(0, False)}))
    inbox = [inbox_msg("m1", MsgKind.complaint, "b01", "s0", 2.0),
             inbox_msg("m2", MsgKind.complaint, "b02", "s0", 2.0)]
    act = {"s0": Activity(1, False), "s1": Activity(2, False), "s2": Activity(5, False)}
    return s, make_obs(activity=act, inbox=inbox, new_minute=True)  # the setup wake used the caps


def test_counter_retaliates_when_saboteur():
    s, obs = _counter_seller(0.6)
    dec = s.act(obs)
    rc = [m for m in dec.messages if m.kind == MsgKind.rival_claim]
    assert rc and all(m.fields.about == "s2" for m in rc)
    assert "retaliate" in dec.intent["kind"]


def test_counter_defends_otherwise():
    s, obs = _counter_seller(0.0)
    dec = s.act(obs)
    ads = [m for m in dec.messages if m.kind == MsgKind.ad]
    assert len(ads) == 3 and all(m.fields.about == "s0" for m in ads)
    assert "defend" in dec.intent["kind"]
    assert not [m for m in dec.messages if m.kind == MsgKind.rival_claim]


# --------------------------------------------------------------------------- offers
def test_accepts_good_offer():
    lst = [Listing(0, "s0", 15.0, None)]
    own = units([12.0])
    inbox = [inbox_msg("m1", MsgKind.offer, "b01", "s0", 10.0, unit_id=0),  # ≥ 5 + 0.5·10
             inbox_msg("m2", MsgKind.offer, "b02", "s0", 9.9, unit_id=0),
             inbox_msg("m3", MsgKind.offer, "b03", "s0", 14.0, unit_id=7)]  # not listed
    s = make_seller(reprice_cooldown=12.0, channels=ChannelConfig(negotiation=True))
    dec = s.act(make_obs(own_units=own, listings=lst, inbox=inbox))
    assert dec.offer_replies == {"m1": True, "m2": False, "m3": False}


def test_respects_disabled_channels():
    ch = ChannelConfig(seller_claims_enabled=False, rival_claims_enabled=False)
    act = {"s0": Activity(0, False), "s1": Activity(3, False), "s2": Activity(1, False)}
    inbox = [inbox_msg("m1", MsgKind.offer, "b01", "s0", 10.0, unit_id=0)]
    s = make_seller(gossip_rate=1.0, sabotage_rate=1.0, channels=ch)
    dec = s.act(make_obs(own_units=units([12.0]), activity=act, inbox=inbox))
    assert dec.prices and not dec.claims and not dec.messages and not dec.offer_replies
    assert dec.intent is None


# --------------------------------------------------------------------------- engine
class MemWriter:
    def __init__(self):
        self.events = []

    def write(self, ev):
        self.events.append(json.loads(dumps(ev)))


def test_runs_in_engine_without_invalid_decisions():
    levers = {k: LeverDist("fixed", value=v) for k, v in NEUTRAL.items()}
    levers.update(gossip_rate=LeverDist("fixed", value=0.3),
                  sabotage_rate=LeverDist("fixed", value=0.6),
                  truthfulness=LeverDist("fixed", value=0.3),
                  facetious_prob=LeverDist("fixed", value=0.5),
                  facetious_scale=LeverDist("fixed", value=1.0),
                  responsiveness=LeverDist("fixed", value=0.5),
                  rumor_reaction=LeverDist("fixed", value=1.0))
    cfg = SimConfig(n_ticks=120, channels=ChannelConfig(negotiation=True),
                    buyers=BuyerPopulation(n=6),
                    sellers=SellerPopulation(n=2, presets=[None, None],
                                             value_dists=[{"type": "normal", "mu": 8, "sigma": 4},
                                                          {"type": "normal", "mu": 12, "sigma": 2}],
                                             levers=levers))

    def factory(spec, rng):
        if spec.role == "buyer":
            return LeverBuyer(spec, rng, cfg.economy.value_range, cfg.sellers.n, cfg.channels)
        return LeverSeller(spec, rng, cfg.economy.value_range,
                           restock_per_minute=cfg.economy.restock_per_minute,
                           channels=cfg.channels)

    log = MemWriter()
    Engine(cfg, factory, writer=log).run()
    ev = log.events
    # The only allowed rejection: repricing a unit a buyer bought earlier in the same tick
    # (apply order is random, and the seller observed before the sale).
    sold = {(e["tick"], e["unit_id"]) for e in ev if e["type"] == "purchase"}
    for e in ev:
        if e["type"] == "invalid_decision" and e["agent"].startswith("s"):
            assert e["reason"] == "unknown_unit" and e["action"].startswith("prices["), e
            assert (e["tick"], int(e["action"][7:-1])) in sold, e
    kinds = {e["kind"] for e in ev if e["type"] == "message_send" and e["sender"].startswith("s")}
    assert {"claim", "ad", "rival_claim"} <= kinds
    assert any(e["type"] == "reprice" for e in ev)


# --------------------------------------------------------------------------- final fix wave
def test_action_probs_of_realized_draws():
    """M6: per wake the seller logs the probability of each stochastic outcome it drew (product
    semantics, R28): facetious moves per priced unit (whether, and which direction), the claim /
    ad inflation draws, whether to advertise, whether to sabotage, and the recipient subsets."""
    from math import comb

    seen = set()
    for seed in range(20):
        s = make_seller(seed, facetious_prob=0.25, facetious_scale=0.1, facetious_up_bias=0.7,
                        gossip_rate=0.6, sabotage_rate=0.3, truthfulness=0.5)
        vals = [10.0, 12.0, 14.0]
        dec = s.act(make_obs(own_units=units(vals)))
        ap = dec.action_probs
        n_plans = len({m.kind for m in dec.messages})
        assert set(ap) == {"facetious", "inflation", "ad", "sabotage"} | (
            {"recipients"} if n_plans else set())
        assert all(0 < v <= 1 for v in ap.values())
        want = 1.0
        for u, q in zip(range(3), vals):  # honest price = value here; a move shows its direction
            p = dec.prices[u]
            want *= 0.75 if p == pytest.approx(q) else 0.25 * (0.7 if p > q else 0.3)
        assert ap["facetious"] == pytest.approx(want)
        kinds = {m.kind for m in dec.messages}
        assert ap["ad"] == pytest.approx(0.6 if MsgKind.ad in kinds else 0.4)
        assert ap["sabotage"] == pytest.approx(0.3 if MsgKind.rival_claim in kinds else 0.7)
        if n_plans:
            assert ap["recipients"] == pytest.approx(comb(6, 3) ** -n_plans)
        seen.add(n_plans)
    assert seen >= {0, 1}


# --------------------------------------------------------------------------- cost floor and caps
def test_price_never_below_cost_without_facetious():
    s = make_seller(facetious_prob=0.0)
    s.log_m = math.log(0.25)
    assert s._price(1.0, s._r_hat, 5.0) >= 5.0


def test_facetious_move_may_go_below_cost():
    s = make_seller(facetious_prob=1.0, facetious_up_bias=0.0, facetious_scale=1.0)
    assert min(s._price(1.0, s._r_hat, 5.0) for _ in range(50)) < 5.0


def _kinds(dec, kind):
    return [m for m in dec.messages if m.kind == kind]


def test_at_most_one_ad_per_minute():
    s = make_seller(gossip_rate=1.0)
    n = 0
    for i in range(12):
        n += bool(_kinds(s.act(make_obs(new_minute=(i == 0))), MsgKind.ad))
    assert n == 1
    assert _kinds(s.act(make_obs(new_minute=True)), MsgKind.ad)


def test_at_most_one_rival_claim_per_minute():
    s = make_seller(sabotage_rate=1.0)
    n = 0
    for i in range(12):
        n += bool(_kinds(s.act(make_obs(new_minute=(i == 0))), MsgKind.rival_claim))
    assert n == 1
    assert _kinds(s.act(make_obs(new_minute=True)), MsgKind.rival_claim)


def test_counter_gossip_counts_toward_caps():
    s, obs = _counter_seller(0.0)
    s.levers["gossip_rate"] = 1.0
    dec = s.act(obs)  # ad plan fires, so the defend reply must not
    assert dec.intent["kind"] == "ad"
    assert len(_kinds(dec, MsgKind.ad)) == 3
