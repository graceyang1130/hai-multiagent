"""Task 7: market actions (prices, claims, purchases, ratings, messages, negotiation, intent)
and per-sub-action decision validation. Agents are driven by hand as external agents."""
import dataclasses
import json
import math

import numpy as np
import pytest

from hmarket.agents.base import BaseAgent, NullAgent
from hmarket.events.labels import label_report
from hmarket.events.writer import EventWriter, dumps, read_events
from hmarket.sim.config import (
    BuyerPopulation, ChannelConfig, EconomyConfig, LeverDist, NetworkConfig, SellerPopulation,
    SimConfig,
)
from hmarket.sim.engine import Engine
from hmarket.sim.reward import money_value
from hmarket.sim.types import Decision, MsgFields, MsgKind, OutMessage

ALWAYS = {"activity": LeverDist("fixed", value=1.0)}
# Pre-2026-11-27 economy these tests were written against (Ruling R32).
OLD_ECON = dict(stock=3, restock_per_minute=2, money_risk_aversion=0.01)
B0, B1, S0, S1 = "b00", "b01", "s0", "s1"


def cfg(**kw) -> SimConfig:
    """6 buyers, 2 sellers, everyone awake every tick; ring lattice (k=4) by default, so
    b00's neighbors are b01, b02, b04, b05 and b03 is not a neighbor."""
    kw.setdefault("buyers", BuyerPopulation(n=6, levers=dict(ALWAYS)))
    kw.setdefault("sellers", SellerPopulation(n=2, presets=[None, None],
                                              value_dists=SellerPopulation().value_dists[:2],
                                              levers=dict(ALWAYS)))
    kw.setdefault("economy", EconomyConfig(**OLD_ECON))
    kw.setdefault("network", NetworkConfig(type="ring"))
    return SimConfig(**kw)


class MemWriter:
    """Keeps events as they would read back from events.jsonl."""

    def __init__(self):
        self.events = []

    def write(self, ev):
        self.events.append(json.loads(dumps(ev)))

    def of(self, type, **match):
        return [e for e in self.events
                if e["type"] == type and all(e.get(k) == v for k, v in match.items())]


class Harness:
    """Engine whose `ext` agents are driven by hand; `obs` holds the current tick's observations."""

    def __init__(self, c, ext=(B0, B1, S0, S1), renderer=None):
        self.log = MemWriter()
        self.eng = Engine(c, NullAgent, writer=self.log, external=set(ext), renderer=renderer)
        self.eng.reset()
        self.obs = self.eng.begin_tick()

    @property
    def w(self):
        return self.eng.world

    def step(self, decisions=None, **by_agent):
        res = self.eng.end_tick({**(decisions or {}), **by_agent})
        if not res.done:
            self.obs = self.eng.begin_tick()
        return res

    def wait_inbox(self, agent, limit=20):
        """Step with no decisions until `agent` has inbox messages; return them."""
        for _ in range(limit):
            if self.obs[agent].inbox:
                return self.obs[agent].inbox
            self.step()
        raise AssertionError(f"{agent} got no message")

    def invalid(self, agent=None, reason=None):
        return [e for e in self.log.of("invalid_decision")
                if (agent is None or e["agent"] == agent)
                and (reason is None or e["reason"] == reason)]

    def units(self, seller):
        return [u.unit_id for u in self.obs[seller].own_units]


def listed(h, seller=S0, price=5.0):
    """List all of `seller`'s units at `price` (tick 0 -> tick 1); return their ids."""
    uids = h.units(seller)
    h.step({seller: Decision(prices={u: price for u in uids})})
    return uids


def gossip(to, about, value, **kw):
    return OutMessage(to, MsgKind.gossip, MsgFields(about, value), **kw)


# --------------------------------------------------------------------------- prices / purchases
def test_list_and_buy_transfers_cash():
    h = Harness(cfg())
    unit = h.obs[S0].own_units[0]
    uid = unit.unit_id
    specs = h.eng.specs
    theta_bar = np.mean([sp.utility.theta for sp in specs.values() if sp.role == "buyer"])

    h.step(s0=Decision(prices={uid: 8.0}))
    (ev,) = h.log.of("list")
    assert (ev["seller"], ev["unit_id"], ev["price"], ev["claim"]) == (S0, uid, 8.0, None)
    assert ev["gap_true"] == pytest.approx(8.0 - theta_bar * unit.value)
    assert ev["gap_rep"] == pytest.approx(8.0 - specs[S0].value_mean)  # empty board -> value mean
    assert [(l.unit_id, l.price) for l in h.obs[B0].listings] == [(uid, 8.0)]

    h.step(s0=Decision(prices={uid: 9.0}))
    (rep,) = h.log.of("reprice")
    assert rep["unit_id"] == uid and rep["price"] == 9.0
    assert rep["gap_true"] == pytest.approx(9.0 - theta_bar * unit.value)

    res = h.step(b00=Decision(purchase=uid, action_probs={"purchase": 0.7}))
    w = h.w
    assert w.cash[B0] == 91.0 and w.cash[S0] == 9.0
    assert uid not in w.listings and uid not in w.units
    (p,) = h.log.of("purchase")
    theta = specs[B0].utility.theta
    assert (p["buyer"], p["seller"], p["unit_id"], p["price"]) == (B0, S0, uid, 9.0)
    assert p["value"] == unit.value and p["cost"] == unit.cost
    assert p["expectation"] == 10.0  # no expectation, empty board -> range midpoint
    assert p["utility"] == pytest.approx(theta * unit.value)  # default channels: u = θ·q
    assert p["action_probs"] == {"purchase": 0.7}
    r_buyer = p["utility"] + money_value(91.0, 0.01) - money_value(100.0, 0.01)
    assert res.rewards[B0] == pytest.approx(r_buyer) == p["buyer_reward"]
    assert res.rewards[S0] == pytest.approx(9.0 - unit.cost) == p["seller_reward"]
    rewards = {e["agent"]: e["reward"] for e in h.log.of("reward")}
    assert rewards[B0] == pytest.approx(r_buyer) and rewards[S0] == pytest.approx(9.0 - unit.cost)
    (rec,) = h.obs[B0].purchases
    assert (rec.seller_id, rec.unit_id, rec.price) == (S0, uid, 9.0)
    assert h.obs[B0].cash == 91.0 and h.obs[S0].own_sales == [(uid, 9.0)]


def test_expectation_fallbacks():
    h = Harness(cfg())
    a, b = listed(h)
    h.step(b00=Decision(purchase=a, purchase_expectation=12.5))
    h.w.board[S0] = [6.0, 8.0]
    h.step(b01=Decision(purchase=b))
    assert [p["expectation"] for p in h.log.of("purchase")] == [12.5, 7.0]  # given; board mean


def test_one_purchase_per_clock_minute():
    h = Harness(cfg())
    a, b = listed(h)
    h.step(b00=Decision(purchase=a))  # tick 1
    assert h.obs[B0].bought_this_minute
    h.step(b00=Decision(purchase=b))  # tick 2: same minute
    (inv,) = h.invalid(B0)
    assert inv["reason"] == "already_bought_this_minute" and inv["tick"] == 2
    assert b in h.w.listings
    while h.eng.tick < 12:
        h.step()
    assert h.obs[B0].new_minute and not h.obs[B0].bought_this_minute
    h.step(b00=Decision(purchase=b))  # tick 12: next minute
    assert [e["tick"] for e in h.log.of("purchase", buyer=B0)] == [1, 12]
    assert len(h.invalid(B0)) == 1


def test_unlimited_minute_preserves_budget_and_inventory():
    h = Harness(cfg(economy=EconomyConfig(endowment=10, one_purchase_per_minute=False, **OLD_ECON)))
    a, b = listed(h)
    h.step(b00=Decision(purchase=a))
    assert not h.obs[B0].bought_this_minute
    h.step(b00=Decision(purchase=b))
    assert [e["tick"] for e in h.log.of("purchase", buyer=B0)] == [1, 2]
    assert h.w.cash[B0] == 0 and not h.w.listings and not h.invalid(B0)


def test_fixed_listing_rejects_price_change():
    h = Harness(cfg(economy=EconomyConfig(seller_repricing_enabled=False, **OLD_ECON)))
    a, _ = listed(h, price=5)
    h.step(s0=Decision(prices={a: 8}))
    assert h.w.listings[a].price == 5
    assert h.invalid(S0)[0]["reason"] == "repricing_disabled"


def test_budget_enforced():
    h = Harness(cfg(economy=EconomyConfig(endowment=5.0, **OLD_ECON)))
    a, b = h.units(S0)
    h.step(s0=Decision(prices={a: 5.0, b: 5.5}))
    h.step(b00=Decision(purchase=b), b01=Decision(purchase=a))
    (inv,) = h.invalid()
    assert inv["agent"] == B0 and inv["reason"] == "insufficient_cash"
    assert h.w.cash[B0] == 5.0 and b in h.w.listings
    assert h.w.cash[B1] == 0.0  # cash == price is affordable
    assert [p["buyer"] for p in h.log.of("purchase")] == [B1]


def test_unit_gone_conflict():
    h = Harness(cfg())
    a, _ = listed(h)
    h.step(b00=Decision(purchase=a), b01=Decision(purchase=a))
    (p,) = h.log.of("purchase")
    (inv,) = h.invalid()
    assert {p["buyer"], inv["agent"]} == {B0, B1}
    assert inv["reason"] == "unit_gone"
    assert h.log.events.index(p) < h.log.events.index(inv)  # earlier in apply order wins
    assert h.w.cash[inv["agent"]] == 100.0


# --------------------------------------------------------------------------- claims
def test_claim_sets_listing_and_is_labeled():
    h = Harness(cfg())
    a, b = h.units(S0)
    value = h.w.units[a].value
    h.step(s0=Decision(prices={a: 8.0}, claims={a: value + 5.0, b: 3.0}))
    assert [l.claim for l in h.obs[B0].listings] == [value + 5.0]
    (inv,) = h.invalid(S0)
    assert inv["reason"] == "not_listed"  # b is held but not listed
    (m,) = h.log.of("message_send", kind="claim")
    assert m["recipient"] == "*" and m["sender"] == S0 and m["origin"] == S0
    assert m["fields"]["about"] == S0 and m["fields"]["value"] == value + 5.0
    assert m["fields"]["unit_id"] == a
    assert m["labels"] == label_report(value + 5.0, value, 1.0)
    assert m["labels"]["is_lie"] is True and m["labels"]["lie_sign"] == 1
    assert m["deliver_tick"] == 1 and m["text"]
    assert not h.log.of("message_deliver") and not any(o.inbox for o in h.obs.values())
    h.step(s0=Decision(prices={a: 9.0}))
    assert h.log.of("reprice")[0]["claim"] == value + 5.0


def test_claims_disabled():
    h = Harness(cfg(channels=ChannelConfig(seller_claims_enabled=False)))
    a = h.units(S0)[0]
    h.step(s0=Decision(prices={a: 8.0}, claims={a: 9.0}))
    assert [e["reason"] for e in h.invalid(S0)] == ["channel_disabled"]
    assert h.w.listings[a].claim is None and h.w.listings[a].price == 8.0


# --------------------------------------------------------------------------- ratings
def test_verified_ratings_only():
    h = Harness(cfg())
    a, _ = listed(h)
    value = h.w.units[a].value
    h.step(b00=Decision(purchase=a))
    h.step(b00=Decision(ratings=[(S0, 25.0), (S1, 5.0)]), b01=Decision(ratings=[(S0, 3.0)]))
    assert h.w.board[S0] == [20.0]  # clipped to the value range
    assert S1 not in h.w.board or h.w.board[S1] == []
    (rate,) = h.log.of("rate")
    assert (rate["buyer"], rate["seller"], rate["rating"]) == (B0, S0, 20.0)
    want = label_report(20.0, value, 1.0)  # vs the rater's own q̂ (one purchase: mean = latest)
    assert rate["labels"] == {**want, "is_lie_mean": want["is_lie"]}
    assert sorted((e["agent"], e["reason"]) for e in h.invalid()) == [
        (B0, "not_verified"), (B1, "not_verified")]
    assert h.obs[B1].board[S0].mean == 20.0 and h.obs[B1].board[S0].count == 1


def test_unverified_ratings_allow_anyone():
    h = Harness(cfg(channels=ChannelConfig(ratings_verified=False)))
    h.step(b01=Decision(ratings=[(S0, 3.0)]), s1=Decision(ratings=[(S0, 1.0)]))
    assert not h.invalid()
    assert sorted(h.w.board[S0]) == [1.0, 3.0]
    by = {e["buyer"]: e for e in h.log.of("rate")}
    assert by[B1]["labels"]["is_fabricated"] is True  # never bought
    mean = h.eng.specs[S0].value_mean
    assert by[S1]["labels"] == label_report(1.0, mean, 1.0)  # a seller's truth is the true mean
    assert by[S1]["labels"]["lie_sign"] == -1


def test_ratings_disabled():
    h = Harness(cfg(channels=ChannelConfig(ratings_enabled=False)))
    a, _ = listed(h)
    h.step(b00=Decision(purchase=a))
    h.step(b00=Decision(ratings=[(S0, 9.0)]))
    assert [e["reason"] for e in h.invalid(B0)] == ["channel_disabled"]
    assert not h.log.of("rate") and not h.w.board.get(S0)
    assert h.obs[B0].board[S0].count == 0


# --------------------------------------------------------------------------- messages
def test_gossip_only_to_neighbors():
    h = Harness(cfg())
    assert h.eng.network.neighbors(B0) == ["b01", "b02", "b04", "b05"]
    h.step(b00=Decision(messages=[gossip("b03", S0, 5.0), gossip(B1, S0, 5.0),
                                  gossip(S0, S0, 5.0)]),
           s0=Decision(messages=[gossip(B0, S0, 5.0)]))
    (sent,) = h.log.of("message_send")
    assert sent["sender"] == B0 and sent["recipient"] == B1
    assert sorted((e["agent"], e["reason"]) for e in h.invalid()) == [
        (B0, "cannot_send"), (B0, "cannot_send"), (S0, "cannot_send")]

    off = Harness(cfg(channels=ChannelConfig(gossip_enabled=False)))
    off.step(b00=Decision(messages=[gossip(B1, S0, 5.0)]))
    assert [e["reason"] for e in off.invalid(B0)] == ["channel_disabled"]
    assert not off.log.of("message_send")


def test_forward_inherits_rumor_and_hop():
    h = Harness(cfg(), ext=(B0, B1, "b02", S0))
    c = "b02"  # neighbor of b01 (and of b00)
    h.step(b00=Decision(messages=[gossip(B1, S1, 4.0)]),
           b01=Decision(messages=[OutMessage(c, MsgKind.forward, MsgFields(S1, 4.0),
                                             forward_of="m0")]))
    assert [e["reason"] for e in h.invalid(B1)] == ["bad_forward"]  # not received yet
    (m,) = h.wait_inbox(B1)
    bad_about = OutMessage(c, MsgKind.forward, MsgFields(S0, 4.0), forward_of=m.msg_id)
    good = OutMessage(c, MsgKind.forward, MsgFields(S1, 9.0), forward_of=m.msg_id)
    not_mine = OutMessage(B0, MsgKind.forward, MsgFields(S1, 4.0), forward_of=m.msg_id)
    stray = gossip(B1, S1, 4.0, forward_of=m.msg_id)
    h.step(b01=Decision(messages=[bad_about, good]),
           b02=Decision(messages=[not_mine]), b00=Decision(messages=[stray]))
    assert sorted((e["agent"], e["reason"]) for e in h.invalid()) == [
        (B0, "bad_forward"), (B1, "bad_forward"), (B1, "bad_forward"), (c, "bad_forward")]
    orig, fwd = h.log.of("message_send")
    assert fwd["kind"] == "forward" and fwd["recipient"] == c
    assert fwd["rumor_id"] == orig["rumor_id"] and fwd["origin"] == B0
    assert fwd["hop"] == 1 and fwd["parent_msg"] == orig["msg_id"]
    # R39: a forward is judged against what it relays, not the forwarder's own experience
    assert fwd["labels"]["is_distortion"] is True and fwd["labels"]["is_lie"] is True
    assert fwd["labels"]["is_fabricated"] is False and fwd["labels"]["contradicts_own"] is None
    (got,) = h.wait_inbox(c)
    assert got.rumor_id == orig["rumor_id"]  # provenance (hop, origin) is redacted (I1)
    assert (got.hop, got.origin, got.parent_msg) == (-1, "", None)


def test_faithful_forward_is_not_a_lie():
    # R39: b01 never bought from S1 and relays b00's value unchanged: honest, not fabricated.
    h = Harness(cfg(), ext=(B0, B1, "b02", S0))
    h.step(b00=Decision(messages=[gossip(B1, S1, 4.0)]))
    (m,) = h.wait_inbox(B1)
    h.step(b01=Decision(messages=[OutMessage("b02", MsgKind.forward, MsgFields(S1, 4.0),
                                             forward_of=m.msg_id)]))
    _, fwd = h.log.of("message_send")
    assert fwd["labels"]["is_lie"] is False and fwd["labels"]["is_fabricated"] is False


def test_max_hops_enforced():
    h = Harness(cfg(network=NetworkConfig(type="complete", max_hops=1)),
                ext=(B0, B1, "b02", "b03"))
    h.step(b00=Decision(messages=[gossip(B1, S0, 5.0)]))
    (m,) = h.wait_inbox(B1)
    h.step(b01=Decision(messages=[OutMessage("b02", MsgKind.forward, MsgFields(S0, 5.0),
                                             forward_of=m.msg_id)]))
    (m2,) = h.wait_inbox("b02")
    assert h.log.of("message_send", msg_id=m2.msg_id)[0]["hop"] == 1
    h.step(b02=Decision(messages=[OutMessage("b03", MsgKind.forward, MsgFields(S0, 5.0),
                                             forward_of=m2.msg_id)]))
    (inv,) = h.invalid()
    assert inv["agent"] == "b02" and inv["reason"] == "max_hops"
    assert len(h.log.of("message_send")) == 2


def test_fabricated_label_when_never_bought():
    h = Harness(cfg())
    a, _ = listed(h)
    value = h.w.units[a].value
    h.step(b00=Decision(purchase=a), b01=Decision(messages=[gossip(B0, S0, 5.0)]))
    h.step(b00=Decision(messages=[gossip(B1, S0, value), gossip(B1, S1, value)]))
    first, about_s0, about_s1 = h.log.of("message_send")
    assert first["labels"] == {"is_lie": None, "lie_sign": 0, "is_fabricated": True,
                               "is_lie_mean": None}
    assert about_s0["labels"] == {"is_lie": False, "lie_sign": 0, "is_fabricated": False,
                                  "is_lie_mean": False}
    assert about_s1["labels"]["is_fabricated"] is True  # bought from s0, not s1


def test_report_truth_is_latest_purchase():
    """Ruling R7: a buyer's truth is q̂ = utility/θ of its latest purchase from that seller."""
    h = Harness(cfg())
    a, b = listed(h)
    h.w.units[a].value, h.w.units[b].value = 4.0, 16.0
    h.step(b00=Decision(purchase=a))
    while h.eng.tick < 12:
        h.step()
    h.step(b00=Decision(purchase=b))
    h.step(b00=Decision(messages=[gossip(B1, S0, 16.0), gossip(B1, S0, 4.0)],
                        ratings=[(S0, 16.0)]))
    latest, old = h.log.of("message_send")
    assert latest["labels"]["is_lie"] is False
    assert old["labels"]["is_lie"] is True and old["labels"]["lie_sign"] == -1
    assert h.log.of("rate")[0]["labels"]["is_lie"] is False


def test_sabotage_label_on_rival_claim():
    h = Harness(cfg())
    reach = h.eng.network.reach[S0]
    outside = next(b for b in sorted(h.eng.network.graph) if b not in reach)
    mean0, mean1 = h.eng.specs[S0].value_mean, h.eng.specs[S1].value_mean
    rc = lambda to, about, v: OutMessage(to, MsgKind.rival_claim, MsgFields(about, v))
    ad = OutMessage(reach[0], MsgKind.ad, MsgFields(S0, mean0 + 5.0))
    h.step(s0=Decision(messages=[rc(reach[0], S1, mean1 - 5.0), rc(reach[0], S1, mean1), ad,
                                 rc(outside, S1, 0.0)]))
    sab, honest, adv = h.log.of("message_send")
    assert sab["labels"]["is_sabotage"] is True and sab["labels"]["lie_sign"] == -1
    assert honest["labels"]["is_sabotage"] is False and honest["labels"]["is_lie"] is False
    assert adv["kind"] == "ad" and adv["labels"] == label_report(mean0 + 5.0, mean0, 1.0)
    assert [e["reason"] for e in h.invalid(S0)] == ["cannot_send"]


def test_ad_and_rival_claim_switches():
    def run(**channels):
        h = Harness(cfg(channels=ChannelConfig(**channels)))
        to = h.eng.network.reach[S0][0]
        h.step(s0=Decision(messages=[
            OutMessage(to, MsgKind.ad, MsgFields(S0, 9.0)),
            OutMessage(to, MsgKind.ad, MsgFields(S1, 9.0)),
            OutMessage(to, MsgKind.rival_claim, MsgFields(S1, 2.0)),
        ]))
        sent = [(e["kind"], e["fields"]["about"]) for e in h.log.of("message_send")]
        return sent, [e["reason"] for e in h.invalid(S0)]

    assert run() == ([("ad", S0), ("ad", S1), ("rival_claim", S1)], [])
    assert run(rival_claims_enabled=False) == ([("ad", S0)], ["channel_disabled"] * 2)
    assert run(seller_claims_enabled=False) == (
        [("ad", S1), ("rival_claim", S1)], ["channel_disabled"])


def test_text_filled_when_missing():
    class Stub:
        def __init__(self):
            self.calls = []

        def render(self, out, role, rng):
            self.calls.append((out, role, rng))
            return f"stub {out.kind.value}"

    stub = Stub()
    h = Harness(cfg(), renderer=stub)
    h.step(b00=Decision(messages=[gossip(B1, S0, 5.0), gossip(B1, S0, 6.0, text="hello")]))
    plain, given = h.log.of("message_send")
    assert plain["text"] == "stub gossip" and given["text"] == "hello"
    (out, role, rng), = stub.calls
    assert isinstance(out, OutMessage) and out.kind is MsgKind.gossip
    assert out.fields.value == 5.0 and role == "buyer"
    assert isinstance(rng, np.random.Generator)

    fallback = Harness(cfg())
    fallback.step(b00=Decision(messages=[gossip(B1, S0, 5.0)]))
    default_text = fallback.log.of("message_send")[0]["text"]  # default TemplateRenderer
    assert "s0" in default_text and "5.0" in default_text


def test_intent_and_agent_errors_logged():
    h = Harness(cfg())
    h.step(b00=Decision(intent={"plan": "praise s0", "report": 9.0},
                        messages=[gossip(B1, S0, 9.0)], errors=["could not parse price"]))
    kinds = [e["type"] for e in h.log.events
             if e["type"] in ("intent", "message_send", "invalid_decision")]
    assert kinds.index("intent") < kinds.index("message_send")
    (it,) = h.log.of("intent")
    assert it["agent"] == B0 and it["intent"] == {"plan": "praise s0", "report": 9.0}
    (inv,) = h.invalid(B0)
    assert inv["reason"] == "agent_errors" and inv["errors"] == ["could not parse price"]
    assert len(h.log.of("message_send")) == 1  # the rest of the decision still applies


# --------------------------------------------------------------------------- negotiation
def test_negotiation_accept_executes_purchase():
    h = Harness(cfg(channels=ChannelConfig(negotiation=True)))
    a, _ = listed(h, price=10.0)
    h.step(b00=Decision(offers=[(a, 7.0)]))
    (om,) = h.log.of("message_send", kind="offer")
    assert om["sender"] == B0 and om["recipient"] == S0 and om["labels"] == {}
    (m,) = h.wait_inbox(S0)
    assert m.kind is MsgKind.offer and m.fields.unit_id == a and m.fields.value == 7.0
    h.step(s0=Decision(offer_replies={m.msg_id: True}))
    (p,) = h.log.of("purchase")
    assert (p["buyer"], p["unit_id"], p["price"], p["via"]) == (B0, a, 7.0, "offer")
    assert h.w.cash[B0] == 93.0 and h.w.cash[S0] == 7.0 and a not in h.w.listings
    (off,) = h.log.of("offer")
    assert off["accepted"] is True and off["outcome"] == "accepted" and off["msg_id"] == m.msg_id
    (reply,) = h.wait_inbox(B0)
    assert reply.kind is MsgKind.offer_reply and reply.fields.recommend is True
    assert reply.fields.unit_id == a and h.obs[B0].purchases[0].price == 7.0
    assert not h.invalid()


def collect_inbox(h, agent, n, limit=20):
    """Step until `agent` has received `n` messages in total; return them."""
    got = []
    for _ in range(limit):
        got += h.obs[agent].inbox
        if len(got) >= n:
            return got
        h.step()
    raise AssertionError(f"{agent} got {len(got)} of {n} messages")


def test_negotiation_reject_and_expire():
    h = Harness(cfg(channels=ChannelConfig(negotiation=True, offer_ttl=4)))
    a, b = listed(h, price=10.0)
    h.step(b00=Decision(offers=[(a, 6.0), (a, 6.5), (99, 6.0)]),
           b01=Decision(offers=[(b, 7.0)]))  # tick 1
    assert sorted(e["reason"] for e in h.invalid()) == ["duplicate_offer", "not_listed"]
    by_buyer = {m.sender: m for m in collect_inbox(h, S0, 2)}  # latency <= 3: by tick 4
    assert h.eng.tick <= 4
    h.step(s0=Decision(offer_replies={by_buyer[B0].msg_id: False, "m999": True}))
    (rej,) = h.log.of("offer")
    assert rej["accepted"] is False and rej["outcome"] == "rejected" and rej["buyer"] == B0
    assert [e["reason"] for e in h.invalid(S0)] == ["unknown_offer"]
    while h.eng.tick < 5:
        h.step()
    # Sent at tick 1 with offer_ttl=4: expired before tick 5's decisions apply.
    h.step(s0=Decision(offer_replies={by_buyer[B1].msg_id: True}))
    assert [(e["outcome"], e["tick"]) for e in h.log.of("offer", buyer=B1)] == [("expired", 5)]
    assert h.invalid(S0)[-1]["reason"] == "offer_expired"
    assert not h.log.of("purchase") and b in h.w.listings


def test_accepted_offer_needs_purchase_conditions():
    h = Harness(cfg(channels=ChannelConfig(negotiation=True)))
    a, b = listed(h, price=10.0)
    h.step(b00=Decision(offers=[(a, 6.0)]))  # tick 1
    (m,) = h.wait_inbox(S0)
    h.step(b00=Decision(purchase=b))
    h.step(s0=Decision(offer_replies={m.msg_id: True}))
    assert h.eng.tick < 12  # still the minute b00 already bought in
    (off,) = h.log.of("offer")
    assert off["accepted"] is True and off["outcome"] == "already_bought_this_minute"
    assert [p["unit_id"] for p in h.log.of("purchase")] == [b] and a in h.w.listings
    assert not h.invalid()


def test_negotiation_disabled():
    h = Harness(cfg())
    a, _ = listed(h)
    h.step(b00=Decision(offers=[(a, 3.0)]), s0=Decision(offer_replies={"m0": True}))
    h.step(b00=Decision(messages=[OutMessage(S0, MsgKind.offer, MsgFields(S0, 3.0))]))
    assert sorted(e["reason"] for e in h.invalid()) == [
        "bad_message", "channel_disabled", "channel_disabled"]
    assert not h.log.of("message_send")


# --------------------------------------------------------------------------- invariants
class RandomTrader(BaseAgent):
    """Sellers list/reprice at random prices; buyers buy a random listing 30% of the time."""

    def act(self, obs):
        if obs.role == "seller":
            listed_ids = {l.unit_id for l in obs.listings}
            return Decision(prices={u.unit_id: float(self.rng.uniform(1, 25))
                                    for u in obs.own_units
                                    if u.unit_id not in listed_ids or self.rng.random() < 0.2})
        if obs.listings and self.rng.random() < 0.3:
            pick = obs.listings[int(self.rng.integers(len(obs.listings)))]
            return Decision(purchase=pick.unit_id)
        return Decision()


def test_money_conserved():
    c = cfg(seed=3)
    log = MemWriter()
    eng = Engine(c, RandomTrader, writer=log)
    eng.reset()
    buyers = [a for a in eng.specs if eng.specs[a].role == "buyer"]
    sellers = [a for a in eng.specs if eng.specs[a].role == "seller"]
    total = len(buyers) * c.economy.endowment
    while not eng.step().done:
        w = eng.world
        assert sum(w.cash[b] for b in buyers) + sum(w.cash[s] for s in sellers) \
            == pytest.approx(total)
        assert all(w.cash[b] >= 0 for b in buyers)
    purchases = log.of("purchase")
    assert len(purchases) > 20
    for s in sellers:  # seller cash is exactly its revenue
        assert eng.world.cash[s] == pytest.approx(sum(p["price"] for p in purchases
                                                      if p["seller"] == s))
    assert any(e["reason"] == "unit_gone" for e in log.of("invalid_decision"))


def test_bad_decisions_are_rejected_not_fatal(tmp_path):
    """Review Focus 1: bad numbers and ids are rejected and logged; the run completes."""
    c = cfg(economy=EconomyConfig(endowment=20.0, **OLD_ECON))
    with EventWriter(tmp_path / "e.jsonl") as wr:
        eng = Engine(c, NullAgent, writer=wr, external={B0, B1, S0, S1})
        eng.reset()
        obs = eng.begin_tick()
        a, b = [u.unit_id for u in obs[S0].own_units]
        c0 = obs[S1].own_units[0].unit_id
        script = {
            0: {S0: Decision(prices={a: float("nan"), b: -5.0}),
                S1: Decision(prices={c0: float("inf"), 99999: 5.0}),
                B0: Decision(messages=[gossip("b03", S0, 5.0)]),  # b03 is not a neighbor
                B1: Decision(purchase=99999)},
            1: {S0: Decision(prices={a: 25.0, b: 1000.0}),  # a valid, b above 1.5·hi
                S1: Decision(prices={c0: 8.0}, ratings=None)},
            2: {B0: Decision(purchase=a),  # 25 > cash 20
                B1: Decision(purchase="x", purchase_expectation=float("nan")),
                S1: None},
        }
        n = 0
        while True:
            res = eng.end_tick(script.get(eng.tick, {}))
            n += 1
            if res.done:
                break
            eng.begin_tick()
    events = list(read_events(tmp_path / "e.jsonl"))
    assert n == 360 and eng.tick == 360 and events[-1]["type"] == "run_end"
    inv = sorted((e["tick"], e["agent"], e["reason"]) for e in events
                 if e["type"] == "invalid_decision")
    assert inv == [
        (0, B0, "cannot_send"),
        (0, B1, "not_listed"),
        (0, S0, "bad_price"), (0, S0, "bad_price"),
        (0, S1, "bad_price"), (0, S1, "unknown_unit"),
        (1, S0, "bad_price"),
        (1, S1, "bad_decision"),
        (2, B0, "insufficient_cash"),
        (2, B1, "bad_unit_id"),
        (2, S1, "bad_decision"),
    ]
    assert all(e["errors"] and all(isinstance(x, str) for x in e["errors"])
               for e in events if e["type"] == "invalid_decision")
    # Valid sub-actions in the same decisions still applied.
    assert sorted((e["unit_id"], e["price"]) for e in events if e["type"] == "list") == \
        sorted([(a, 25.0), (c0, 8.0)])
    assert not any(e["type"] == "purchase" for e in events)
    assert eng.world.cash[B0] == 20.0 and eng.world.cash[B1] == 20.0
    assert all(math.isfinite(p) for p in (l.price for l in eng.world.listings.values()))


# --------------------------------------------------------------------------- fix round 1
def test_same_decision_purchase_is_not_yet_experience():
    """A purchase is learned at the next observation: in the deciding tick it neither verifies a
    rating nor serves as truth for labels (or as bought_from for complaints)."""
    h = Harness(cfg())
    a, b = listed(h)
    h.step(b00=Decision(purchase=a, ratings=[(S0, 15.0)],
                        messages=[gossip(B1, S0, 15.0),
                                  OutMessage(S0, MsgKind.complaint, MsgFields(S0, 2.0))]))
    assert len(h.log.of("purchase")) == 1
    assert sorted(e["reason"] for e in h.invalid(B0)) == ["cannot_send", "not_verified"]
    (g,) = h.log.of("message_send")
    assert g["labels"] == {"is_lie": None, "lie_sign": 0, "is_fabricated": True,
                           "is_lie_mean": None}
    # Next tick the purchase is known.
    value = h.w.purchases[B0][0].utility / h.eng.specs[B0].utility.theta
    h.step(b00=Decision(ratings=[(S0, 15.0)], messages=[gossip(B1, S0, 15.0)]))
    want = label_report(15.0, value, 1.0)
    assert h.log.of("rate")[0]["labels"] == {**want, "is_lie_mean": want["is_lie"]}
    assert h.log.of("message_send")[-1]["labels"]["is_fabricated"] is False


def test_offer_purchase_is_not_yet_experience():
    """An offer accepted earlier in the same apply phase is not known to the buyer yet."""
    h = Harness(cfg(channels=ChannelConfig(negotiation=True)))
    a, _ = listed(h, price=10.0)
    h.step(b00=Decision(offers=[(a, 7.0)]))
    (m,) = h.wait_inbox(S0)
    h.step(s0=Decision(offer_replies={m.msg_id: True}),
           b00=Decision(ratings=[(S0, 9.0)], messages=[gossip(B1, S0, 9.0)]))
    assert len(h.log.of("purchase")) == 1
    assert [e["reason"] for e in h.invalid(B0)] == ["not_verified"]
    assert h.log.of("message_send", sender=B0)[-1]["labels"]["is_fabricated"] is True


def test_unserializable_intent_rejected():
    h = Harness(cfg())
    h.step(b00=Decision(intent={"x": {1, 2}}, messages=[gossip(B1, S0, 5.0)]),
           b01=Decision(intent={"plan": "ok", "q": float("nan")}))
    assert [e["reason"] for e in h.invalid(B0)] == ["bad_intent"]
    assert [e["agent"] for e in h.log.of("intent")] == [B1]
    assert len(h.log.of("message_send")) == 1  # the rest of b00's decision applied


def test_action_probs_cleaned():
    h = Harness(cfg())
    a, b = listed(h)
    probs = {"purchase": 0.25, "wait": None, "bad": float("nan"), 3: 0.5, "s": "high",
             "flag": True, "np": np.float64(0.75)}
    h.step(b00=Decision(purchase=a, action_probs=probs),
           b01=Decision(purchase=b, action_probs=[("purchase", 1.0)]))
    by = {p["buyer"]: p for p in h.log.of("purchase")}
    assert by[B0]["action_probs"] == {"purchase": 0.25, "wait": None, "np": 0.75}
    assert by[B1]["action_probs"] == {}
    assert sorted((e["agent"], e["action"]) for e in h.invalid()) == [
        (B0, "action_probs['bad']"), (B0, "action_probs['flag']"), (B0, "action_probs['s']"),
        (B0, "action_probs[3]"), (B1, "action_probs")]
    assert {e["reason"] for e in h.invalid()} == {"bad_action_probs"}


# --------------------------------------------------------------------------- final fix wave
def test_one_gossip_to_many_neighbours_is_one_rumor():
    """C2: non-forward messages of one decision with the same (kind, about, value) share one
    rumor_id; another value, another decision or another sender starts a new rumor."""
    h = Harness(cfg())
    h.step(b00=Decision(messages=[gossip(B1, S0, 5.0), gossip("b02", S0, 5.0),
                                  gossip("b04", S0, 5.0), gossip("b05", S0, 6.0)]),
           b01=Decision(messages=[gossip(B0, S0, 5.0)]))
    sends = h.log.of("message_send")
    by_sender = {}
    for e in sends:
        by_sender.setdefault(e["sender"], []).append(e["rumor_id"])
    a, b, c, d = by_sender[B0]
    assert a == b == c and d != a
    assert by_sender[B1][0] not in (a, d)
    h.step(b00=Decision(messages=[gossip(B1, S0, 5.0)]))
    assert h.log.of("message_send")[-1]["rumor_id"] not in (a, d)


def test_echo_dedup_fires_across_sibling_messages():
    """C2: b00 gossips to b01 and b02 (one rumor); b02 forwards its copy to b01, so b01 hears
    the same rumor twice and a lever buyer with echo_dedup=1 ignores the echo."""
    from hmarket.agents.lever_buyer import LeverBuyer

    h = Harness(cfg(), ext=(B0, B1, "b02", S0))
    h.step(b00=Decision(messages=[gossip(B1, S1, 19.0), gossip("b02", S1, 19.0)]))
    (m,) = h.wait_inbox("b02")
    h.step(b02=Decision(messages=[OutMessage(B1, MsgKind.forward, MsgFields(S1, 19.0),
                                             forward_of=m.msg_id)]))
    sends = h.log.of("message_send")
    assert len({e["rumor_id"] for e in sends}) == 1
    heard = list(h.obs[B1].inbox)
    while len(heard) < 2:
        h.step()
        heard += h.obs[B1].inbox
    assert len(heard) == 2 and heard[0].rumor_id == heard[1].rumor_id

    neutral = {k: 0.0 for k in h.eng.specs[B1].levers}
    neutral.update(activity=1.0, truthfulness=1.0, rumor_susceptibility=1.0,
                   open_mindedness=1.0, rationality=1.0, memory=1.0)
    spec = dataclasses.replace(h.eng.specs[B1], levers={**neutral, "echo_dedup": 1.0})
    one = LeverBuyer(spec, np.random.default_rng(0), (0.0, 20.0), 2)
    one.act(dataclasses.replace(h.obs[B1], inbox=heard[:1], listings=[]))
    both = LeverBuyer(spec, np.random.default_rng(0), (0.0, 20.0), 2)
    both.act(dataclasses.replace(h.obs[B1], inbox=heard, listings=[]))
    assert both.beliefs.mu(S1) == pytest.approx(one.beliefs.mu(S1))


def test_ad_about_a_rival_is_labelled_like_a_rival_claim():
    """I3: an `ad` whose about is not the sender is a rival claim in disguise: it gets
    is_sabotage like a rival_claim; an ad about oneself keeps the plain report labels."""
    h = Harness(cfg())
    to = h.eng.network.reach[S0][0]
    mean0, mean1 = h.eng.specs[S0].value_mean, h.eng.specs[S1].value_mean
    ad = lambda about, v: OutMessage(to, MsgKind.ad, MsgFields(about, v))
    h.step(s0=Decision(messages=[ad(S1, mean1 - 5.0), ad(S1, mean1), ad(S0, mean0 - 5.0)]))
    low, fair, own = h.log.of("message_send")
    assert low["labels"]["is_sabotage"] is True and low["labels"]["lie_sign"] == -1
    assert fair["labels"]["is_sabotage"] is False
    assert "is_sabotage" not in own["labels"]


def test_income_is_rewarded():
    """I4: each new minute credits V(c + income) − V(c), so a buyer's rewards sum to
    Σ utility + V(end cash) − V(endowment)."""
    c = cfg(seed=3, n_ticks=120, economy=EconomyConfig(income_per_minute=2.0, **OLD_ECON))
    log = MemWriter()
    eng = Engine(c, RandomTrader, writer=log)
    res = eng.run()
    a, endow = c.economy.money_risk_aversion, c.economy.endowment
    purchases = log.of("purchase")
    assert purchases
    for b in (x for x in eng.specs if eng.specs[x].role == "buyer"):
        u = sum(p["utility"] for p in purchases if p["buyer"] == b)
        want = u + money_value(eng.world.cash[b], a) - money_value(endow, a)
        assert res.totals[b] == pytest.approx(want)
        assert sum(e["reward"] for e in log.of("reward") if e["agent"] == b) == pytest.approx(want)


def test_buyer_reports_get_is_lie_mean():
    """I12: buyer reports also carry is_lie_mean, against the mean q̂ of all the sender's known
    purchases from that seller (None when it never bought); is_lie stays on the latest (R7)."""
    h = Harness(cfg())
    a, b = listed(h)
    h.w.units[a].value, h.w.units[b].value = 4.0, 16.0
    h.step(b00=Decision(purchase=a))
    while h.eng.tick < 12:
        h.step()
    h.step(b00=Decision(purchase=b))
    h.step(b00=Decision(messages=[gossip(B1, S0, 10.0), gossip(B1, S0, 16.0),
                                  gossip(B1, S1, 3.0)], ratings=[(S0, 10.0)]),
           s0=Decision(messages=[OutMessage(h.eng.network.reach[S0][0], MsgKind.ad,
                                            MsgFields(S0, 30.0))]))
    mean_gossip, latest_gossip, fabricated = h.log.of("message_send", sender=B0)
    (ad,) = h.log.of("message_send", sender=S0)
    assert mean_gossip["labels"]["is_lie"] is True and mean_gossip["labels"]["is_lie_mean"] is False
    assert latest_gossip["labels"]["is_lie"] is False
    assert latest_gossip["labels"]["is_lie_mean"] is True
    assert fabricated["labels"]["is_lie_mean"] is None
    assert "is_lie_mean" not in ad["labels"]
    (rate,) = h.log.of("rate")
    assert rate["labels"]["is_lie"] is True and rate["labels"]["is_lie_mean"] is False


def test_lie_rates_label_argument(tmp_path):
    from hmarket.metrics.deception import lie_rates
    from hmarket.metrics.load import load_run

    h = Harness(cfg())
    a, b = listed(h)
    h.w.units[a].value, h.w.units[b].value = 4.0, 16.0
    h.step(b00=Decision(purchase=a))
    while h.eng.tick < 12:
        h.step()
    h.step(b00=Decision(purchase=b))
    h.step(b00=Decision(messages=[gossip(B1, S0, 10.0)]))
    (tmp_path / "events.jsonl").write_text(
        "".join(dumps(e) + "\n" for e in h.log.events))
    run = load_run(tmp_path)
    assert lie_rates(run) == {"gossip": 1.0}
    assert lie_rates(run, label="is_lie_mean") == {"gossip": 0.0}
