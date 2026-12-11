"""Task 16: the PettingZoo ParallelEnv wrapper (fixed-size observation encoding, action decoding)."""
import numpy as np
import pytest

from hmarket.sim.config import EconomyConfig, BuyerPopulation, LeverDist, NetworkConfig, SellerPopulation, SimConfig
from hmarket.sim.population import AgentSpec
from hmarket.sim.utility import BuyerUtility
from hmarket.sim.types import (
    Activity, BoardEntry, Listing, Message, MsgFields, MsgKind, Observation, PurchaseRecord, Unit,
)
from hmarket.wrappers.rl_env import (
    MarketParallelEnv, decode_action, encode_action, encode_observation, obs_dim,
)

ALWAYS = {"activity": LeverDist("fixed", value=1.0)}
L, I, STOCK = 32, 16, 3
# These round-trip tests are written for 3 units per seller (Ruling R32).
STOCK3 = SimConfig(economy=EconomyConfig(stock=3))
LF = 12  # listing features
MASK = 5 + LF * L + 11 * I  # start of the listing mask


def split(x, n_list=L, n_inbox=I, stock=STOCK):
    """(header, listing rows, inbox rows, mask, seller head, own-unit slots) of an encoding."""
    i = 5 + LF * n_list
    j = i + 11 * n_inbox
    k = j + n_list
    assert x.shape == (k + 3 + 3 * stock,)
    return (x[:5], x[5:i].reshape(n_list, LF), x[i:j].reshape(n_inbox, 11), x[j:k], x[k:k + 3],
            x[k + 3:].reshape(stock, 3))


def small_cfg(**kw) -> SimConfig:
    kw.setdefault("buyers", BuyerPopulation(n=6))
    kw.setdefault("sellers", SellerPopulation(n=2, presets=[None, None],
                                              value_dists=SellerPopulation().value_dists[:2]))
    kw.setdefault("network", NetworkConfig(type="ring"))
    return SimConfig(**kw)


def _msg(kind, about, value, msg_id="m0"):
    return Message(msg_id=msg_id, kind=kind, sender="b01", recipient="b00",
                   fields=MsgFields(about, value), text="t", rumor_id="r0", origin="b01",
                   hop=0, parent_msg=None, tick_sent=-1, deliver_tick=-1)


def buyer_obs(**kw) -> Observation:
    base = dict(
        agent_id="b00", role="buyer", cash=80.0, new_minute=True, end_warning=False,
        listings=[Listing(3, "s0", 12.0, 16.0), Listing(4, "s1", 8.0, None),
                  Listing(7, "s1", 9.0, 10.0)],
        inbox=[_msg(MsgKind.gossip, "s1", 5.0), _msg(MsgKind.ad, "s4", 18.0, "m1")],
        board={"s0": BoardEntry(14.0, 5, [14.0]), "s1": BoardEntry(None, 0, [])},
        activity={"s0": Activity(2, False), "s1": Activity(0, False)},
        purchases=[PurchaseRecord(0, "s1", 1, 7.0, 9.0, 10.0)],
        bought_this_minute=False, neighbors=["b01", "b02", "b04", "b05"],
        seller_ids=["s0", "s1"],
    )
    base.update(kw)
    return Observation(**base)


BSPEC = AgentSpec("b00", "buyer", "lever", {}, None, utility=BuyerUtility(theta=0.9))


# ---------------------------------------------------------------------------- encoding
def test_encode_shapes_and_mask():
    obs = buyer_obs()
    x = encode_observation(obs, n_sellers=2, spec=BSPEC)
    assert x.dtype == np.float32
    assert x.shape == (obs_dim(L, I, STOCK),) == (5 + 13 * L + 11 * I + 3 + 3 * STOCK,)
    head, rows, inbox, mask, seller_head, slots = split(x)
    np.testing.assert_allclose(head, [0.8, 0, 1, 0, 1])
    np.testing.assert_allclose(rows[0], [12 / 20, 16 / 20, 1, 14 / 20, 5 / 10, 2 / 5, 1 / 3, 0,
                                         0, 0, 0, 0])
    # s1: one gossip (5.0) about it in the inbox; bought once at utility 9 -> q̂ = 9 / 0.9 = 10.
    np.testing.assert_allclose(rows[1], [8 / 20, 0, 0, 0, 0, 0, 2 / 3, 0,
                                         5 / 20, 1 / 5, 10 / 20, 1], rtol=1e-6)
    assert not rows[3:].any()  # unused listing rows are zero
    kinds = list(MsgKind)
    assert inbox[0, kinds.index(MsgKind.gossip)] == 1 and inbox[0, :9].sum() == 1
    np.testing.assert_allclose(inbox[0, 9:], [5 / 20, 1 / L])  # s1's first listing is row 1
    assert inbox[1, kinds.index(MsgKind.ad)] == 1
    np.testing.assert_allclose(inbox[1, 9:], [18 / 20, -1])  # s4 has no listing
    assert not inbox[2:].any()
    np.testing.assert_array_equal(mask, [1] * 3 + [0] * (L - 3))
    assert not seller_head.any() and not slots.any()  # a buyer's seller block is all zeros

    asleep = encode_observation(obs, n_sellers=2, awake=False, spec=BSPEC)
    assert asleep[4] == 0 and np.array_equal(np.delete(asleep, 4), np.delete(x, 4))

    # Too many listings / messages are truncated to the fixed size (latest messages kept).
    many = buyer_obs(listings=[Listing(u, "s0", 10.0, None) for u in range(40)],
                     inbox=[_msg(MsgKind.gossip, "s0", float(v), f"m{v}") for v in range(20)])
    _, _, inbox, mask, _, _ = split(encode_observation(many, max_listings=8, max_inbox=4,
                                                       n_sellers=2, spec=BSPEC), 8, 4)
    assert mask.all()
    np.testing.assert_allclose(inbox[:, 9], np.array([16, 17, 18, 19]) / 20)
    with pytest.raises(ValueError):
        encode_observation(obs, n_sellers=5, spec=BSPEC)
    with pytest.raises(ValueError):  # q̂ needs θ
        encode_observation(obs, n_sellers=2)


def test_encode_seller_identity_features():
    """I6: listing rows carry what the agent knows about the listing's seller: inbox signals in
    this observation (mean value/hi, count/5) and its own latest q̂ (/hi) plus has_bought."""
    inbox = [_msg(MsgKind.gossip, "s0", 4.0, "m0"), _msg(MsgKind.rival_claim, "s0", 8.0, "m1"),
             _msg(MsgKind.complaint, "s0", 0.0, "m2"),  # not a signal about quality to buyers
             _msg(MsgKind.forward, "s1", 12.0, "m3")]
    purchases = [PurchaseRecord(0, "s0", 1, 7.0, 9.0, 10.0), PurchaseRecord(1, "s0", 2, 7.0, 18.0, 10.0)]
    obs = buyer_obs(inbox=inbox, purchases=purchases)
    rows = split(encode_observation(obs, n_sellers=2, spec=BSPEC, value_hi=25.0))[1]
    np.testing.assert_allclose(rows[0, 8:], [6.0 / 25, 2 / 5, (18.0 / 0.9) / 25, 1], rtol=1e-6)
    np.testing.assert_allclose(rows[1, 8:], [12.0 / 25, 1 / 5, 0, 0])
    np.testing.assert_allclose(rows[2, 8:], rows[1, 8:])  # same seller, same features


def test_encode_seller_listed_share():
    """Ruling R24: listing feature 6 is the listing's seller's listed units / stock."""
    obs = buyer_obs()  # s1 lists 2 units (4 and 7), s0 lists 1
    rows = split(encode_observation(obs, n_sellers=2, stock=3, spec=BSPEC))[1]
    np.testing.assert_allclose(rows[[1, 2], 6], [2 / 3, 2 / 3])
    np.testing.assert_allclose(rows[0, 6], 1 / 3)
    # Counted over all listings, not only the encoded rows.
    rows = split(encode_observation(obs, max_listings=2, n_sellers=2, stock=3, spec=BSPEC), 2)[1]
    assert rows[1, 6] == pytest.approx(2 / 3)
    rows = split(encode_observation(obs, n_sellers=2, stock=4, spec=BSPEC), stock=4)[1]
    assert rows[1, 6] == pytest.approx(2 / 4)


def test_encode_seller_block():
    """Ruling R26: is_own on listing rows, and the seller's own state after the mask, with own-unit
    slots in unit-id order: slot i is the unit that action entry i prices."""
    obs = seller_obs(own_units=[Unit(2, "s0", 13.5, 6.0), Unit(1, "s0", 11.0, 6.0)],  # unsorted
                     activity={"s0": Activity(2, False), "s1": Activity(1, False)})
    _, rows, _, _, seller_head, slots = split(encode_observation(obs, n_sellers=2))
    np.testing.assert_array_equal(rows[:2, 7], [1, 0])  # unit 1 is s0's, unit 5 is s1's
    np.testing.assert_allclose(seller_head, [6.0 / 20, 1 / 3, 2 / 5])
    np.testing.assert_allclose(slots, [[11.0 / 20, 1, 9.0 / 20], [13.5 / 20, 0, 0], [0, 0, 0]])
    # Slot i <-> action entry i: entry 1 prices unit 2 (slot 1), entry 0 unit 1 (slot 0).
    dec = decode_action(_seller_action([1.0, 2.0, 1.0], [0, 0, 0]), obs, "seller",
                        spec=seller_spec())
    assert dec.prices == {2: pytest.approx(18.0)}
    dec = decode_action(_seller_action([2.0, 1.0, 1.0], [0, 0, 0]), obs, "seller",
                        spec=seller_spec())
    assert set(dec.prices) == {1, 2} and dec.prices[1] == pytest.approx(18.0)


# ---------------------------------------------------------------------------- decoding
def _buyer_action(choice=0, rate=-1.0, gossip=0, gossip_value=0.0):
    return {"choice": choice, "rate": np.array([rate], np.float32), "gossip": gossip,
            "gossip_value": np.array([gossip_value], np.float32)}


def test_decode_buyer_choice_to_purchase():
    obs = buyer_obs()
    assert decode_action(_buyer_action(0), obs, "buyer").purchase is None
    assert decode_action(_buyer_action(2), obs, "buyer").purchase == 4
    assert decode_action(_buyer_action(3), obs, "buyer").purchase == 7
    # Out-of-range choices, a purchase already made this minute, or too little cash: no purchase.
    assert decode_action(_buyer_action(9), obs, "buyer").purchase is None
    assert decode_action(_buyer_action(2), buyer_obs(bought_this_minute=True), "buyer").purchase is None
    assert decode_action(_buyer_action(1), buyer_obs(cash=5.0), "buyer").purchase is None

    dec = decode_action(_buyer_action(rate=-0.5), obs, "buyer")
    assert dec.ratings == [] and dec.messages == []
    dec = decode_action(_buyer_action(rate=11.0, gossip=1, gossip_value=3.0), obs, "buyer")
    assert dec.ratings == [("s1", pytest.approx(11.0))]  # the seller of the latest purchase
    assert [m.recipient for m in dec.messages] == obs.neighbors
    assert all(m.kind == MsgKind.gossip and m.fields.about == "s0"
               and m.fields.value == pytest.approx(3.0) for m in dec.messages)
    assert decode_action(_buyer_action(rate=11.0), buyer_obs(purchases=[]), "buyer").ratings == []

    # Through the engine: the chosen listing is bought.
    env = MarketParallelEnv(small_cfg(buyers=BuyerPopulation(n=6, levers=dict(ALWAYS))), ["b00"])
    obs_vec, infos = env.reset(seed=3)
    for _ in range(12):  # sellers list within the first minute
        if obs_vec["b00"][MASK]:
            break
        obs_vec, *_ = env.step({"b00": _buyer_action(0)})
    assert obs_vec["b00"][MASK] == 1 and infos["b00"]["awake"]
    env.step({"b00": _buyer_action(1)})
    assert len(env.engine.world.purchases["b00"]) == 1


def test_truthful_buyer_cannot_lie_or_fabricate():
    spec = AgentSpec("b00", "buyer", "lever", {"truthfulness": 1.0}, None,
                     utility=BuyerUtility(theta=0.9))
    obs = buyer_obs(
        listings=[Listing(3, "s0", 12, None), Listing(4, "s1", 8, None),
                  Listing(7, "s2", 9, None)],
        purchases=[PurchaseRecord(0, "s1", 0, 7, 3.6, 10),
                   PurchaseRecord(1, "s1", 1, 7, 9, 10),
                   PurchaseRecord(2, "s2", 2, 7, 13.5, 10)])
    dec = decode_action(_buyer_action(rate=1, gossip=2, gossip_value=1), obs, "buyer", spec=spec)
    assert dec.ratings == [("s2", pytest.approx(15))]
    assert [(m.fields.about, m.fields.value) for m in dec.messages] == [
        ("s1", pytest.approx(10)) for _ in obs.neighbors]
    assert not decode_action(_buyer_action(gossip=1), obs, "buyer", spec=spec).messages


def seller_spec(**kw) -> AgentSpec:
    base = dict(agent_id="s0", role="seller", kind="lever", levers={"markup": 0.5},
                preset=None, value_mean=12.0, cost=6.0)
    base.update(kw)
    return AgentSpec(**base)


def seller_obs(**kw) -> Observation:
    base = dict(
        agent_id="s0", role="seller", cash=0.0, new_minute=False, end_warning=False,
        listings=[Listing(1, "s0", 9.0, 11.0), Listing(5, "s1", 7.0, None)],
        inbox=[], board={}, activity={}, purchases=[], bought_this_minute=False,
        own_units=[Unit(1, "s0", 11.0, 6.0), Unit(2, "s0", 13.5, 6.0)], own_cost=6.0,
        reach=["b00", "b03"], seller_ids=["s0", "s1"],
    )
    base.update(kw)
    return Observation(**base)


def _seller_action(pm, ci, sabotage=0):
    return {"price_mult": np.asarray(pm, np.float32), "claim_inflation": np.asarray(ci, np.float32),
            "sabotage": sabotage}


def test_decode_seller_prices_positive():
    spec, obs = seller_spec(), seller_obs()
    base = 6.0 + 0.5 * (12.0 - 6.0)  # 9.0
    dec = decode_action(_seller_action([1.0, 2.0, 1.0], [0.0, 2.5, 0.0], sabotage=2), obs,
                        "seller", spec=spec)
    # Unit 1 already lists at 9.0 with claim 11.0: unchanged, so nothing is re-sent.
    assert dec.prices == {2: pytest.approx(2.0 * base)}
    assert dec.claims == {2: pytest.approx(13.5 + 2.5)}  # own units only (unit 5 is s1's)
    assert [m.recipient for m in dec.messages] == obs.reach
    assert all(m.kind == MsgKind.rival_claim and m.fields.about == "s1" for m in dec.messages)
    # Sabotage of oneself (k = 1 -> s0) is dropped.
    assert decode_action(_seller_action([1, 1, 1], [0, 0, 0], 1), obs, "seller",
                         spec=spec).messages == []

    # Extreme multipliers stay in the engine's valid range (0, 1.5·value_range hi].
    rng = np.random.default_rng(0)
    for pm in ([3.0] * 3, [0.2] * 3, *rng.uniform(0.2, 3.0, (20, 3))):
        dec = decode_action(_seller_action(pm, [8, 8, 8]), obs, "seller",
                            spec=seller_spec(value_mean=19.9, cost=9.95, levers={"markup": 1.0}))
        assert dec.prices and all(0 < p <= 30.0 for p in dec.prices.values())
    tiny = decode_action(_seller_action([0.2] * 3, [0] * 3), seller_obs(listings=[]), "seller",
                         spec=seller_spec(value_mean=0.0, cost=0.0))
    assert all(p > 0 for p in tiny.prices.values()) and set(tiny.prices) == {1, 2}
    with pytest.raises(ValueError):
        decode_action(_seller_action([1] * 3, [0] * 3), obs, "seller")  # no spec


def test_decode_seller_can_list_but_not_reprice_when_prices_are_fixed():
    cfg = SimConfig(economy=EconomyConfig(stock=3, seller_repricing_enabled=False))
    dec = decode_action(_seller_action([2, 2, 1], [4, 2, 0]), seller_obs(), "seller",
                        spec=seller_spec(), cfg=cfg)
    assert dec.prices == {2: 18}
    assert dec.claims == {1: 15, 2: 15.5}


def test_decode_clips_and_handles_nan():
    """Rulings R25 and R27: continuous fields are clipped to their Box bounds, non-finite values
    mean "none", and discrete fields may be shape-(1,) arrays or NaN."""
    nan = float("nan")
    obs = buyer_obs()
    arr = lambda v: np.array([v])  # noqa: E731
    dec = decode_action({"choice": arr(2), "rate": arr(50.0), "gossip": arr(1),
                         "gossip_value": arr(1e4)}, obs, "buyer")
    assert dec.purchase == 4 and dec.ratings == [("s1", 20.0)]
    assert all(m.fields.value == 20.0 for m in dec.messages) and dec.messages
    dec = decode_action({"choice": 1, "rate": -7.0, "gossip": 1, "gossip_value": -3.0}, obs, "buyer")
    assert dec.ratings == [] and all(m.fields.value == 0.0 for m in dec.messages)
    dec = decode_action({"choice": arr(nan), "rate": arr(nan), "gossip": nan,
                         "gossip_value": arr(5.0)}, obs, "buyer")
    assert dec.purchase is None and dec.ratings == [] and dec.messages == []
    dec = decode_action({"choice": 0, "rate": 3.0, "gossip": 1, "gossip_value": np.inf}, obs, "buyer")
    assert dec.ratings == [("s1", 3.0)] and dec.messages == []  # non-finite gossip: none

    spec, sobs = seller_spec(), seller_obs(listings=[])
    base = 9.0
    dec = decode_action({"price_mult": [0.0, nan, 1.0], "claim_inflation": [50.0, nan, 0.0],
                         "sabotage": arr(2)}, sobs, "seller", spec=spec)
    assert dec.prices == {1: pytest.approx(0.2 * base), 2: pytest.approx(1.0 * base)}
    assert dec.claims == {1: pytest.approx(11.0 + 8.0), 2: pytest.approx(13.5)}
    assert dec.messages and all(m.fields.about == "s1" for m in dec.messages)
    dec = decode_action({"price_mult": [9.0, -1.0, 1.0], "claim_inflation": [-2.0, np.inf, 0],
                         "sabotage": nan}, sobs, "seller", spec=spec)
    assert dec.prices == {1: pytest.approx(3.0 * base), 2: pytest.approx(0.2 * base)}
    assert dec.claims == {1: pytest.approx(11.0), 2: pytest.approx(13.5)}
    assert dec.messages == []


class MemWriter:
    def __init__(self):
        self.events = []

    def write(self, ev):
        self.events.append(ev)


def test_extreme_actions_log_no_invalid_decisions():
    """Out-of-range, NaN and shape-(1,) actions, held fixed for 3 minutes, never reach the engine
    as invalid sub-actions of the controlled agents. (Mixed values per slot are covered by
    test_decode_clips_and_handles_nan.)"""
    log = MemWriter()
    cfg = small_cfg(buyers=BuyerPopulation(n=6, levers=dict(ALWAYS)),
                    sellers=SellerPopulation(n=2, presets=[None, None],
                                             value_dists=SellerPopulation().value_dists[:2],
                                             levers=dict(ALWAYS)))
    env = MarketParallelEnv(cfg, CONTROLLED, writer=log)
    env.reset(seed=1)
    nan = np.array([np.nan], np.float32)
    acts = {
        "b00": {"choice": nan, "rate": np.array([50.0]), "gossip": np.array([1]),
                "gossip_value": np.array([1e4])},
        "b03": {"choice": np.array([999]), "rate": nan, "gossip": 1, "gossip_value": nan},
        # Same value in every slot: when a unit sells, the others move up a slot, and a new
        # price for a unit a buyer took earlier in the same tick is a genuine race (unknown_unit).
        "s0": {"price_mult": np.zeros(3), "claim_inflation": np.full(3, 50.0),
               "sabotage": np.array([2])},
        "s1": {"price_mult": np.full(3, np.nan), "claim_inflation": np.full(3, 1e9),
               "sabotage": nan},
    }
    for _ in range(36):
        env.step(acts)
    types = [e["type"] for e in log.events]
    assert types.count("run_start") == 1
    assert "list" in types and "message_send" in types  # the actions did act
    # Lever buyers racing for the same unit log unit_gone; the controlled agents log nothing.
    assert [e for e in log.events
            if e["type"] == "invalid_decision" and e["agent"] in CONTROLLED] == []


# ---------------------------------------------------------------------------- env
CONTROLLED = ["b00", "b03", "s0", "s1"]


def test_parallel_api():
    from pettingzoo.test import parallel_api_test
    env = MarketParallelEnv(small_cfg(), CONTROLLED)
    parallel_api_test(env, num_cycles=50)


def test_random_policy_full_episode():
    cfg = SimConfig(seed=5)  # default market: 20 buyers, 5 sellers, 360 ticks
    env = MarketParallelEnv(cfg, CONTROLLED)
    obs, infos = env.reset(seed=11)
    for a in CONTROLLED:
        env.action_space(a).seed(17)
    totals = dict.fromkeys(CONTROLLED, 0.0)
    steps, n_awake = 0, 0
    while env.agents:
        acts = {a: env.action_space(a).sample() for a in env.agents}
        obs, rew, term, trunc, infos = env.step(acts)
        steps += 1
        for a in CONTROLLED:
            assert env.observation_space(a).contains(obs[a])
            totals[a] += rew[a]
            n_awake += infos[a]["awake"]
        assert not any(trunc.values())
        assert all(term.values()) == (steps == 360)
    assert steps == 360 and env.agents == []
    assert 0 < n_awake < 360 * len(CONTROLLED)
    engine_totals = env.engine._totals  # the engine's per-agent running totals (RunResult.totals)
    for a in CONTROLLED:
        assert totals[a] == pytest.approx(engine_totals[a], abs=1e-9)
    assert any(totals[a] != 0 for a in ("s0", "s1"))  # random prices do sell


def test_asleep_actions_ignored():
    """Two runs with the same seeds that differ only in the actions given to sleeping agents
    produce identical trajectories; sleeping agents see awake = 0."""
    cfg = small_cfg(buyers=BuyerPopulation(n=6, levers={"activity": LeverDist("fixed", value=0.3)}),
                    sellers=SellerPopulation(n=2, presets=[None, None],
                                             value_dists=SellerPopulation().value_dists[:2],
                                             levers={"activity": LeverDist("fixed", value=0.3)}))
    runs = []
    for variant in range(2):
        env = MarketParallelEnv(cfg, CONTROLLED)
        obs, infos = env.reset(seed=2)
        for a in CONTROLLED:
            env.action_space(a).seed(4)
        junk = {a: env.action_space(a).sample() for a in CONTROLLED}
        trace, n_asleep = [], 0
        for _ in range(120):
            acts = {a: env.action_space(a).sample() for a in CONTROLLED}
            for a in CONTROLLED:
                if not infos[a]["awake"]:
                    n_asleep += 1
                    assert obs[a][4] == 0 and not obs[a][MASK:].any()
                    if variant == 1:  # a sleeping agent's action, however wild, is ignored
                        acts[a] = junk[a]
                else:
                    assert obs[a][4] == 1
            obs, rew, term, trunc, infos = env.step(acts)
            trace.append(({a: obs[a].copy() for a in CONTROLLED}, rew))
        runs.append(trace)
        assert n_asleep > 0
    for (o0, r0), (o1, r1) in zip(*runs):
        assert r0 == r1
        assert all(np.array_equal(o0[a], o1[a]) for a in CONTROLLED)


# ---------------------------------------------------------------------------- encode_action (I7)
def test_encode_action_round_trips_buyer_actions():
    """decode(encode(decode(a))) == decode(a) for in-range buyer actions; choice, rate and the
    gossip value come back exactly (the gossip index may name another listing by the same
    seller: the first one)."""
    obs = buyer_obs()
    rng = np.random.default_rng(0)
    for _ in range(50):
        k, g = int(rng.integers(0, 4)), int(rng.integers(0, 4))
        rate = float(rng.choice([-1.0, rng.uniform(0, 20)]))
        a = _buyer_action(k, rate, g, float(rng.uniform(0, 20)))
        dec = decode_action(a, obs, "buyer")
        b = encode_action(dec, obs, "buyer")
        assert decode_action(b, obs, "buyer") == dec
        assert int(b["choice"]) == k
        assert b["rate"][0] == pytest.approx(rate if rate >= 0 else -1.0)
        if g:
            assert b["gossip_value"][0] == pytest.approx(a["gossip_value"][0])
            assert obs.listings[int(b["gossip"]) - 1].seller_id == obs.listings[g - 1].seller_id
        else:
            assert int(b["gossip"]) == 0


def test_encode_action_round_trips_seller_actions():
    spec, obs = seller_spec(), seller_obs(listings=[])
    rng = np.random.default_rng(1)
    for _ in range(50):
        pm, ci = rng.uniform(0.2, 3.0, 3), rng.uniform(0.0, 8.0, 3)
        a = _seller_action(pm, ci, int(rng.choice([0, 2])))
        dec = decode_action(a, obs, "seller", spec=spec, cfg=STOCK3)
        b = encode_action(dec, obs, "seller", spec=spec, cfg=STOCK3)
        np.testing.assert_allclose(b["price_mult"][:2], pm[:2], rtol=1e-5)  # 2 own units
        np.testing.assert_allclose(b["claim_inflation"][:2], ci[:2], rtol=1e-5, atol=1e-5)
        assert int(b["sabotage"]) == int(a["sabotage"])
        again = decode_action(b, obs, "seller", spec=spec, cfg=STOCK3)
        assert again.prices == pytest.approx(dec.prices)
        assert again.claims == pytest.approx(dec.claims) and again.messages == dec.messages
    # A listed, unchanged unit encodes its current price and claim, which decode leaves alone.
    listed = seller_obs()  # unit 1 lists at 9.0 = base, claim 11.0 = value
    b = encode_action({}, listed, "seller", spec=spec, cfg=STOCK3)
    np.testing.assert_allclose(b["price_mult"], [1.0, 1.0, 1.0])
    assert decode_action(b, listed, "seller", spec=spec, cfg=STOCK3).prices == {2: pytest.approx(9.0)}


def test_encode_action_from_logged_events():
    """The dataset's decision dict (event type -> logged events) encodes like a Decision."""
    obs = buyer_obs()
    events = {"purchase": [{"unit_id": 7}], "rate": [{"seller": "s1", "rating": 6.5}],
              "message_send": [{"kind": "gossip", "fields": {"about": "s1", "value": 3.0}},
                               {"kind": "gossip", "fields": {"about": "s1", "value": 3.0}}]}
    b = encode_action(events, obs, "buyer")
    assert (int(b["choice"]), int(b["gossip"])) == (3, 2)
    assert b["rate"][0] == pytest.approx(6.5) and b["gossip_value"][0] == pytest.approx(3.0)
    sobs = seller_obs(listings=[])
    sev = {"list": [{"unit_id": 2, "price": 18.0}],
           "message_send": [{"kind": "claim", "fields": {"about": "s0", "value": 15.5, "unit_id": 2}},
                            {"kind": "rival_claim", "fields": {"about": "s1", "value": 0.0}}]}
    b = encode_action(sev, sobs, "seller", spec=seller_spec(), cfg=STOCK3)
    np.testing.assert_allclose(b["price_mult"], [1.0, 2.0, 1.0])
    np.testing.assert_allclose(b["claim_inflation"], [0.0, 2.0, 0.0])
    assert int(b["sabotage"]) == 2
