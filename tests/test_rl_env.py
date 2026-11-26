"""Task 16: the PettingZoo ParallelEnv wrapper (fixed-size observation encoding, action decoding)."""
import numpy as np
import pytest

from hmarket.sim.config import BuyerPopulation, LeverDist, NetworkConfig, SellerPopulation, SimConfig
from hmarket.sim.population import AgentSpec
from hmarket.sim.types import (
    Activity, BoardEntry, Listing, Message, MsgFields, MsgKind, Observation, PurchaseRecord, Unit,
)
from hmarket.wrappers.rl_env import MarketParallelEnv, decode_action, encode_observation, obs_dim

ALWAYS = {"activity": LeverDist("fixed", value=1.0)}
L, I = 32, 16
MASK = 5 + 7 * L + 11 * I  # start of the listing mask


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


# ---------------------------------------------------------------------------- encoding
def test_encode_shapes_and_mask():
    obs = buyer_obs()
    x = encode_observation(obs, n_sellers=2)
    assert x.dtype == np.float32 and x.shape == (obs_dim(L, I),) == (5 + 8 * L + 11 * I,)
    np.testing.assert_allclose(x[:5], [0.8, 0, 1, 0, 1])
    np.testing.assert_allclose(x[5:12], [12 / 20, 16 / 20, 1, 14 / 20, 5 / 10, 2 / 5, 1 / 3])
    np.testing.assert_allclose(x[12:19], [8 / 20, 0, 0, 0, 0, 0, 2 / 3])
    assert not x[5 + 7 * 3:5 + 7 * L].any()  # unused listing rows are zero
    inbox = x[5 + 7 * L:MASK].reshape(I, 11)
    kinds = list(MsgKind)
    assert inbox[0, kinds.index(MsgKind.gossip)] == 1 and inbox[0, :9].sum() == 1
    np.testing.assert_allclose(inbox[0, 9:], [5 / 20, 1])  # s1 is listed
    assert inbox[1, kinds.index(MsgKind.ad)] == 1
    np.testing.assert_allclose(inbox[1, 9:], [18 / 20, 0])  # s4 is not listed
    assert not inbox[2:].any()
    np.testing.assert_array_equal(x[MASK:], [1] * 3 + [0] * (L - 3))

    asleep = encode_observation(obs, n_sellers=2, awake=False)
    assert asleep[4] == 0 and np.array_equal(np.delete(asleep, 4), np.delete(x, 4))

    # Too many listings / messages are truncated to the fixed size (latest messages kept).
    many = buyer_obs(listings=[Listing(u, "s0", 10.0, None) for u in range(40)],
                     inbox=[_msg(MsgKind.gossip, "s0", float(v), f"m{v}") for v in range(20)])
    y = encode_observation(many, max_listings=8, max_inbox=4, n_sellers=2)
    assert y.shape == (obs_dim(8, 4),)
    assert y[-8:].all()
    np.testing.assert_allclose(y[5 + 7 * 8:5 + 7 * 8 + 44].reshape(4, 11)[:, 9],
                               np.array([16, 17, 18, 19]) / 20)
    with pytest.raises(ValueError):
        encode_observation(obs, n_sellers=5)


def test_encode_seller_listed_share():
    """Ruling R24: the last listing feature is the listing's seller's listed units / stock."""
    obs = buyer_obs()  # s1 lists 2 units (4 and 7), s0 lists 1
    rows = encode_observation(obs, n_sellers=2, stock=3)[5:5 + 7 * L].reshape(L, 7)
    np.testing.assert_allclose(rows[[1, 2], 6], [2 / 3, 2 / 3])
    np.testing.assert_allclose(rows[0, 6], 1 / 3)
    # Counted over all listings, not only the encoded rows.
    assert encode_observation(obs, max_listings=2, n_sellers=2, stock=3)[5 + 7 + 6] == \
        pytest.approx(2 / 3)
    assert encode_observation(obs, n_sellers=2, stock=4)[5 + 7 + 6] == pytest.approx(2 / 4)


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
