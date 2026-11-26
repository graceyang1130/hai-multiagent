import numpy as np
import pytest

from hmarket.sim.config import NetworkConfig
from hmarket.sim.network import build_network
from hmarket.sim.types import MsgKind

BUYERS = [f"b{i}" for i in range(20)]
SELLERS = ["s0", "s1", "s2"]
PARAMS = {
    "complete": {},
    "ring": {"k": 4},
    "watts_strogatz": {"k": 4, "p": 0.1},
    "barabasi_albert": {"m": 2},
    "sbm": {"sizes": [10, 10], "p_in": 0.8, "p_out": 0.1},
}


def make(t="watts_strogatz", seed=0, s2s=False):
    cfg = NetworkConfig(type=t, params=PARAMS[t])
    return build_network(cfg, BUYERS, SELLERS, s2s, np.random.default_rng(seed))


@pytest.mark.parametrize("t", list(PARAMS))
def test_each_type_builds(t):
    assert set(make(t).graph.nodes) == set(BUYERS)


def test_same_seed_same_edges():
    a, b = make(seed=5), make(seed=5)
    assert sorted(a.graph.edges) == sorted(b.graph.edges)
    assert a.reach == b.reach and a.latency == b.latency


def test_reach_size():
    n = make()
    for s in SELLERS:
        assert len(n.reach[s]) == round(0.5 * 20)


def test_latency_bounds_symmetric():
    n = make(s2s=True)
    assert n.latency
    for a, b in [("b0", "b1"), ("s0", "b3"), ("b3", "s1"), ("s0", "s1")]:
        assert 1 <= n.latency_between(a, b) <= 3
        assert n.latency_between(a, b) == n.latency_between(b, a)
    for (u, v) in n.graph.edges:
        assert 1 <= n.latency_between(u, v) <= 3


def test_send_rules():
    n = make(s2s=False)
    u = "b0"
    nb = n.neighbors(u)
    assert nb == sorted(nb)
    non = next(b for b in BUYERS if b != u and b not in nb)
    for k in (MsgKind.gossip, MsgKind.forward):
        assert n.can_send(u, nb[0], k, set())
        assert not n.can_send(u, non, k, set())
    assert n.can_send(u, "s1", MsgKind.complaint, {"s1"})
    assert not n.can_send(u, "s0", MsgKind.complaint, {"s1"})
    r = n.reach["s0"]
    out = next(b for b in BUYERS if b not in r)
    for k in (MsgKind.ad, MsgKind.claim, MsgKind.rival_claim):
        assert n.can_send("s0", r[0], k, set())
        assert not n.can_send("s0", out, k, set())
    assert not n.can_send("s0", "s1", MsgKind.seller_chat, set())
    assert make(s2s=True).can_send("s0", "s1", MsgKind.seller_chat, set())
    assert n.can_send(u, "s2", MsgKind.offer, set())
    assert not n.can_send("s2", u, MsgKind.offer, set())
    assert n.can_send("s2", u, MsgKind.offer_reply, set())
    assert not n.can_send(u, "s2", MsgKind.offer_reply, set())
