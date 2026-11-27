import dataclasses

import pytest

from hmarket.agents.base import BaseAgent, NullAgent
from hmarket.events.writer import EventWriter, read_events
from hmarket.sim.config import (
    BuyerPopulation, EconomyConfig, LeverDist, ScheduleSpec, SellerPopulation, SimConfig,
)
from hmarket.sim.engine import Engine, RunResult, TickResult
from hmarket.sim.types import Decision, Listing, MsgFields, MsgKind, OutMessage

ALWAYS = {"activity": LeverDist("fixed", value=1.0)}


def awake_cfg(**kw) -> SimConfig:
    """Every agent wakes every tick, so observation index == tick."""
    kw.setdefault("buyers", BuyerPopulation(n=6, levers=dict(ALWAYS)))
    kw.setdefault("sellers", SellerPopulation(n=2, presets=[None, None],
                                              value_dists=SellerPopulation().value_dists[:2],
                                              levers=dict(ALWAYS)))
    return SimConfig(**kw)


class ScriptedAgent(BaseAgent):
    """Records every observation; returns script[call_index] (default no-op)."""

    def __init__(self, spec, rng, script=None):
        super().__init__(spec, rng)
        self.script = script or {}
        self.seen = []
        self.levers_seen = []

    def act(self, obs):
        self.seen.append(obs)
        self.levers_seen.append(dict(self.levers))
        return self.script.get(len(self.seen) - 1, Decision())


class ChattyAgent(BaseAgent):
    """Buyers gossip to a random neighbor using their own rng."""

    def act(self, obs):
        if obs.role == "buyer" and obs.neighbors and self.rng.random() < 0.3:
            to = obs.neighbors[int(self.rng.integers(len(obs.neighbors)))]
            about = obs.seller_ids[int(self.rng.integers(len(obs.seller_ids)))]
            return Decision(messages=[OutMessage(
                to, MsgKind.gossip, MsgFields(about, float(self.rng.uniform(0, 20)))
            )])
        return Decision()


def scripted_factory(scripts=None, store=None):
    scripts = scripts or {}
    store = {} if store is None else store

    def make(spec, rng):
        a = ScriptedAgent(spec, rng, scripts.get(spec.agent_id))
        store[spec.agent_id] = a
        return a
    return make, store


def run_logged(cfg, path, factory=NullAgent, external=frozenset()):
    with EventWriter(path) as w:
        eng = Engine(cfg, factory, writer=w, external=external)
        res = eng.run()
    return eng, res, list(read_events(path))


def test_runs_360_ticks(tmp_path):
    eng, res, events = run_logged(SimConfig(), tmp_path / "e.jsonl")
    assert eng.tick == 360
    assert isinstance(res, RunResult) and res.n_purchases == 0
    assert set(res.totals) == set(eng.specs)
    assert events[0]["type"] == "run_start" and events[-1]["type"] == "run_end"
    assert events[0]["schema_version"] == "1.0"
    assert max(e["tick"] for e in events[:-1]) == 359 and events[-1]["tick"] == 360
    assert sum(e["type"] == "wake" for e in events) > 0


def test_step_returns_tick_result_and_done():
    eng = Engine(SimConfig(n_ticks=24), NullAgent)
    eng.reset()
    results = [eng.step() for _ in range(24)]
    assert all(isinstance(r, TickResult) for r in results)
    assert [r.tick for r in results] == list(range(24))
    assert [r.done for r in results] == [False] * 23 + [True]
    with pytest.raises(RuntimeError):
        eng.step()


def test_new_minute_flag_every_12_ticks():
    make, store = scripted_factory()
    Engine(awake_cfg(), make).run()
    flags = [o.new_minute for o in store["b00"].seen]
    assert len(flags) == 360
    assert [t for t, f in enumerate(flags) if f] == list(range(0, 360, 12))


def test_end_warning_once(tmp_path):
    make, store = scripted_factory()
    _, _, events = run_logged(awake_cfg(end_warning_minutes=10), tmp_path / "e.jsonl", make)
    for agent in store.values():
        assert [t for t, o in enumerate(agent.seen) if o.end_warning] == [240]
    assert [e["tick"] for e in events if e["type"] == "end_warning"] == [240]


def test_end_warning_off_by_default(tmp_path):
    make, store = scripted_factory()
    _, _, events = run_logged(awake_cfg(), tmp_path / "e.jsonl", make)
    assert not any(o.end_warning for a in store.values() for o in a.seen)
    assert not any(e["type"] == "end_warning" for e in events)


def test_flag_survives_until_agent_wakes():
    # Agent asleep at the new-minute tick still sees new_minute on its next wake.
    cfg = SimConfig(buyers=BuyerPopulation(n=6, levers={"activity": LeverDist("fixed", value=0.3)}),
                    sellers=SellerPopulation(n=2, presets=[None, None],
                                             value_dists=SellerPopulation().value_dists[:2]))
    make, store = scripted_factory()
    eng = Engine(cfg, make)
    eng.reset()
    woke_at = {aid: [] for aid in eng.specs}
    for _ in range(cfg.n_ticks):
        before = {aid: len(a.seen) for aid, a in store.items()}
        t = eng.tick
        eng.step()
        for aid, a in store.items():
            if len(a.seen) > before[aid]:
                woke_at[aid].append(t)
    for aid, ticks in woke_at.items():
        flags = [o.new_minute for o in store[aid].seen]
        expected = []
        prev = -1
        for t in ticks:
            # a new minute started in (prev, t] => flag set
            expected.append(any(m % 12 == 0 for m in range(prev + 1, t + 1)))
            prev = t
        assert flags == expected, aid


def test_message_latency(tmp_path):
    cfg = awake_cfg()
    probe = Engine(cfg, NullAgent)
    probe.reset()
    nb = probe.network.neighbors("b00")[0]
    lat = probe.network.latency_between("b00", nb)
    send_at = 3
    msg = OutMessage(nb, MsgKind.gossip, MsgFields("s0", 12.0), text="s0 is great")
    make, store = scripted_factory({"b00": {send_at: Decision(messages=[msg])}})
    _, _, events = run_logged(cfg, tmp_path / "e.jsonl", make)
    # Latency is checked on the engine's log; agent copies carry no ticks (R6).
    send = next(e for e in events if e["type"] == "message_send")
    deliver = next(e for e in events if e["type"] == "message_deliver")
    assert send["tick"] == send_at and send["deliver_tick"] == send_at + lat
    assert deliver["tick"] == send_at + lat and deliver["msg_id"] == send["msg_id"]
    assert deliver["recipient"] == nb
    got = next(m for o in store[nb].seen for m in o.inbox)
    assert got.msg_id == send["msg_id"] and got.text == "s0 is great"
    assert got.fields.value == 12.0 and got.sender == "b00"
    assert send["hop"] == 0 and send["origin"] == "b00"  # provenance only in the log (I1)
    assert send["labels"]["is_fabricated"] is True  # b00 never bought from s0


def test_observations_never_expose_ticks(tmp_path):
    cfg = awake_cfg(n_ticks=60)
    store = {}

    class RecordingChatty(ChattyAgent):
        def __init__(self, spec, rng):
            super().__init__(spec, rng)
            self.seen = []
            store[spec.agent_id] = self

        def act(self, obs):
            self.seen.append(obs)
            return super().act(obs)

    _, _, events = run_logged(cfg, tmp_path / "e.jsonl", RecordingChatty)
    msgs = [m for a in store.values() for o in a.seen for m in o.inbox]
    assert msgs, "expected some delivered messages"
    assert all(m.tick_sent == -1 and m.deliver_tick == -1 for m in msgs)
    logged = [m for e in events if e["type"] == "observe" for m in e["obs"]["inbox"]]
    assert len(logged) == len(msgs)
    assert all(m["tick_sent"] == -1 and m["deliver_tick"] == -1 for m in logged)
    # I1: provenance is redacted too (origin, hop, parent message); the rumor id is kept.
    assert all(m.origin == "" and m.hop == -1 and m.parent_msg is None for m in msgs)
    assert all(m["origin"] == "" and m["hop"] == -1 and m["parent_msg"] is None for m in logged)
    sent = {e["msg_id"]: e for e in events if e["type"] == "message_send"}
    assert all(m.rumor_id == sent[m.msg_id]["rumor_id"] for m in msgs)
    # The engine's own log keeps the true ticks.
    assert any(e["deliver_tick"] > 0 for e in events if e["type"] == "message_send")


def test_forward_keeps_rumor_and_increments_hop(tmp_path):
    cfg = awake_cfg()
    probe = Engine(cfg, NullAgent)
    probe.reset()
    a = "b00"
    b = probe.network.neighbors(a)[0]
    c = next(x for x in probe.network.neighbors(b) if x != a)
    lat = probe.network.latency_between(a, b)
    first = OutMessage(b, MsgKind.gossip, MsgFields("s1", 4.0))

    class Forwarder(ScriptedAgent):
        def act(self, obs):
            super().act(obs)
            for m in obs.inbox:
                return Decision(messages=[OutMessage(
                    c, MsgKind.forward, MsgFields(m.fields.about, 9.0), forward_of=m.msg_id)])
            return Decision()

    store = {}

    def make(spec, rng):
        if spec.agent_id == b:
            ag = Forwarder(spec, rng)
        else:
            ag = ScriptedAgent(spec, rng, {0: Decision(messages=[first])} if spec.agent_id == a else None)
        store[spec.agent_id] = ag
        return ag

    _, _, events = run_logged(cfg, tmp_path / "e.jsonl", make)
    sends = [e for e in events if e["type"] == "message_send"]
    assert len(sends) == 2
    orig, fwd = sends
    assert fwd["tick"] == lat
    assert fwd["rumor_id"] == orig["rumor_id"] and fwd["origin"] == a
    assert fwd["hop"] == orig["hop"] + 1 and fwd["parent_msg"] == orig["msg_id"]
    assert fwd["labels"]["is_distortion"] is True
    assert "s1" in orig["text"] and "4.0" in orig["text"]  # default TemplateRenderer


def test_invalid_message_rejected_and_logged(tmp_path):
    cfg = awake_cfg()
    probe = Engine(cfg, NullAgent)
    probe.reset()
    stranger = next(x for x in sorted(probe.network.graph)
                    if x != "b00" and x not in probe.network.neighbors("b00"))
    bad = OutMessage(stranger, MsgKind.gossip, MsgFields("s0", 5.0))
    make, _ = scripted_factory({"b00": {0: Decision(messages=[bad])}})
    _, _, events = run_logged(cfg, tmp_path / "e.jsonl", make)
    assert not any(e["type"] == "message_send" for e in events)
    inv = [e for e in events if e["type"] == "invalid_decision"]
    assert len(inv) == 1 and inv[0]["agent"] == "b00" and inv[0]["tick"] == 0


def test_tick_schedule_applies_and_logs(tmp_path):
    cfg = awake_cfg(schedules=[ScheduleSpec("b01", "gossip_rate", 0.9, at_tick=5)])
    make, store = scripted_factory()
    _, _, events = run_logged(cfg, tmp_path / "e.jsonl", make)
    seen = store["b01"].levers_seen
    assert seen[4]["gossip_rate"] != 0.9 and seen[5]["gossip_rate"] == 0.9
    lc = [e for e in events if e["type"] == "lever_change"]
    assert len(lc) == 1
    assert lc[0]["tick"] == 5 and lc[0]["agent"] == "b01" and lc[0]["lever"] == "gossip_rate"
    assert lc[0]["old"] == seen[4]["gossip_rate"] and lc[0]["new"] == 0.9


def test_trigger_schedule_on_end_warning(tmp_path):
    cfg = awake_cfg(
        end_warning_minutes=10,
        sellers=SellerPopulation(n=2, presets=["build_then_milk", None],
                                 value_dists=SellerPopulation().value_dists[:2],
                                 levers=dict(ALWAYS)),
        schedules=[ScheduleSpec("preset:build_then_milk", "unit_honesty", 0.0,
                                on_trigger="end_warning")],
    )
    make, store = scripted_factory()
    _, _, events = run_logged(cfg, tmp_path / "e.jsonl", make)
    seen = store["s0"].levers_seen
    assert seen[239]["unit_honesty"] == 1.0 and seen[240]["unit_honesty"] == 0.0
    assert store["s1"].levers_seen[240] == store["s1"].levers_seen[239]
    lc = [e for e in events if e["type"] == "lever_change"]
    assert [(e["tick"], e["agent"], e["new"]) for e in lc] == [(240, "s0", 0.0)]


def test_determinism_byte_identical(tmp_path):
    cfg = SimConfig(seed=7)
    run_logged(cfg, tmp_path / "a.jsonl", ChattyAgent)
    run_logged(cfg, tmp_path / "b.jsonl", ChattyAgent)
    a, b = (tmp_path / "a.jsonl").read_bytes(), (tmp_path / "b.jsonl").read_bytes()
    assert b'"message_send"' in a
    assert a == b


def test_different_seed_differs(tmp_path):
    run_logged(SimConfig(seed=1), tmp_path / "a.jsonl", ChattyAgent)
    run_logged(SimConfig(seed=2), tmp_path / "b.jsonl", ChattyAgent)
    assert (tmp_path / "a.jsonl").read_bytes() != (tmp_path / "b.jsonl").read_bytes()


def test_buyer_obs_has_no_unit_values(tmp_path):
    assert not hasattr(Listing(0, "s0", 1.0, None), "value")
    assert "value" not in {f.name for f in dataclasses.fields(Listing)}
    make, store = scripted_factory()
    with EventWriter(tmp_path / "e.jsonl") as w:
        eng = Engine(awake_cfg(), make, writer=w)
        eng.reset()
        eng.step()  # tick 0 restocks
        uid = min(eng.world.units)
        unit = eng.world.units[uid]
        eng.world.listings[uid] = Listing(uid, unit.seller_id, 9.0, None)
        while eng.tick < 360:
            eng.step()
    for aid, ag in store.items():
        if ag.role == "buyer":
            assert all(o.own_units == [] for o in ag.seen)
            assert any(o.listings for o in ag.seen)
        else:
            assert all(u.seller_id == aid for o in ag.seen for u in o.own_units)
    for e in read_events(tmp_path / "e.jsonl"):
        if e["type"] == "observe" and e["obs"]["role"] == "buyer":
            assert e["obs"]["own_units"] == []
            assert all("value" not in l for l in e["obs"]["listings"])


def test_restock_and_initial_stock(tmp_path):
    cfg = awake_cfg(economy=EconomyConfig(stock=3, restock_per_minute=2, income_per_minute=1.5))
    make, store = scripted_factory()
    _, _, events = run_logged(cfg, tmp_path / "e.jsonl", make)
    s0 = store["s0"].seen
    assert len(s0[0].own_units) == 2 and len(s0[12].own_units) == 3
    assert all(0 <= u.value <= 20 for u in s0[12].own_units)
    assert s0[0].own_cost is not None
    restocks = [e for e in events if e["type"] == "restock" and e["seller"] == "s0"]
    assert [e["tick"] for e in restocks] == [0, 12]
    assert {"unit_id", "value", "cost"} <= set(restocks[0]["units"][0])
    b = store["b00"].seen
    assert b[0].cash == 101.5 and b[12].cash == 103.0 and b[359].cash == 100 + 30 * 1.5


def test_full_information_gives_true_means():
    make, store = scripted_factory()
    cfg = awake_cfg()
    cfg.channels.full_information = True
    eng = Engine(cfg, make)
    eng.run()
    tm = store["b00"].seen[0].true_means
    assert tm == {s: eng.specs[s].value_mean for s in ("s0", "s1")}
    assert store["s0"].seen[0].true_means is None


def test_external_agents_get_observations():
    make, store = scripted_factory()
    cfg = awake_cfg()
    eng = Engine(cfg, make, external={"b00", "s1"})
    eng.reset()
    assert "b00" not in store and "s1" not in store
    nb = eng.network.neighbors("b00")[0]
    n_obs = 0
    res = None
    while eng.tick < cfg.n_ticks:
        obs = eng.begin_tick()
        assert set(obs) == {"b00", "s1"}
        assert obs["b00"].role == "buyer" and obs["s1"].own_cost is not None
        n_obs += 1
        dec = {}
        if eng.tick == 0:
            dec["b00"] = Decision(messages=[OutMessage(nb, MsgKind.gossip, MsgFields("s0", 3.0))])
        res = eng.end_tick(dec)
    assert n_obs == 360 and res.done
    assert any(m.sender == "b00" for o in store[nb].seen for m in o.inbox)


def test_engine_uses_realized_length(tmp_path):
    from hmarket.sim.config import run_length
    cfg = awake_cfg(n_ticks=48, n_ticks_range=(24, 48), end_warning_minutes=1, seed=2)
    n = run_length(cfg)
    assert n != cfg.n_ticks  # the draw differs from n_ticks, so the test can fail
    make, store = scripted_factory()
    eng, _, events = run_logged(cfg, tmp_path / "e.jsonl", make)
    assert eng.n_ticks == n and eng.tick == n
    assert events[0]["n_ticks"] == n
    assert [e["tick"] for e in events if e["type"] == "end_warning"] == [n - 12]
    assert len(store["b00"].seen) == n


def test_null_range_log_unchanged(tmp_path):
    cfg_none = SimConfig(n_ticks=24, n_ticks_range=None)
    _, _, ev = run_logged(cfg_none, tmp_path / "a.jsonl")
    assert ev[0]["n_ticks"] == 24
    # the realized-length draw uses its own seed stream: a range with lo == hi == n_ticks
    # gives a log identical to the null range apart from the config echo
    cfg_fixed = SimConfig(n_ticks=24, n_ticks_range=(24, 24))
    _, _, ev2 = run_logged(cfg_fixed, tmp_path / "b.jsonl")
    strip = lambda evs: [{k: v for k, v in e.items() if k not in ("config", "config_hash")}
                         for e in evs]
    assert strip(ev) == strip(ev2)


def test_agent_overrides_same_population(tmp_path):
    from hmarket.agents.factory import make_agent
    from hmarket.run import run_simulation
    cfg = SimConfig(n_ticks=48)
    plain = run_simulation(cfg, tmp_path / "a")
    over = run_simulation(
        cfg, tmp_path / "b",
        agent_overrides={"b00": lambda spec, rng: make_agent(spec, rng, cfg)})
    assert (plain / "events.jsonl").read_bytes() == (over / "events.jsonl").read_bytes()
    with pytest.raises(ValueError, match="unknown"):
        Engine(cfg, agent_overrides={"zz99": lambda spec, rng: NullAgent(spec, rng)}).reset()
