"""Task 17: transition dataset from event logs."""
import numpy as np
import pytest

from hmarket.data.dataset import load_transitions, split, to_arrays
from hmarket.events.writer import read_events
from hmarket.llm.client import FakeLLMClient
from hmarket.run import run_simulation
from hmarket.sim.config import BuyerPopulation, NetworkConfig, SellerPopulation, SimConfig
from hmarket.wrappers.rl_env import obs_dim


def _cfg(seed, heldout):
    return SimConfig(buyers=BuyerPopulation(n=6),
                     sellers=SellerPopulation(n=2, presets=[None, None],
                                              value_dists=SellerPopulation().value_dists[:2]),
                     network=NetworkConfig(type="ring"), n_ticks=36, seed=seed,
                     tags={"heldout": "true"} if heldout else {})


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = tmp_path_factory.mktemp("runs")
    return [run_simulation(_cfg(1, False), out), run_simulation(_cfg(2, True), out)]


def test_one_row_per_wake(runs):
    for roles in (None, {"buyer"}, {"seller"}):
        df = load_transitions(runs, roles)
        n = 0
        for d in runs:
            specs = {}
            for ev in read_events(d / "events.jsonl"):
                if ev["type"] == "run_start":
                    specs = {a["agent_id"]: a["role"] for a in ev["agents"]}
                elif ev["type"] == "wake" and (roles is None or specs[ev["agent"]] in roles):
                    n += 1
        assert len(df) == n > 0


def test_reward_attribution_sums_to_total(runs):
    df = load_transitions(runs)
    for d in runs:
        totals = [ev["totals"] for ev in read_events(d / "events.jsonl") if ev["type"] == "run_end"][0]
        sub = df[df["run_id"] == d.name]
        got = sub.groupby("agent_id")["reward"].sum()
        for aid, tot in totals.items():
            assert got.get(aid, 0.0) == pytest.approx(tot)
        assert any(totals.values())


def test_action_prob_present_for_lever_agents(runs):
    df = load_transitions(runs, {"buyer"})
    # A lever buyer that already bought this minute makes no choice, so logs no probability.
    df = df[~df["obs"].map(lambda o: o["bought_this_minute"])]
    assert df["action_prob"].notna().all()
    assert ((df["action_prob"] > 0) & (df["action_prob"] <= 1)).all()
    waited = df[~df["decision"].map(lambda d: "purchase" in d)]
    assert len(waited) > 0 and np.isfinite(waited["action_prob"].astype(float)).all()
    # M6: lever sellers log the probabilities of their draws (ad / sabotage every wake).
    sellers = load_transitions(runs, {"seller"})["action_prob"].astype(float)
    assert len(sellers) > 0 and np.isfinite(sellers).all() and (sellers > 0).all()


def test_action_prob_none_for_llm_agent(tmp_path):
    cfg = SimConfig(buyers=BuyerPopulation(n=6, llm_ids=["b00"]),
                    sellers=SellerPopulation(n=2, presets=[None, None],
                                             value_dists=SellerPopulation().value_dists[:2]),
                    network=NetworkConfig(type="ring"), n_ticks=36)
    d = run_simulation(cfg, tmp_path, llm_client=FakeLLMClient(['{"plan": "wait"}']))
    df = load_transitions([d], {"buyer"})
    llm = df[df["agent_id"] == "b00"]
    assert len(llm) > 0 and llm["action_prob"].isna().all()
    rest = df[(df["agent_id"] != "b00") & ~df["obs"].map(lambda o: o["bought_this_minute"])]
    assert len(rest) > 0 and rest["action_prob"].notna().all()


def test_to_arrays_shapes(runs):
    df = load_transitions(runs)
    a = to_arrays(df)
    n = len(df)
    assert a["obs"].shape == (n, obs_dim(32, 16, 6)) == (n, 618)  # stock 6 (R32)
    assert a["obs"].dtype == np.float32 and np.isfinite(a["obs"]).all()
    assert a["reward"].shape == a["action_prob"].shape == a["heldout"].shape == (n,)
    assert a["heldout"].dtype == bool
    act = a["action"]  # I7: one array per action field; NaN where the field is the other role's
    assert set(act) == {"choice", "rate", "gossip", "gossip_value", "price_mult",
                        "claim_inflation", "sabotage"}
    assert act["choice"].shape == (n,) and act["price_mult"].shape == (n, 6)
    buyer = (df["role"] == "buyer").to_numpy()
    assert np.isfinite(act["choice"][buyer]).all() and np.isnan(act["choice"][~buyer]).all()
    assert np.isfinite(act["price_mult"][~buyer]).all() and np.isnan(act["price_mult"][buyer]).all()


def test_action_matches_logged_purchases(runs):
    """I7: a buyer row's encoded choice names the listing it bought."""
    df = load_transitions(runs, {"buyer"})
    act = to_arrays(df)["action"]
    bought = 0
    for i, r in enumerate(df.itertuples()):
        p = r.decision.get("purchase")
        k = int(act["choice"][i])
        if p:
            bought += 1
            assert r.obs["listings"][k - 1]["unit_id"] == p[0]["unit_id"]
        else:
            assert k == 0
    assert bought > 0


def test_levers_column_follows_schedules(tmp_path):
    """M5: each row's levers are those in effect at that wake (lever_change events applied)."""
    from hmarket.sim.config import LeverDist, ScheduleSpec
    always = {"activity": LeverDist("fixed", value=1.0)}
    cfg = SimConfig(buyers=BuyerPopulation(n=6),
                    sellers=SellerPopulation(n=2, presets=["build_then_milk", None],
                                             value_dists=SellerPopulation().value_dists[:2],
                                             levers=always),
                    network=NetworkConfig(type="ring"), n_ticks=36,
                    schedules=[ScheduleSpec("preset:build_then_milk", "unit_honesty", 0.0,
                                            at_tick=18)])
    df = load_transitions([run_simulation(cfg, tmp_path)], {"seller"})
    s0 = df[df["agent_id"] == "s0"]
    assert len(s0) == 36
    assert all(lv["unit_honesty"] == 1.0 for lv in s0[s0["tick"] < 18]["levers"])
    assert all(lv["unit_honesty"] == 0.0 for lv in s0[s0["tick"] >= 18]["levers"])
    assert df[df["agent_id"] == "s1"]["levers"].map(lambda lv: lv["unit_honesty"]).nunique() == 1


def test_heldout_split(runs):
    df = load_transitions(runs)
    train, held = split(df)
    assert len(train) + len(held) == len(df) and len(train) > 0 and len(held) > 0
    assert not train["heldout"].any() and held["heldout"].all()
    assert set(held["run_id"]) == {runs[1].name}


def _synthetic_run(tmp_path, wakes, rewards):
    """A minimal hand-written log: agents s0 (seller) and b0 (buyer); `wakes` and `rewards` are
    lists of (tick, agent[, reward])."""
    from hmarket.events.writer import EventWriter
    run = tmp_path / "synthetic"
    totals = {"s0": 0.0, "b0": 0.0}
    for _, a, r in rewards:
        totals[a] += r
    with EventWriter(run / "events.jsonl") as w:
        w.write({"type": "run_start", "tick": 0, "config": {}, "agents": [
            {"agent_id": "s0", "role": "seller", "kind": "lever", "levers": {}},
            {"agent_id": "b0", "role": "buyer", "kind": "lever", "levers": {}}]})
        for t in range(10):
            for tick, a in wakes:
                if tick == t:
                    w.write({"type": "wake", "tick": t, "agent": a})
                    w.write({"type": "observe", "tick": t, "agent": a, "obs": {},
                             "action_probs": {}})
            for tick, a, r in rewards:
                if tick == t:
                    w.write({"type": "reward", "tick": t, "agent": a, "reward": r})
        w.write({"type": "run_end", "tick": 9, "totals": totals, "n_purchases": 0})
    return run, totals


def test_reward_before_first_wake_goes_to_first_row(tmp_path):
    run, totals = _synthetic_run(
        tmp_path, wakes=[(0, "b0"), (6, "s0"), (8, "s0")],
        rewards=[(2, "s0", 3.0), (3, "b0", -1.0), (7, "s0", 1.5), (9, "s0", 0.5)])
    df = load_transitions([run])
    s0 = df[df["agent_id"] == "s0"].sort_values("tick")
    assert list(s0["reward"]) == [3.0 + 1.5, 0.5]
    assert df.attrs["unattributed_rewards"] == {}
    for aid, tot in totals.items():
        assert df[df["agent_id"] == aid]["reward"].sum() == pytest.approx(tot)


def test_never_waking_agent_is_unattributed(tmp_path):
    run, totals = _synthetic_run(tmp_path, wakes=[(0, "b0")],
                                 rewards=[(2, "s0", 3.0), (4, "s0", 1.0), (5, "b0", 2.0)])
    df = load_transitions([run])
    assert set(df["agent_id"]) == {"b0"}
    assert df.attrs["unattributed_rewards"] == {"s0": 4.0}
    assert df["reward"].sum() + 4.0 == pytest.approx(sum(totals.values()))
    assert load_transitions([run], {"buyer"}).attrs["unattributed_rewards"] == {}


def test_dataset_reads_gz(tmp_path):
    plain = run_simulation(_cfg(1, False), tmp_path / "p")
    gz = run_simulation(_cfg(1, False), tmp_path / "g", compress=True)
    a, b = load_transitions([plain]), load_transitions([gz])
    assert len(a) == len(b) > 0
    assert np.allclose(a["reward"].to_numpy(), b["reward"].to_numpy())
