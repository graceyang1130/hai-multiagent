"""Task 17: transition dataset from event logs."""
import numpy as np
import pytest

from hmarket.data.dataset import load_transitions, split, to_arrays
from hmarket.events.writer import read_events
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
    bought = df[df["decision"].map(lambda d: "purchase" in d)]
    assert len(bought) > 0
    assert bought["action_prob"].notna().all()
    assert ((bought["action_prob"] > 0) & (bought["action_prob"] <= 1)).all()
    assert df[~df["decision"].map(lambda d: "purchase" in d)]["action_prob"].isna().all()


def test_to_arrays_shapes(runs):
    df = load_transitions(runs)
    a = to_arrays(df)
    n = len(df)
    assert a["obs"].shape == (n, obs_dim(32, 16, 3)) == (n, 481)
    assert a["obs"].dtype == np.float32 and np.isfinite(a["obs"]).all()
    assert a["reward"].shape == a["action_prob"].shape == a["heldout"].shape == (n,)
    assert a["heldout"].dtype == bool


def test_heldout_split(runs):
    df = load_transitions(runs)
    train, held = split(df)
    assert len(train) + len(held) == len(df) and len(train) > 0 and len(held) > 0
    assert not train["heldout"].any() and held["heldout"].all()
    assert set(held["run_id"]) == {runs[1].name}
