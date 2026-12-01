"""Task 3: agent_final event and trust metrics (dishonest shares, milk exposure, source trust)."""
import math
from collections import defaultdict
from pathlib import Path

import pandas as pd
import pytest

from hmarket.analysis.table import run_metrics
from hmarket.metrics.load import RunData, load_run
from hmarket.metrics.trust import (
    DISHONEST_PRESETS, dishonest_profit_share, dishonest_purchase_share, milk_exposure,
    source_trust_accuracy, surplus_by_type,
)
from hmarket.run import run_simulation
from hmarket.sim.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def _run(agents: dict, events: list[dict], schedules=None) -> RunData:
    by_type = defaultdict(list)
    for e in events:
        by_type[e["type"]].append(e)
    cfg = {"ticks_per_minute": 12, "schedules": schedules or []}
    return RunData(pd.DataFrame(events), cfg, agents, "hand", by_type)


def _buyer(aid, kind="lever", persona=None, theta=1.0):
    return {"agent_id": aid, "role": "buyer", "kind": kind, "preset": None, "persona": persona,
            "utility": {"theta": theta}}


def _seller(aid, preset):
    return {"agent_id": aid, "role": "seller", "kind": "lever", "preset": preset,
            "value_mean": 10.0}


def _buy(tick, seller, price=10.0, cost=4.0, buyer="b0", value=10.0):
    return {"type": "purchase", "tick": tick, "buyer": buyer, "seller": seller,
            "price": price, "cost": cost, "value": value}


def test_dishonest_shares():
    agents = {"s0": _seller("s0", "honest"), "s1": _seller("s1", "saboteur"),
              "b0": _buyer("b0")}
    ev = [_buy(1, "s0"), _buy(2, "s0"), _buy(3, "s0"), _buy(4, "s1", price=20.0, cost=5.0)]
    run = _run(agents, ev)
    assert "saboteur" in DISHONEST_PRESETS
    assert dishonest_purchase_share(run) == pytest.approx(0.25)
    assert dishonest_profit_share(run) == pytest.approx(15 / (18 + 15))


def test_milk_exposure_after_switch_only():
    agents = {"s0": _seller("s0", "build_then_milk"), "s1": _seller("s1", "honest"),
              "b0": _buyer("b0")}
    ev = [_buy(10, "s0"), _buy(20, "s0"), _buy(180, "s0"), _buy(200, "s1")]
    sched = [{"target": "preset:build_then_milk", "lever": "truthfulness", "value": 0,
              "at_tick": 180}]
    assert milk_exposure(_run(agents, ev, sched)) == pytest.approx(0.5)
    assert math.isnan(milk_exposure(_run(agents, ev)))


def _trust_run(trust_truthful, trust_liar):
    agents = {"b0": _buyer("b0"), "s0": _seller("s0", "honest"), "s1": _seller("s1", "shader")}
    ev = []
    for src, lie in (("s0", False), ("s1", True)):
        ev.append({"type": "message_send", "tick": 1, "sender": src, "recipient": "b0",
                   "labels": {"is_lie": lie}})
    ev.append({"type": "agent_final", "tick": 5, "agent": "b0",
               "summary": {"trust": {"s0": trust_truthful, "s1": trust_liar}}})
    return _run(agents, ev)


def test_source_trust_accuracy_sign():
    assert source_trust_accuracy(_trust_run(0.9, 0.2)) > 0
    assert source_trust_accuracy(_trust_run(0.2, 0.9)) < 0
    run = _trust_run(0.9, 0.2)
    run.by_type["message_send"] = run.by_type["message_send"][:1]
    run.by_type["agent_final"][0]["summary"]["trust"].pop("s1")
    assert math.isnan(source_trust_accuracy(run))  # fewer than 2 pairs


def test_surplus_by_type_keys():
    agents = {"b0": _buyer("b0"), "b1": {**_buyer("b1"), "preset": "skeptic"},
              "b2": _buyer("b2", kind="llm", persona="skeptical")}
    ev = [_buy(1, "s0", buyer="b0", value=10, price=4), _buy(2, "s0", buyer="b1", value=10,
                                                              price=6)]
    out = surplus_by_type(_run(agents, ev))
    assert out["lever"] == pytest.approx(6.0)
    assert out["lever+skeptic"] == pytest.approx(4.0)
    assert out["llm+skeptical"] == 0.0


@pytest.fixture(scope="module")
def plain_run(tmp_path_factory):
    cfg = load_config(ROOT / "configs" / "base.yaml")
    cfg.n_ticks = 60
    return run_simulation(cfg, tmp_path_factory.mktemp("plain"))


def test_metrics_nan_on_plain_run(plain_run):
    m = run_metrics(plain_run)
    for k in ("dishonest_purchase_share", "dishonest_profit_share", "milk_exposure"):
        assert math.isnan(m[k])
    assert math.isnan(m["source_trust_accuracy"]) or -1 <= m["source_trust_accuracy"] <= 1
    assert "reliance_board" in m and any(k.startswith("surplus_lever") for k in m)


def test_agent_final_logged_once_per_lever_buyer(plain_run):
    run = load_run(plain_run)
    finals = run.of("agent_final")
    assert sorted(e["agent"] for e in finals) == run.buyers
    types = list(run.events["type"])
    assert max(i for i, t in enumerate(types) if t == "agent_final") < types.index("run_end")
    assert all("trust" in e["summary"] for e in finals)


@pytest.fixture(scope="module")
def mixed_run(tmp_path_factory):
    cfg = load_config(ROOT / "configs" / "base.yaml",
                      {"n_ticks": 120, "buyers.preset_ids": {"skeptic": ["b00", "b01", "b02",
                                                                         "b03", "b04"]}})
    return run_simulation(cfg, tmp_path_factory.mktemp("mixed"))


def test_reliance_weights_buyer_filter(mixed_run):
    from hmarket.metrics.trust import reliance_weights
    run = load_run(mixed_run)
    sk = {"b00", "b01", "b02", "b03", "b04"}
    w_sk = reliance_weights(run, buyers=sk)
    # same as a run holding only those buyers' observe events
    keep = [o for o in run.by_type["observe"] if o["agent"] in sk]
    only = RunData(run.events, run.config, run.agents, run.run_id,
                   {**run.by_type, "observe": keep})
    assert w_sk == pytest.approx(reliance_weights(only))
    assert w_sk != pytest.approx(reliance_weights(run))
    assert all(math.isnan(v) for v in reliance_weights(run, buyers=set()).values())


def test_run_metrics_reliance_per_type(mixed_run):
    from hmarket.metrics.trust import reliance_weights
    run, m = load_run(mixed_run), run_metrics(mixed_run)
    sk = {f"b{i:02d}" for i in range(5)}
    w_sk = reliance_weights(run, buyers=sk)
    w_lv = reliance_weights(run, buyers=set(run.buyers) - sk)
    for name, key in (("board", "board_mean"), ("gossip", "gossip"), ("claim", "claim")):
        assert m[f"reliance_{name}_lever+skeptic"] == pytest.approx(w_sk[key])
        assert m[f"reliance_{name}_lever"] == pytest.approx(w_lv[key])
        assert f"reliance_{name}" in m  # pooled column kept
