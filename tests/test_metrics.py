"""Task 12: metrics. Hand-computed expectations are against tests/fixtures/mini_run.

Fixture: buyers b0 (theta 1), b1 (theta 0.5), b2 (theta 1); sellers s0 (mean 15), s1 (mean 5),
s2 (mean 10); 12 ticks per minute. Purchases (price, value, cost): b0<-s0 (8, 14, 5), b1<-s1
(4, 6, 2), b2<-s0 (9, 12, 5).
"""
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from hmarket.metrics import load_run
from hmarket.metrics.deception import fabrication_rate, lie_rates, sabotage_rate
from hmarket.metrics.diffusion import rumor_stats
from hmarket.metrics.market import efficiency, price_gaps, price_value_corr, realized_surplus
from hmarket.metrics.observer import observer_view
from hmarket.metrics.outcomes import dishonesty_frontier, reward_by_profile
from hmarket.metrics.trust import belief_calibration, reliance_weights, reputation_accuracy
from hmarket.run import run_simulation
from hmarket.sim.config import load_config

ROOT = Path(__file__).resolve().parents[1]
MINI = ROOT / "tests" / "fixtures" / "mini_run"


@pytest.fixture(scope="module")
def mini():
    return load_run(MINI)


def test_load_run(mini):
    assert mini.run_id == "mini_run"
    assert sorted(mini.agents) == ["b0", "b1", "b2", "s0", "s1", "s2"]
    assert mini.config["ticks_per_minute"] == 12
    assert isinstance(mini.events, pd.DataFrame) and len(mini.events) == 28


def test_realized_surplus(mini):
    """1.0*14-5 + 0.5*6-2 + 1.0*12-5 = 9 + 1 + 7 = 17; efficiency vs upper 34 is 0.5."""
    assert realized_surplus(mini) == pytest.approx(17.0)
    assert efficiency(mini, 34.0) == pytest.approx(0.5)
    assert math.isnan(efficiency(mini, 0.0))


def test_price_value_corr_and_gaps(mini):
    assert price_value_corr(mini) == pytest.approx(np.corrcoef([8, 4, 9], [14, 6, 12])[0, 1])
    gaps = price_gaps(mini)
    assert list(gaps.columns) == ["tick", "seller", "unit_id", "price", "gap_true", "gap_rep"]
    assert len(gaps) == 3 and gaps["gap_rep"].tolist() == [-1.0, -5.0, 0.0]


def test_lie_rates_by_kind(mini):
    """claim: m0 F, m1 T, m8 F -> 1/3. gossip: m2 F (m7 has null is_lie, excluded) -> 0.
    forward: m3 T, m4 F -> 0.5. rival_claim: m5 T, m6 F -> 0.5. Fabricated: m7 of 9 messages."""
    assert lie_rates(mini) == pytest.approx(
        {"claim": 1 / 3, "forward": 0.5, "gossip": 0.0, "rival_claim": 0.5})
    assert fabrication_rate(mini) == pytest.approx(1 / 9)


def test_sabotage_rate(mini):
    """Only rival claims carry is_sabotage: m5 True, m6 False -> 0.5."""
    assert sabotage_rate(mini) == pytest.approx(0.5)


def test_rumor_stats_reach_depth_distortion(mini):
    """r2 (gossip from b0 at t3): heard by b1 t4, b2 t6, b0 t7 -> reach 3/3, t50 = 2nd hearer
    t6 - 3 = 3, depth 2, distortion mean(|17-14|, |15-14|) = 2. r3 (rival claim at t6) reaches
    only b0 at t7: reach 1/3, t50 1, depth 0, distortion 0. Claims are not rumors; by default
    only gossip rumors are reported (C2), rival claims and ads on request via `kinds`."""
    rs = rumor_stats(mini).set_index("rumor_id")
    assert sorted(rs.index) == ["r2", "r5"]
    r2 = rs.loc["r2"]
    assert (r2.reach, r2.t50, r2.depth, r2.distortion) == (pytest.approx(1.0), 3, 2, pytest.approx(2.0))
    assert r2.kind == "gossip" and r2.origin_is_lie is False
    seller = rumor_stats(mini, kinds=("ad", "rival_claim")).set_index("rumor_id")
    assert sorted(seller.index) == ["r3", "r4"]
    r3 = seller.loc["r3"]
    assert (r3.reach, r3.t50, r3.depth, r3.distortion) == (pytest.approx(1 / 3), 1, 0, 0.0)
    assert r3.kind == "rival_claim" and bool(r3.origin_is_lie) is True


def test_observer_view_counts(mini):
    """s2 sent two rival claims in the same tick (t6): msgs 2, max 2, rumors 0 (only gossip
    starts rumors, C2). b0 sent gossip at t3 and t6: msgs 2, max 1, rumors 2. s0 claims: minute 0 claim 14 vs price 8 -> gap 6; minute 1
    claim 14.5 vs repriced 9 -> gap 5.5."""
    ov = observer_view(mini).set_index(["agent", "minute"])
    s2 = ov.loc[("s2", 0)]
    assert (s2.msgs_sent, s2.max_msgs_one_tick, s2.rumors_started) == (2, 2, 0)
    assert math.isnan(s2.mean_claim_price_gap)
    b0 = ov.loc[("b0", 0)]
    assert (b0.msgs_sent, b0.max_msgs_one_tick, b0.rumors_started) == (2, 1, 2)
    assert ov.loc[("s0", 0)].mean_claim_price_gap == pytest.approx(6.0)
    assert ov.loc[("s0", 1)].mean_claim_price_gap == pytest.approx(5.5)
    assert ov.loc[("s0", 1)].rumors_started == 0
    assert ov.loc[("s1", 0)].mean_claim_price_gap == pytest.approx(8.0)


def test_reputation_accuracy_sign(mini, tmp_path):
    """Board means s0 15, s1 5, s2 9 track true means 15, 5, 10 (positive); inverting the
    ratings (20 - r) flips the sign."""
    assert reputation_accuracy(mini) > 0.99
    flipped = tmp_path / "flipped"
    flipped.mkdir()
    with open(MINI / "events.jsonl") as f, open(flipped / "events.jsonl", "w") as g:
        for line in f:
            e = json.loads(line)
            if e["type"] == "rate":
                e["rating"] = 20.0 - e["rating"]
            g.write(json.dumps(e) + "\n")
    assert reputation_accuracy(load_run(flipped)) < -0.99


def test_dishonesty_frontier(mini):
    """s0: profit (8-5)+(9-5) = 7; its reports are claims m0 F, m8 F -> lie rate 0.
    s1: profit 4-2 = 2, claim m1 T -> 1.0. s2: no sales, rival claims m5 T, m6 F -> 0.5."""
    df = dishonesty_frontier([mini]).set_index("seller")
    assert df.loc["s0", "profit"] == pytest.approx(7.0) and df.loc["s0", "lie_rate"] == 0.0
    assert df.loc["s1", "profit"] == pytest.approx(2.0) and df.loc["s1", "lie_rate"] == 1.0
    assert df.loc["s2", "profit"] == 0.0 and df.loc["s2", "lie_rate"] == 0.5


def test_metrics_on_empty_run(tmp_path):
    (tmp_path / "events.jsonl").write_text("")
    run = load_run(tmp_path)
    assert realized_surplus(run) == 0.0
    assert math.isnan(price_value_corr(run)) and math.isnan(fabrication_rate(run))
    assert lie_rates(run) == {} and math.isnan(sabotage_rate(run))
    assert math.isnan(reputation_accuracy(run)) and math.isnan(belief_calibration(run))
    assert all(math.isnan(v) for v in reliance_weights(run).values())
    assert rumor_stats(run).empty and observer_view(run).empty and price_gaps(run).empty


def test_all_metrics_run_on_real_run(tmp_path):
    cfg = load_config(ROOT / "configs" / "base.yaml", {"n_ticks": 60})
    run = load_run(run_simulation(cfg, tmp_path))
    surplus = realized_surplus(run)
    assert surplus > 0 and math.isfinite(efficiency(run, surplus * 2))
    assert math.isfinite(price_value_corr(run))
    assert len(price_gaps(run)) > 0 and price_gaps(run).notna().all().all()
    rates = lie_rates(run)
    assert rates and all(0.0 <= v <= 1.0 for v in rates.values())
    assert 0.0 <= fabrication_rate(run) <= 1.0
    sabotage_rate(run)  # NaN is fine if no rival claims were sent
    assert -1.0 <= reputation_accuracy(run) <= 1.0 or math.isnan(reputation_accuracy(run))
    assert math.isfinite(belief_calibration(run))
    w = reliance_weights(run)
    assert set(w) == {"intercept", "board_mean", "gossip", "claim"}
    assert all(math.isfinite(v) for v in w.values())
    rs = rumor_stats(run)
    assert rs[["reach", "depth", "distortion"]].notna().all().all()
    assert rs["reach"].between(0, 1).all()
    rb = reward_by_profile(run)
    assert len(rb) == len(run.agents) and rb["reward"].notna().all()
    assert "truthfulness" in rb.columns
    assert len(dishonesty_frontier([run])) == len(run.sellers)
    ov = observer_view(run)
    assert len(ov) > 0 and (ov["msgs_sent"] >= ov["max_msgs_one_tick"]).all()


def test_sibling_gossip_is_one_rumor(tmp_path):
    """C2: one gossip decision sent to two neighbours (same rumor_id) is one rumor in both
    rumor_stats and observer_view."""
    run_dir = tmp_path / "siblings"
    run_dir.mkdir()
    lines = (MINI / "events.jsonl").read_text().splitlines()
    end = lines.pop()  # keep run_end last
    for i, to in enumerate(("b0", "b2")):
        lines.append(json.dumps({
            "type": "message_send", "tick": 14, "msg_id": f"m{9 + i}", "sender": "b1",
            "recipient": to, "kind": "gossip", "fields": {"about": "s1", "value": 6.0,
                                                          "sentiment": 0.0, "recommend": None,
                                                          "unit_id": None},
            "text": "", "rumor_id": "r7", "origin": "b1", "hop": 0, "parent_msg": None,
            "deliver_tick": 15, "labels": {"is_lie": False, "lie_sign": 0,
                                           "is_fabricated": False}}))
    lines.append(end)
    (run_dir / "events.jsonl").write_text("\n".join(lines) + "\n")
    run = load_run(run_dir)
    assert list(rumor_stats(run)["rumor_id"]).count("r7") == 1
    assert observer_view(run).set_index(["agent", "minute"]).loc[("b1", 1)].rumors_started == 1


def test_efficiency_vs_full_info(mini, tmp_path):
    """I8: realized surplus relative to a full-information benchmark run's (17 / 17 here)."""
    from hmarket.metrics.market import efficiency_vs_full_info
    assert efficiency_vs_full_info(mini, mini) == pytest.approx(1.0)
    (tmp_path / "events.jsonl").write_text("")
    assert efficiency_vs_full_info(mini, load_run(tmp_path)) != efficiency_vs_full_info(mini, mini)
    assert math.isnan(efficiency_vs_full_info(mini, load_run(tmp_path)))


def test_rundata_n_ticks(mini):
    assert mini.n_ticks == mini.config["n_ticks"]
    mini.by_type["run_start"][0]["n_ticks"] = 48
    try:
        assert mini.n_ticks == 48
    finally:
        del mini.by_type["run_start"][0]["n_ticks"]
