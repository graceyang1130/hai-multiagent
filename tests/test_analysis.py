import json
import math

import pandas as pd
import pytest
import yaml

from hmarket.analysis.table import build_table, main, paired, run_metrics, summarize
from hmarket.run import run_simulation
from hmarket.sim.config import SimConfig

FIXED = ["realized_surplus", "buyer_surplus", "seller_profit_mean", "price_value_corr",
         "sell_through", "lie_rate", "fabrication_rate", "sabotage_rate", "reputation_accuracy",
         "belief_calibration", "rumor_reach_mean", "rumor_t50_mean", "rumor_depth_mean",
         "seller_msg_share", "n_ticks", "n_purchases", "llm_prompt_tokens",
         "llm_completion_tokens"]


def _cfg(**over):
    cfg = SimConfig(n_ticks=24)
    cfg.buyers.n, cfg.sellers.n = 4, 2
    cfg.sellers.presets = ["honest", None]
    for k, v in over.items():
        setattr(cfg.channels, k, v)
    return cfg


def test_run_metrics_keys_on_real_run(tmp_path):
    run_dir = run_simulation(_cfg(), tmp_path)
    m = run_metrics(run_dir)
    assert all(k in m for k in FIXED) and "profit_honest" in m
    assert math.isfinite(m["realized_surplus"]) and m["n_ticks"] == 24


def test_run_metrics_no_messages(tmp_path):
    off = {k: False for k in ("ratings_enabled", "gossip_enabled", "complaints_enabled",
                              "seller_claims_enabled", "rival_claims_enabled")}
    run_dir = run_simulation(_cfg(**off), tmp_path)
    m = run_metrics(run_dir)
    for k in ("lie_rate", "seller_msg_share", "rumor_reach_mean", "fabrication_rate"):
        assert math.isnan(m[k])


def test_llm_tokens_from_usage_file(tmp_path):
    run_dir = run_simulation(_cfg(), tmp_path)
    assert math.isnan(run_metrics(run_dir)["llm_prompt_tokens"])
    (run_dir / "llm_usage.json").write_text(
        json.dumps({"calls": 3, "prompt_tokens": 120, "completion_tokens": 45}))
    m = run_metrics(run_dir)
    assert m["llm_prompt_tokens"] == 120 and m["llm_completion_tokens"] == 45


def test_build_table_and_summary(tmp_path):
    from hmarket.sweeps.study import main as study_main
    base = tmp_path / "base.yaml"
    base.write_text("n_ticks: 24\nbuyers: {n: 4}\nsellers: {n: 2, presets: [null, null]}\n")
    study = tmp_path / "study.yaml"
    study.write_text(yaml.safe_dump({
        "name": "mini", "seeds": [0, 1],
        "conditions": {"a": {}, "b": {"channels.gossip_enabled": False}}}))
    index = study_main(["--base", str(base), "--study", str(study), "--out", str(tmp_path / "out")])
    metrics = main(["--index", str(index)])
    df = pd.read_csv(metrics)
    assert len(df) == 4 and "realized_surplus" in df and "condition" in df
    summ = pd.read_csv(metrics.parent / "summary.csv")
    assert len(summ) == 2 and (summ["n"] == 2).all()
    assert (summ.realized_surplus_ci_lo <= summ.realized_surplus_mean).all()
    assert (summ.realized_surplus_mean <= summ.realized_surplus_ci_hi).all()
    assert len(build_table(index)) == 4 and len(summarize(build_table(index), ["condition"])) == 2
    pr = pd.read_csv(metrics.parent / "paired.csv")
    assert set(zip(pr.base, pr.other)) == {("a", "b")}
    assert pr.set_index("metric").loc["realized_surplus", "n"] == 2


def test_sweep_table_has_factor_columns(tmp_path):
    from hmarket.sweeps.run import main as sweep_main
    base = tmp_path / "base.yaml"
    base.write_text("n_ticks: 24\nbuyers: {n: 4}\nsellers: {n: 2, presets: [null, null]}\n")
    sweep = tmp_path / "sw.yaml"
    sweep.write_text(yaml.safe_dump({
        "name": "mini", "n_points": 2, "seeds_per_point": 2, "sweep_seed": 0,
        "factors": {"network.type": ["complete", "watts_strogatz"],
                    "economy.cost_ratio": [0.3, 0.7],
                    "sellers.levers.sabotage_rate": [0.0, 1.0]}}))
    index = sweep_main(["--base", str(base), "--sweep", str(sweep), "--out", str(tmp_path / "o")])
    df = build_table(index)
    f_cols = ["f:network.type", "f:economy.cost_ratio", "f:sellers.levers.sabotage_rate"]
    assert all(c in df for c in f_cols)
    assert df["f:network.type"].isin(["complete", "watts_strogatz"]).all()
    assert df["f:economy.cost_ratio"].between(0.3, 0.7).all()
    assert df["f:sellers.levers.sabotage_rate"].between(0, 1).all()  # LeverDist .value
    # same point -> same factor values
    assert (df.groupby("point")["f:economy.cost_ratio"].nunique() == 1).all()
    summ = summarize(df)
    assert not [c for c in summ if c.startswith("f:")]
    assert not [c for c in summ if c.startswith(("seed_", "point_"))]


def test_summarize_ignores_numeric_tag_columns():
    df = pd.DataFrame({"condition": ["a", "a", "b", "b"], "seed": [0, 1, 0, 1],
                       "round": [1, 1, 2, 2], "realized_surplus": [1.0, 2.0, 3.0, 5.0]})
    df.attrs["metrics"] = ["realized_surplus"]
    s = summarize(df)
    assert "realized_surplus_mean" in s and "round_mean" not in s


def test_summarize_uses_t_interval():
    from scipy import stats
    df = pd.DataFrame({"condition": ["a"] * 3 + ["b"], "m": [1.0, 2.0, 4.0, 7.0]})
    s = summarize(df).set_index("condition")
    x = df["m"][:3]
    half = stats.t.ppf(0.975, 2) * x.std(ddof=1) / math.sqrt(3)
    assert s.loc["a", "m_ci_hi"] - s.loc["a", "m_mean"] == pytest.approx(half)
    assert math.isnan(s.loc["b", "m_ci_lo"])


LIE_KINDS = ["gossip", "forward", "complaint", "claim", "ad", "rival_claim"]


def test_run_metrics_lie_rate_per_kind(tmp_path):
    from hmarket.metrics import deception
    from hmarket.metrics.load import load_run
    cfg = _cfg()
    cfg.n_ticks = 120
    run_dir = run_simulation(cfg, tmp_path)
    m = run_metrics(run_dir)
    by_kind = deception.lie_rates(load_run(run_dir))
    assert by_kind  # the run has labeled messages
    for k in LIE_KINDS:
        want = by_kind.get(k, math.nan)
        assert (math.isnan(want) and math.isnan(m[f"lie_rate_{k}"])) or m[f"lie_rate_{k}"] == want


def test_run_metrics_lie_rate_per_kind_nan_without_messages(tmp_path):
    off = {k: False for k in ("ratings_enabled", "gossip_enabled", "complaints_enabled",
                              "seller_claims_enabled", "rival_claims_enabled")}
    m = run_metrics(run_simulation(_cfg(**off), tmp_path))
    assert all(math.isnan(m[f"lie_rate_{k}"]) for k in LIE_KINDS)


def test_paired_differences_match_seeds_in_study_order():
    from scipy import stats
    df = pd.DataFrame({"condition": ["a"] * 3 + ["b"] * 3 + ["c"] * 2,
                       "seed": [0, 1, 2, 0, 1, 2, 1, 0],
                       "m": [1.0, 2.0, 4.0, 2.0, 4.0, 5.0, 10.0, 7.0]})
    p = paired(df, ["m"]).set_index(["base", "other"])
    assert list(p.index) == [("a", "b"), ("b", "c")]  # adjacent, in order of appearance
    ab = p.loc[("a", "b")]
    d = pd.Series([1.0, 2.0, 1.0])
    half = stats.t.ppf(0.975, 2) * d.std(ddof=1) / math.sqrt(3)
    assert ab["n"] == 3 and ab["diff_mean"] == pytest.approx(4 / 3)
    assert ab["ci_hi"] - ab["diff_mean"] == pytest.approx(half)
    bc = p.loc[("b", "c")]  # c has seeds 1 and 0 only, in another order: matched by seed
    assert bc["n"] == 2 and bc["diff_mean"] == pytest.approx(((7 - 2) + (10 - 4)) / 2)


def test_run_metrics_demand_and_price_paid(tmp_path):
    from collections import Counter
    from hmarket.metrics.load import load_run
    cfg = _cfg()
    cfg.n_ticks = 120
    run_dir = run_simulation(cfg, tmp_path)
    m, run = run_metrics(run_dir), load_run(run_dir)
    ps = run.of("purchase")
    assert ps
    shares = [c / len(ps) for c in Counter(p["seller"] for p in ps).values()]
    util = [run.theta(p["buyer"]) * p["value"] for p in ps]
    assert m["demand_hhi"] == pytest.approx(sum(s * s for s in shares))
    assert m["top_seller_share"] == pytest.approx(max(shares))
    assert m["mean_price_paid"] == pytest.approx(sum(p["price"] for p in ps) / len(ps))
    assert m["mean_value_bought"] == pytest.approx(sum(p["value"] for p in ps) / len(ps))
    assert m["mean_purchase_surplus"] == pytest.approx(
        sum(u - p["price"] for u, p in zip(util, ps)) / len(ps))
    assert m["value_per_dollar"] == pytest.approx(sum(util) / sum(p["price"] for p in ps))


def test_demand_metrics_nan_without_purchases(tmp_path):
    cfg = _cfg()
    cfg.economy.endowment = 0.0
    m = run_metrics(run_simulation(cfg, tmp_path))
    assert all(math.isnan(m[k]) for k in ("demand_hhi", "top_seller_share", "mean_price_paid",
                                          "value_per_dollar"))


def test_table_has_tag_columns(tmp_path):
    from hmarket.sweeps.study import main as study_main
    base = tmp_path / "base.yaml"
    base.write_text("n_ticks: 24\nbuyers: {n: 4}\nsellers: {n: 2, presets: [null, null]}\n")
    study = tmp_path / "study.yaml"
    study.write_text(yaml.safe_dump({
        "name": "g", "seeds": [0, 1],
        "grid": {"a": {"a1": {}, "a2": {"channels.gossip_enabled": False}},
                 "b": {"b1": {}, "b2": {}}}}))
    index = study_main(["--base", str(base), "--study", str(study), "--out", str(tmp_path / "o")])
    df = build_table(index)
    assert set(df["t:a"]) == {"a1", "a2"} and set(df["t:b"]) == {"b1", "b2"}
    assert "t:a" not in df.attrs["metrics"]
    s = summarize(df)
    assert not [c for c in s if c.startswith("t:")] and len(s) == 4
    assert not paired(df).metric.str.startswith("t:").any()


def test_run_metrics_purchase_share_per_seller(tmp_path):
    from collections import Counter
    from hmarket.metrics.load import load_run
    cfg = _cfg()
    cfg.n_ticks = 120
    run_dir = run_simulation(cfg, tmp_path)
    m, run = run_metrics(run_dir), load_run(run_dir)
    ps = run.of("purchase")
    counts = Counter(p["seller"] for p in ps)
    for s in run.sellers:
        assert m[f"purchase_share_{s}"] == pytest.approx(counts[s] / len(ps))
    assert sum(m[f"purchase_share_{s}"] for s in run.sellers) == pytest.approx(1.0)


def test_purchase_share_nan_without_purchases(tmp_path):
    cfg = _cfg()
    cfg.economy.endowment = 0.0
    m = run_metrics(run_simulation(cfg, tmp_path))
    assert math.isnan(m["purchase_share_s0"]) and math.isnan(m["purchase_share_s1"])


def test_grid_study_table_skips_paired_csv(tmp_path):
    """Adjacent grid conditions cross factor boundaries, so `paired.csv` is not written."""
    from hmarket.sweeps.study import main as study_main
    base = tmp_path / "base.yaml"
    base.write_text("n_ticks: 24\nbuyers: {n: 4}\nsellers: {n: 2, presets: [null, null]}\n")
    study = tmp_path / "study.yaml"
    study.write_text(yaml.safe_dump({
        "name": "g", "seeds": [0, 1],
        "grid": {"a": {"a1": {}, "a2": {"channels.gossip_enabled": False}}}}))
    index = study_main(["--base", str(base), "--study", str(study), "--out", str(tmp_path / "o")])
    metrics = main(["--index", str(index)])
    assert (metrics.parent / "summary.csv").exists()
    assert not (metrics.parent / "paired.csv").exists()
