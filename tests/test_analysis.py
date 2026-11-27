import json
import math

import pandas as pd
import yaml

from hmarket.analysis.table import build_table, main, run_metrics, summarize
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
