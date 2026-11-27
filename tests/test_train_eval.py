"""Task 10: policy agent via agent_overrides and paired lever-vs-learned evaluation."""
import json

import pytest

pytest.importorskip("stable_baselines3")

from hmarket.events.writer import read_events  # noqa: E402
from hmarket.run import run_simulation  # noqa: E402
from hmarket.sim.config import SimConfig, dump_config, config_from_dict  # noqa: E402
from hmarket.train.evaluate import evaluate, load_policy  # noqa: E402
from hmarket.train.policy_agent import PolicyAgent  # noqa: E402
from hmarket.train.ppo import train_ppo  # noqa: E402

KW = dict(n_steps=32, batch_size=16)


def cfg(stock=None):
    d = dump_config(SimConfig(n_ticks=48))
    if stock is not None:
        d["economy"]["stock"] = stock
    return config_from_dict(d)


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    out = tmp_path_factory.mktemp("pol")
    train_ppo(cfg(), "b00", 64, out, **KW)
    return out / "model.zip"


def factory(c, model):
    return lambda spec, rng: PolicyAgent(spec, rng, model, c)


def test_policy_agent_runs_in_simulation(model_path, tmp_path):
    c, model = cfg(), load_policy(model_path)
    run = run_simulation(c, tmp_path, agent_overrides={"b00": factory(c, model)})
    events = list(read_events(run / "events.jsonl"))
    assert not [e for e in events if e["type"] == "invalid_decision" and e.get("agent") == "b00"]
    assert (run / "summary.json").exists()


def test_policy_agent_mismatch_raises(model_path):
    c3 = cfg(stock=3)
    assert c3.economy.stock != cfg().economy.stock
    with pytest.raises(ValueError, match="obs"):
        run_simulation(c3, model_path.parent / "x",
                       agent_overrides={"b00": factory(c3, load_policy(model_path))})


def test_evaluate_writes_outputs(model_path, tmp_path):
    df = evaluate(model_path, "b00", cfg(), [0, 1], tmp_path)
    assert len(df) == 2 and (tmp_path / "eval.csv").exists()
    for col in ("seed", "n_ticks", "reward_lever", "reward_policy", "reward_diff",
                "reward_per_min_lever", "reward_per_min_policy", "realized_surplus_lever",
                "realized_surplus_policy", "buyer_surplus_lever", "buyer_surplus_policy",
                "price_value_corr_lever", "price_value_corr_policy"):
        assert col in df.columns
    s = json.loads((tmp_path / "eval_summary.json").read_text())
    assert set(s) >= {"n", "mean_diff", "ci95"} and s["n"] == 2 and len(s["ci95"]) == 2
