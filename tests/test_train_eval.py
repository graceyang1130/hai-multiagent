"""Task 10: policy agent via agent_overrides and paired lever-vs-learned evaluation."""
import dataclasses
import hashlib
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
    acted = 0
    for seed in range(3):
        cs = dataclasses.replace(c, seed=seed)
        run = run_simulation(cs, tmp_path / str(seed),
                             agent_overrides={"b00": factory(cs, model)})
        events = list(read_events(run / "events.jsonl"))
        assert not [e for e in events
                    if e["type"] == "invalid_decision" and e.get("agent") == "b00"]
        assert (run / "summary.json").exists()
        acted += sum(1 for e in events if e["type"] == "purchase" and e["buyer"] == "b00")
    assert acted > 0, "the sampled policy never bought"


def test_sampled_policy_is_reproducible(model_path, tmp_path):
    c, model = cfg(), load_policy(model_path)
    logs = []
    for k in range(2):
        run = run_simulation(c, tmp_path / str(k), compress=True,
                             agent_overrides={"b00": factory(c, model)})
        logs.append((run / "events.jsonl.gz").read_bytes())
    assert logs[0] == logs[1]


def test_deterministic_flag_reaches_policy_agent(model_path, tmp_path):
    from hmarket.train import evaluate as ev
    (tmp_path / "c.yaml").write_text("n_ticks: 48\nn_ticks_range: [24, 48]\n")
    seen = []
    real = ev.PolicyAgent

    class Spy(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen.append(self.deterministic)

    ev.PolicyAgent = Spy
    try:
        for flag, args in ((True, ["--deterministic"]), (False, [])):
            out = tmp_path / str(flag)
            ev.main(["--model", str(model_path), "--agent", "b00", "--config",
                     str(tmp_path / "c.yaml"), "--seeds", "0", "--out", str(out), *args])
            s = json.loads((out / "eval_summary.json").read_text())
            assert s["deterministic"] is flag
    finally:
        ev.PolicyAgent = real
    assert seen == [True, False]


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
    assert set(s) >= {"n", "mean_diff", "ci95", "model", "agent", "seeds", "deterministic",
                      "config_hash"}
    assert s["n"] == 2 and len(s["ci95"]) == 2 and s["seeds"] == [0, 1]
    assert s["agent"] == "b00" and s["deterministic"] is False
    assert s["model"]["sha256"] == hashlib.sha256(model_path.read_bytes()).hexdigest()
    assert s["model"]["path"] == str(model_path)
    pj = json.loads(next((tmp_path / "policy").glob("*/policy.json")).read_text())
    assert pj == {"model": s["model"]["path"], "sha256": s["model"]["sha256"], "agent": "b00",
                  "deterministic": False}
    assert not list((tmp_path / "lever").glob("*/policy.json"))
