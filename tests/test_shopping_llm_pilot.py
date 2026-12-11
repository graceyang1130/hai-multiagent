import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest
import yaml

pytest.importorskip("stable_baselines3")
from stable_baselines3.common.policies import ActorCriticPolicy
import torch

from hmarket.events.writer import read_events
from hmarket.llm.client import FakeLLMClient, OpenAICompatClient
from hmarket.shopping.config import dump_config, load_config
from hmarket.shopping.llm_pilot import main
from hmarket.shopping.market import ShoppingMarket
from hmarket.shopping.study import _evaluate

CONFIG = Path(__file__).resolve().parents[1] / "configs/experiments/shopping_lists.yaml"


@pytest.mark.parametrize("study_task", [None, 19], ids=["pilot", "full-study-shard"])
def test_pilot_replays_saved_policy_and_replaces_only_focal_buyer(tmp_path, monkeypatch, study_task):
    seed = 200
    training_seed = 0 if study_task is None else 4
    condition = "no_reports" if study_task is None else "deceptive_gossip"
    cfg = replace(load_config(CONFIG, condition), cycles=1, shopping_turns=1, report_turns=1, gossip_delay=1)
    seeds = [seed] if study_task is None else [seed, seed + 1]
    workers = len(seeds)
    overlap = Barrier(workers, timeout=5)
    market = ShoppingMarket(cfg)
    market.reset(seed)
    # Pick a pair needed by the focal buyer and at least one peer. Stock cannot bind.
    pair = np.flatnonzero(market.remaining[0, market.pair_item]
                          & (market.remaining[:, market.pair_item].sum(axis=0) > 1))[0]
    supplies = list(cfg.suppliers)
    supplies[pair] = replace(supplies[pair], stock=cfg.n_buyers, price=1)
    cfg = replace(cfg, suppliers=tuple(supplies))
    market = ShoppingMarket(cfg)
    policy = ActorCriticPolicy(market.observation_space, market.action_space, lr_schedule=lambda _: 3e-4)
    with torch.no_grad():
        policy.action_net.weight.zero_()
        policy.action_net.bias.fill_(-1000)
        policy.action_net.bias[pair + 1] = 1000
        for offset in np.cumsum(market.action_space.nvec)[:-1]:
            policy.action_net.bias[offset] = 1000
    policy.set_training_mode(False)
    checkpoint_root = tmp_path / "checkpoints"
    checkpoint = checkpoint_root / condition / f"seed{training_seed}"
    checkpoint.mkdir(parents=True)
    policy.save(checkpoint / "model.zip")
    (checkpoint / "config.yaml").write_text(yaml.safe_dump(dump_config(cfg)))
    (checkpoint / "train.json").write_text(json.dumps(dict(algorithm="ippo", condition=cfg.condition,
                                                         seed=training_seed, n_buyers=cfg.n_buyers)))
    _evaluate(cfg, checkpoint, seeds, policy, training_seed)
    fake = FakeLLMClient([json.dumps(dict(buy=None, rating=None, gossip=None, gossip_quality=None))])

    def chat(client, messages, json_mode=False):
        overlap.wait()
        response = fake.chat(messages, json_mode)
        client.usage.record(response.prompt_tokens, response.completion_tokens, False)
        return response

    monkeypatch.setattr(OpenAICompatClient, "chat", chat)
    revision, version = "1" * 40, "0.17.1"
    monkeypatch.setenv("HMARKET_MODEL_REVISION", revision)
    monkeypatch.setenv("HMARKET_VLLM_VERSION", version)
    pilot_config = tmp_path / "pilot.yaml"
    pilot_config.write_text(yaml.safe_dump(dict(checkpoint_root=str(checkpoint_root), training_seed=0,
                                                focal_buyer=0, eval_seeds="200" if study_task is None else "201", llm={},
                                                full_study=dict(training_seeds="0..4", eval_seeds="200..201"),
                                                model_revision=revision, vllm_version=version)))
    out = tmp_path / "pilot"
    selection = ["--condition", condition] if study_task is None else ["--study-task", str(study_task)]
    selection += ["--workers", str(workers)]
    main(["--config", str(pilot_config), *selection, "--out", str(out)])
    run = out / condition
    if study_task is not None:
        run = run / f"seed{training_seed}"
    with (checkpoint / "eval.csv").open() as f:
        trainer_rows = list(csv.DictReader(f))
    with (run / "eval.csv").open() as f:
        pilot_rows = list(csv.DictReader(f))
    market.reset(seed)
    assert [int(row["seed"]) for row in pilot_rows] == seeds
    for trainer, pilot in zip(trainer_rows, pilot_rows, strict=True):
        assert pilot["training_seed"] == str(training_seed)
        for key in market.summary():
            assert pilot[f"ippo_{key}"] == trainer[key]
    pilot = pilot_rows[0]
    assert pilot["ippo_focal_purchases"] == "1"
    assert pilot["llm_focal_purchases"] == "0"
    assert pilot["delta_purchases"] == "-1"

    def events(arm):
        return list(read_events(run / arm / f"seed{seed}" / "events.jsonl.gz"))

    peers = [[e for e in events(arm) if e["type"] == "purchase" and e["buyer"] != 0]
             for arm in ("ippo", "llm")]
    # Removing one purchase shifts the hidden stock draws, not the peers' purchase attempts.
    assert [e["buyer"] for e in peers[0]] == [e["buyer"] for e in peers[1]]
    assert peers[0]
    assert [e["status"] for e in events("llm") if e["type"] == "llm_decision"] == [
        "ok", "skipped_no_legal_actions"]
    metadata = json.loads((run / "metadata.json").read_text())
    assert metadata["model_revision"] == revision
    assert metadata["vllm_version"] == version
    assert metadata["policy_sha256"] == hashlib.sha256((checkpoint / "model.zip").read_bytes()).hexdigest()
    usage = json.loads((run / "usage.json").read_text())
    assert usage["total"]["calls"] == len(seeds)
    assert {int(k): entry["calls"] for k, entry in usage["by_seed"].items()} == dict.fromkeys(seeds, 1)
    with pytest.raises(SystemExit, match="2"):
        main(["--config", str(pilot_config), *selection, "--out", str(out)])
    monkeypatch.setenv("HMARKET_MODEL_REVISION", "2" * 40)
    rejected = tmp_path / "wrong_revision"
    with pytest.raises(SystemExit, match="2"):
        main(["--config", str(pilot_config), *selection, "--out", str(rejected)])
    assert not rejected.exists()
