"""Evaluate one focal LLM buyer against the same frozen shopping IPPO checkpoint."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import re

from openai import APIError
from stable_baselines3.common.policies import ActorCriticPolicy
import torch
import yaml

from hmarket.events.writer import EventWriter, read_events
from hmarket.llm.client import OpenAICompatClient
from hmarket.shopping.config import CONDITIONS, ShopConfig, dump_config, load_config
from hmarket.shopping.llm_buyer import ShoppingLLMBuyer
from hmarket.shopping.market import ShoppingMarket
from hmarket.sim.config import LLMConfig
from hmarket.train.evaluate import parse_seeds


def _load_checkpoint(path: Path, condition: str, training_seed: int, focal: int) -> ShopConfig:
    config_path = path / "config.yaml"
    cfg = load_config(config_path, condition)
    if yaml.safe_load(config_path.read_text()) != dump_config(cfg):
        raise ValueError(f"{config_path} is not the resolved config for {condition}")
    train = json.loads((path / "train.json").read_text())
    expected = dict(algorithm="ippo", condition=condition, seed=training_seed, n_buyers=cfg.n_buyers)
    if any(train.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{path / 'train.json'} does not describe the requested IPPO checkpoint")
    if cfg.n_buyers != 20 or not 0 <= focal < cfg.n_buyers:
        raise ValueError("pilot requires a 20-buyer checkpoint and a valid focal slot")
    if not (path / "model.zip").is_file():
        raise FileNotFoundError(path / "model.zip")
    return cfg


def _focal_metrics(path: Path, cfg: ShopConfig, focal: int) -> dict:
    metrics = dict(focal_reward=0.0, focal_spending=0.0, focal_filled_slots=0,
                   focal_potential_slots=cfg.needs_per_buyer * cfg.cycles, focal_purchases=0,
                   focal_failed_purchases=0, focal_ratings=0, focal_gossip_reports=0,
                   focal_gossip_lies=0)
    full_lists = 0
    for event in read_events(path):
        kind = event["type"]
        if kind == "cycle_end":
            filled = event["filled"][focal]
            metrics["focal_reward"] += event["rewards"][focal]
            metrics["focal_spending"] += event["spending"][focal]
            metrics["focal_filled_slots"] += filled
            full_lists += filled == cfg.needs_per_buyer
        elif event.get("buyer") == focal:
            if kind == "purchase":
                metrics["focal_purchases"] += 1
                metrics["focal_failed_purchases"] += not event["filled"]
            elif kind == "rating":
                metrics["focal_ratings"] += 1
            elif kind == "gossip_send":
                metrics["focal_gossip_reports"] += 1
                metrics["focal_gossip_lies"] += event["is_lie"]
    metrics["focal_full_list_rate"] = full_lists / cfg.cycles
    metrics["focal_fill_rate"] = metrics["focal_filled_slots"] / metrics["focal_potential_slots"]
    return metrics


@torch.inference_mode()
def _run_arm(cfg: ShopConfig, policy: ActorCriticPolicy, seed: int, focal: int,
             path: Path, buyer: ShoppingLLMBuyer | None = None) -> dict:
    with torch.random.fork_rng(devices=[]), EventWriter(path) as writer:
        torch.default_generator.manual_seed(seed)
        market = ShoppingMarket(cfg, writer=writer)
        obs = market.reset(seed)
        for tick in range(cfg.episode_turns):
            dist = policy.get_distribution(torch.from_numpy(obs))
            actions = dist.get_actions(deterministic=False).numpy()
            if buyer is not None:
                event = {"type": "llm_decision", "tick": tick, "buyer": focal,
                         "cycle": tick // (cfg.shopping_turns + cfg.report_turns)}
                try:
                    decision = buyer.act(obs[focal])
                except APIError as exc:
                    writer.write({**event, "status": "transport_error", "error": type(exc).__name__,
                                  "status_code": getattr(exc, "status_code", None)})
                    raise
                status = ("skipped_no_legal_actions" if decision.response is None
                          else "invalid_response" if decision.errors else "ok")
                writer.write({**event, "status": status, "errors": decision.errors,
                              "response": decision.response, "action": decision.action.tolist()})
                actions[focal] = decision.action
            obs, _, done = market.step(actions)
            if done:
                break
    return {**market.summary(), **_focal_metrics(path, cfg, focal)}


def _run_condition(cfg: ShopConfig, checkpoint: Path, out: Path, seeds: list[int],
                   training_seed: int, focal: int, llm: LLMConfig, model_revision: str | None,
                   vllm_version: str | None) -> None:
    policy_path = checkpoint / "model.zip"
    with policy_path.open("rb") as f:
        policy_sha256 = hashlib.file_digest(f, "sha256").hexdigest()
    policy = ActorCriticPolicy.load(policy_path, device="cpu")
    policy.set_training_mode(False)
    out.mkdir(parents=True)
    # Don't replay cached responses across server runs, even for the same model revision.
    client = OpenAICompatClient(replace(llm, cache_dir=str(out / ".llm_cache")))
    buyer = ShoppingLLMBuyer(cfg, client)
    (out / "config.yaml").write_text(yaml.safe_dump(dump_config(cfg), sort_keys=False))
    metadata = dict(condition=cfg.condition, training_seed=training_seed, eval_seeds=seeds,
                    focal_buyer=focal, policy_path=str(policy_path.resolve()), policy_sha256=policy_sha256,
                    policy_device="cpu", torch_version=str(torch.__version__), model=llm.model,
                    model_revision=model_revision, vllm_version=vllm_version,
                    llm=asdict(client.cfg))
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    usage_by_seed = {}
    try:
        with (out / "eval.csv").open("x", newline="") as f:
            writer = None
            for seed in seeds:
                ippo_path = out / "ippo" / f"seed{seed}" / "events.jsonl.gz"
                llm_path = out / "llm" / f"seed{seed}" / "events.jsonl.gz"
                baseline = _run_arm(cfg, policy, seed, focal, ippo_path)
                before = client.usage.to_dict()
                try:
                    treatment = _run_arm(cfg, policy, seed, focal, llm_path, buyer)
                finally:
                    usage_by_seed[seed] = {k: v - before[k] for k, v in client.usage.to_dict().items()}
                row = {"seed": seed, "condition": cfg.condition, "training_seed": training_seed,
                       "focal_buyer": focal, **{f"ippo_{k}": v for k, v in baseline.items()},
                       **{f"llm_{k}": v for k, v in treatment.items()},
                       **{f"delta_{k}": treatment[k] - v for k, v in baseline.items()}}
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
    finally:
        (out / "usage.json").write_text(json.dumps({"total": client.usage.to_dict(),
                                                  "by_seed": usage_by_seed}, indent=2) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, action="append")
    parser.add_argument("--eval-seeds", metavar="RANGE_OR_LIST")
    parser.add_argument("--out", type=Path, default=Path("results/train/shopping_llm"))
    args = parser.parse_args(argv)
    conditions = args.condition if args.condition is not None else CONDITIONS
    try:
        raw = yaml.safe_load(args.config.read_text())
        if not isinstance(raw, dict):
            raise ValueError("pilot config must be a YAML mapping")
        checkpoint_root = Path(raw["checkpoint_root"])
        training_seed, focal = raw["training_seed"], raw["focal_buyer"]
        if type(training_seed) is not int or training_seed < 0 or type(focal) is not int:
            raise ValueError("training_seed must be nonnegative and focal_buyer must be an integer")
        seeds = parse_seeds(args.eval_seeds if args.eval_seeds is not None else raw["eval_seeds"])
        if not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= s < 10_000 for s in seeds):
            raise ValueError("eval seeds must be distinct integers from 0 through 9999")
        if len(set(conditions)) != len(conditions):
            raise ValueError("conditions must be distinct")
        llm = LLMConfig(**raw["llm"])
        revision = raw["model_revision"]
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("model_revision must be a 40-character Hugging Face commit SHA")
        actual_revision = os.environ.get("HMARKET_MODEL_REVISION")
        version = os.environ.get("HMARKET_VLLM_VERSION")
        if actual_revision is not None and actual_revision != revision:
            raise ValueError("served model revision differs from the configured revision")
        if version is not None and version != raw["vllm_version"]:
            raise ValueError("serving vLLM version differs from the configured version")
        runs = []
        for condition in conditions:
            out = args.out / condition
            if out.exists():
                raise FileExistsError(f"{out} exists; choose a fresh output directory")
            checkpoint = checkpoint_root / condition / f"seed{training_seed}"
            cfg = _load_checkpoint(checkpoint, condition, training_seed, focal)
            runs.append((cfg, checkpoint, out))
    except (OSError, ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    torch.set_num_threads(1)
    for cfg, checkpoint, out in runs:
        _run_condition(cfg, checkpoint, out, seeds, training_seed, focal, llm, actual_revision, version)
        print(f"Evaluation: {out / 'eval.csv'}", flush=True)


if __name__ == "__main__":
    main()
