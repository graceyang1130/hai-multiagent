"""Train and evaluate shared-policy IPPO buyers in the shopping-list market.

The saved model.zip is an SB3 ActorCriticPolicy checkpoint (load with
ActorCriticPolicy.load), not an SB3 PPO collector checkpoint.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import TYPE_CHECKING

import numpy as np
import torch
import yaml

from hmarket.events.writer import EventWriter
from hmarket.run import _parse_set
from hmarket.shopping.config import CONDITIONS, ShopConfig, dump_config, load_config
from hmarket.shopping.market import ShoppingMarket
from hmarket.train.evaluate import parse_seeds

if TYPE_CHECKING:
    from stable_baselines3.common.policies import ActorCriticPolicy

_GAMMA, _GAE_LAMBDA = 1.0, 0.95
_TRAIN_SEED_MIN = 10_000
_PPO_METRICS = ("policy_loss", "value_loss", "entropy", "approx_kl")


@dataclass
class _Learner:
    """Policy and optimizer settings used by the shared IPPO update."""

    policy: ActorCriticPolicy
    n_epochs: int = 4
    batch_size: int = 256
    vf_coef: float = 0.5
    ent_coef: float = 0.0
    max_grad_norm: float = 0.5

    @property
    def device(self) -> torch.device:
        return self.policy.device


class _Rollout:
    """One complete episode, with time on axis 0 and independent buyers on axis 1."""

    def __init__(self, cfg: ShopConfig, market: ShoppingMarket):
        shape = (cfg.episode_turns, cfg.n_buyers)
        self.features = np.empty((*shape, *market.observation_space.shape), dtype=np.float32)
        self.actions = np.empty((*shape, *market.action_space.shape), dtype=np.int64)
        self.rewards, self.values, self.log_probs, self.advantages, self.returns = np.empty(
            (5, *shape), dtype=np.float32
        )

    @torch.inference_mode()
    def collect(self, market: ShoppingMarket, policy: ActorCriticPolicy, seed: int) -> float:
        policy.set_training_mode(False)
        obs = market.reset(seed)
        for t, features in enumerate(self.features):
            features[:] = obs
            actions, values, log_probs = policy(torch.from_numpy(features))
            self.actions[t] = actions.numpy()
            self.values[t] = values.flatten().numpy()
            self.log_probs[t] = log_probs.numpy()
            obs, self.rewards[t], _ = market.step(self.actions[t])
        return float(self.rewards.sum(dtype=np.float64))

    def batch(self) -> tuple[np.ndarray, ...]:
        # Only successive turns of the same buyer enter its GAE; the final turn is terminal.
        self.advantages[-1] = self.rewards[-1] - self.values[-1]
        for t in range(len(self.rewards) - 2, -1, -1):
            self.advantages[t] = (self.rewards[t] + _GAMMA * self.values[t + 1] - self.values[t]
                                  + _GAMMA * _GAE_LAMBDA * self.advantages[t + 1])
        np.add(self.values, self.advantages, out=self.returns)
        return (self.features.reshape(-1, self.features.shape[-1]),
                self.actions.reshape(-1, self.actions.shape[-1]), self.log_probs.ravel(),
                self.advantages.ravel(), self.returns.ravel())


def _tensorboard(out: Path, enabled: bool):
    if not enabled:
        return nullcontext()
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise RuntimeError("Install hmarket[tensorboard] to enable TensorBoard logging") from exc
    return SummaryWriter(str(out / "tensorboard"), flush_secs=15)


def _train(cfg: ShopConfig, out: Path, seed: int, decisions_per_buyer: int,
           tensorboard: bool) -> ActorCriticPolicy:
    from stable_baselines3.common.policies import ActorCriticPolicy

    from hmarket.train.ippo import _update

    seed_source = np.random.SeedSequence(seed)
    market_rng, batch_rng = (np.random.default_rng(s) for s in seed_source.spawn(2))
    torch_seed = int(seed_source.generate_state(1, dtype=np.uint64)[0])
    market = ShoppingMarket(cfg)
    rollout = _Rollout(cfg, market)
    training_seeds, episode_rewards = [], []
    decisions = 0
    target = decisions_per_buyer * cfg.n_buyers
    episode_decisions = cfg.episode_turns * cfg.n_buyers
    start = time.perf_counter()
    with torch.random.fork_rng(devices=[]), _tensorboard(out, tensorboard) as writer:
        torch.default_generator.manual_seed(torch_seed)
        learner = _Learner(ActorCriticPolicy(market.observation_space, market.action_space,
                                            lr_schedule=lambda _: 3e-4))
        while decisions < target:
            market_seed = int(market_rng.integers(_TRAIN_SEED_MIN, 2**31))
            reward = rollout.collect(market, learner.policy, market_seed)
            stats = _update(learner, rollout.batch(), batch_rng, log_metrics=writer is not None)
            training_seeds.append(market_seed)
            episode_rewards.append(reward)
            decisions += episode_decisions
            report = len(episode_rewards) == 1 or len(episode_rewards) % 25 == 0
            if writer is not None or report:
                rate = decisions / (time.perf_counter() - start)
            if writer is not None:
                writer.add_scalar("rollout/mean_buyer_reward", reward / cfg.n_buyers, decisions)
                writer.add_scalar("speed/decisions_per_second", rate, decisions)
                for name, value in zip(_PPO_METRICS, stats):
                    writer.add_scalar(f"ppo/{name}", value, decisions)
            if report:
                print(f"{decisions:,}/{target:,} buyer decisions; {rate:,.0f} decisions/s",
                      flush=True)
    learner.policy.set_training_mode(False)
    learner.policy.save(out / "model.zip")
    result = {
        "algorithm": "ippo", "condition": cfg.condition, "seed": seed, "n_buyers": cfg.n_buyers,
        "device": str(learner.device), "torch_version": str(torch.__version__),
        "gamma": _GAMMA, "gae_lambda": _GAE_LAMBDA, "decisions": decisions,
        "decisions_per_buyer": decisions // cfg.n_buyers,
        "target_decisions_per_buyer": decisions_per_buyer, "training_seeds": training_seeds,
        "wall_time_s": time.perf_counter() - start, "episode_rewards": episode_rewards,
    }
    (out / "train.json").write_text(json.dumps(result, indent=2) + "\n")
    return learner.policy


@torch.inference_mode()
def _evaluate(cfg: ShopConfig, out: Path, seeds: list[int], policy: ActorCriticPolicy | None,
              training_seed: int | None) -> None:
    mode = "oracle_calibration" if policy is None else "stochastic_policy"
    event_root = out if policy is None else out / "policy"
    rows = []
    rng_context = nullcontext() if policy is None else torch.random.fork_rng(devices=[])
    with rng_context:
        for seed in seeds:
            if policy is not None:
                # Pair policy sampling as well as market seeds across treatment runs.
                torch.default_generator.manual_seed(seed)
            with EventWriter(event_root / f"seed{seed}" / "events.jsonl.gz") as writer:
                market = ShoppingMarket(cfg, writer=writer)
                obs = market.reset(seed)
                done = False
                while not done:
                    if policy is None:
                        actions = market.oracle_actions()
                    else:
                        dist = policy.get_distribution(torch.from_numpy(obs))
                        actions = dist.get_actions(deterministic=False).numpy()
                    obs, _, done = market.step(actions)
                rows.append({"seed": seed, "condition": cfg.condition, "mode": mode,
                             "training_seed": training_seed, **market.summary()})
    with (out / "eval.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--seed", type=int, help="training seed (required unless --oracle-only)")
    parser.add_argument("--decisions-per-buyer", type=int, default=1_000_000,
                        help="training target; finish the episode that reaches it")
    parser.add_argument("--eval-seeds", default="200..219", metavar="RANGE_OR_LIST",
                        help="held-out seeds as an inclusive range or comma list (default 200..219)")
    parser.add_argument("--out", type=Path, default=Path("results/train/shopping_lists"),
                        help="output root; run directory is CONDITION/seedN or CONDITION/oracle")
    parser.add_argument("--set", dest="overrides", nargs="+", action="extend", default=[],
                        type=_parse_set, metavar="DOTTED.KEY=VALUE")
    parser.add_argument("--tensorboard", action="store_true", help="write live training scalars")
    parser.add_argument("--oracle-only", action="store_true",
                        help="greedy stock/budget calibration with true quality, not a welfare bound")
    args = parser.parse_args(argv)
    try:
        eval_seeds = parse_seeds(args.eval_seeds)
    except ValueError:
        parser.error("--eval-seeds must be an inclusive integer range or comma-separated integers")
    if (not eval_seeds or len(set(eval_seeds)) != len(eval_seeds)
            or any(not 0 <= s < _TRAIN_SEED_MIN for s in eval_seeds)):
        parser.error(f"--eval-seeds must be distinct integers from 0 through {_TRAIN_SEED_MIN - 1}")
    if not args.oracle_only:
        if args.seed is None or args.seed < 0:
            parser.error("training requires a nonnegative --seed")
        if args.decisions_per_buyer <= 0:
            parser.error("--decisions-per-buyer must be positive")
    cfg = load_config(args.config, args.condition, dict(args.overrides))
    out = args.out / cfg.condition / ("oracle" if args.oracle_only else f"seed{args.seed}")
    out.mkdir(parents=True)
    (out / "config.yaml").write_text(yaml.safe_dump(dump_config(cfg), sort_keys=False))

    if args.oracle_only:
        print("Greedy stock/budget calibration with true quality (not a welfare bound)", flush=True)
        policy, training_seed = None, None
    else:
        torch.set_num_threads(1)
        training_seed = args.seed
        print(f"Shopping IPPO {cfg.condition}, training seed {training_seed}", flush=True)
        policy = _train(cfg, out, training_seed, args.decisions_per_buyer, args.tensorboard)
    _evaluate(cfg, out, eval_seeds, policy, training_seed)
    print(f"Evaluation: {out / 'eval.csv'}", flush=True)


if __name__ == "__main__":
    main()
