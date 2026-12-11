"""Shared-policy IPPO: agents learn from their own observations and rewards."""
from __future__ import annotations

import argparse
import copy
from contextlib import nullcontext
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO

from hmarket.sim.config import SimConfig, dump_config, load_config
from hmarket.sweeps.study import plan_study
from hmarket.train.actions import ActionTable
from hmarket.train.env import SingleAgentEnv
from hmarket.train.evaluate import evaluate, parse_seeds
from hmarket.wrappers.rl_env import MarketParallelEnv

_CONFIGS = Path(__file__).resolve().parents[2] / "configs"
_GAMMA, _GAE_LAMBDA = 0.99, 0.95


def _advantages(rewards, values, trajectories):
    """GAE discounts between an agent's own decisions, never between agents."""
    advantages = np.empty_like(values)
    for rows in trajectories:
        next_value = gae = 0.0
        for i in reversed(rows):
            delta = float(rewards[i]) + _GAMMA * next_value - float(values[i])
            gae = delta + _GAMMA * _GAE_LAMBDA * gae
            advantages[i] = gae
            next_value = float(values[i])
    return advantages


class _Learner:
    def __init__(self, cfg, role, agents, seed, device):
        self.agents = agents
        self.table = ActionTable(role, cfg)
        # Reuse SB3's networks, optimizer and checkpoint format, not its synchronous collector.
        self.model = PPO("MlpPolicy", SingleAgentEnv(cfg, agents[0]), seed=seed, device=device,
                         n_epochs=4, batch_size=256)
        policy = self.model.policy
        # Small inference batches stay on CPU alongside the simulator.
        self.actor = copy.deepcopy(policy).to("cpu") if self.model.device.type == "cuda" else policy
        self.decisions = 0
        self.episode_rewards: list[float] = []


class _Rollout:
    """One market's transitions for one role, with an independent trajectory per agent."""

    def __init__(self, learner, n_ticks):
        self.learner = learner
        capacity = n_ticks * len(learner.agents)
        self.features = np.empty((capacity, learner.actor.observation_space.shape[0]), np.float32)
        self.actions = np.empty((capacity, len(learner.table.nvec)), np.int64)
        self.values, self.log_probs = np.empty((2, capacity), np.float32)
        self.rewards = np.zeros(capacity, np.float32)
        self.history = {a: [] for a in learner.agents}
        self.offset = 0

    def act(self, obs, infos, decisions):
        awake = [a for a in self.history if infos[a]["awake"]]
        if not awake:
            return
        end = self.offset + len(awake)
        rows = slice(self.offset, end)
        for row, a in enumerate(awake, start=self.offset):
            self.features[row] = obs[a]
            self.history[a].append(row)
        action, value, log_prob = self.learner.actor(torch.from_numpy(self.features[rows]))
        self.actions[rows] = action.numpy()
        self.values[rows] = value.flatten().numpy()
        self.log_probs[rows] = log_prob.numpy()
        for a, row in zip(awake, self.actions[rows]):
            decisions[a] = self.learner.table.to_env(row)
        self.offset = end

    def add_rewards(self, earned):
        for a, rows in self.history.items():
            if reward := earned[a]:
                # Sellers can sell while asleep. No seller can sell before listing on its first wake.
                self.rewards[rows[-1]] += reward

    def finish(self):
        rows = slice(self.offset)
        values, rewards = self.values[rows], self.rewards[rows]
        advantages = _advantages(rewards, values, self.history.values())
        batch = (self.features[rows], self.actions[rows], self.log_probs[rows], advantages,
                 values + advantages)
        return batch, float(rewards.sum())


@torch.inference_mode()
def _episode(env, learners, seed):
    obs, infos = env.reset(seed=seed)
    rollouts = {role: _Rollout(learner, env.engine.n_ticks) for role, learner in learners.items()}
    while env.agents:
        decisions = {}
        for rollout in rollouts.values():
            rollout.act(obs, infos, decisions)
        obs, earned, _, _, infos = env.step(decisions)
        for rollout in rollouts.values():
            rollout.add_rewards(earned)
    return {role: rollout.finish() for role, rollout in rollouts.items()}


def _update(model, batch, rng, *, log_metrics=False):
    features, actions, old_log_probs, advantages, returns = (
        torch.as_tensor(x, device=model.device) for x in batch)
    count = len(features)
    policy = model.policy
    policy.set_training_mode(True)
    metrics = torch.zeros(4, device=model.device) if log_metrics else None
    for _ in range(model.n_epochs):
        order = torch.as_tensor(rng.permutation(count), device=model.device)
        for indices in order.split(model.batch_size):
            value, log_prob, entropy = policy.evaluate_actions(features[indices], actions[indices])
            advantage = advantages[indices]
            if len(indices) > 1:
                advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
            log_ratio = log_prob - old_log_probs[indices]
            ratio = log_ratio.exp()
            clipped = torch.clamp(ratio, 0.8, 1.2) * advantage
            actor_loss = -torch.minimum(ratio * advantage, clipped).mean()
            critic_loss = (returns[indices] - value.flatten()).square().mean()
            mean_entropy = entropy.mean()
            loss = actor_loss + model.vf_coef * critic_loss - model.ent_coef * mean_entropy
            if metrics is not None:
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    stats = torch.stack((actor_loss, critic_loss, mean_entropy, approx_kl))
                    metrics.add_(stats, alpha=len(indices))
            policy.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), model.max_grad_norm)
            policy.optimizer.step()
    if metrics is not None:
        return (metrics / (count * model.n_epochs)).tolist()
    return ()


def train_ippo(cfg: SimConfig, out: Path, decisions_per_buyer: int, seed: int, device: str,
               *, tensorboard: bool = False, learn_sellers: bool = False):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for IPPO, but PyTorch cannot access a GPU")
    writer_cls = None
    if tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as exc:
            raise RuntimeError("Install hmarket[tensorboard] to enable TensorBoard logging") from exc
        writer_cls = SummaryWriter
    buyers = tuple(f"b{i:02d}" for i in range(cfg.buyers.n))
    sellers = tuple(f"s{i}" for i in range(cfg.sellers.n)) if learn_sellers else ()
    env = MarketParallelEnv(cfg, [*buyers, *sellers])
    buyer = _Learner(cfg, "buyer", buyers, seed, device)
    learners = {"buyer": buyer}
    if sellers:
        learners["seller"] = _Learner(cfg, "seller", sellers, seed ^ (1 << 31), device)
    market_rng, batch_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    out.mkdir(parents=True)
    (out / "config.yaml").write_text(yaml.safe_dump(dump_config(cfg), sort_keys=False))
    start = time.perf_counter()
    target = decisions_per_buyer * len(buyers)
    writer_context = (writer_cls(str(out / "tensorboard"), flush_secs=15)
                      if writer_cls is not None else nullcontext())
    with writer_context as writer:
        while buyer.decisions < target:
            for learner in learners.values():
                learner.actor.set_training_mode(False)
            batches = _episode(env, learners, int(market_rng.integers(10_000, 2**31)))
            if len(batches["buyer"][0][0]) == 0:
                continue
            for role, learner in learners.items():
                batch, reward = batches[role]
                learner.episode_rewards.append(reward)
                if len(batch[0]) == 0:
                    continue
                stats = _update(learner.model, batch, batch_rng, log_metrics=writer is not None)
                if learner.actor is not learner.model.policy:
                    learner.actor.load_state_dict(learner.model.policy.state_dict())
                learner.decisions += len(batch[0])
                if writer is not None:
                    step = learner.decisions
                    writer.add_scalar(f"rollout/mean_{role}_reward", reward / len(learner.agents), step)
                    prefix = "ppo" if role == "buyer" else "seller_ppo"
                    for name, value in zip(("policy_loss", "value_loss", "entropy", "approx_kl"), stats):
                        writer.add_scalar(f"{prefix}/{name}", value, step)
            report = len(buyer.episode_rewards) == 1 or len(buyer.episode_rewards) % 25 == 0
            if writer is not None or report:
                rate = buyer.decisions / (time.perf_counter() - start)
            if writer is not None:
                writer.add_scalar("speed/decisions_per_second", rate, buyer.decisions)
            if report:
                print(f"{buyer.decisions:,}/{target:,} buyer decisions; {rate:,.0f} decisions/s",
                      flush=True)
    buyer.model.num_timesteps = buyer.decisions
    buyer.model.save(out / "model.zip")
    result = {"algorithm": "ippo", "buyers": list(buyers), "seed": seed,
              "device": str(buyer.model.device), "rollout_device": "cpu",
              "torch_version": str(torch.__version__), "decisions": buyer.decisions,
              "target_decisions_per_buyer": decisions_per_buyer,
              "wall_time_s": time.perf_counter() - start, "episode_rewards": buyer.episode_rewards}
    if sellers:
        seller = learners["seller"]
        seller.model.num_timesteps = seller.decisions
        seller.model.save(out / "seller_model.zip")
        result.update(sellers=list(sellers), seller_decisions=seller.decisions,
                      seller_episode_rewards=seller.episode_rewards)
    (out / "train.json").write_text(json.dumps(result, indent=2) + "\n")
    return buyers


def main(argv=None):
    study = yaml.safe_load((_CONFIGS / "studies" / "ablation_200.yaml").read_text())
    conditions = study["conditions"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", required=True, choices=tuple(conditions))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--decisions-per-buyer", type=int, default=1_000_000)
    parser.add_argument("--eval-seeds", default="200..219")
    parser.add_argument("--tensorboard", action="store_true",
                        help="write live training scalars to the run's ippo/tensorboard directory")
    parser.add_argument("--learn-sellers", action="store_true",
                        help="train both roles and remove the per-minute purchase cap")
    parser.add_argument("--out", type=Path,
                        help="default: results/train/ablation_ippo[_joint]")
    args = parser.parse_args(argv)
    eval_seeds = parse_seeds(args.eval_seeds)
    if args.decisions_per_buyer <= 0 or args.seed < 0:
        parser.error("--decisions-per-buyer must be positive and --seed nonnegative")
    if (not eval_seeds or len(set(eval_seeds)) != len(eval_seeds)
            or any(not 0 <= s < 10_000 for s in eval_seeds)):
        parser.error("--eval-seeds must be distinct integers from 0 through 9999")
    base = load_config(_CONFIGS / "base.yaml")
    study_name = "ablation_ippo_joint" if args.learn_sellers else "ablation_ippo"
    overrides = {**conditions[args.condition]}
    if args.learn_sellers:
        overrides["economy.one_purchase_per_minute"] = False
        response = overrides.get("sellers.levers.responsiveness", {})
        overrides["economy.seller_repricing_enabled"] = not (
            response.get("dist") == "fixed" and response.get("value") == 0)
    cfg, = plan_study(base, {"name": study_name, "seeds": [base.seed],
                            "conditions": {args.condition: overrides}})
    root = args.out if args.out is not None else Path("results/train") / study_name
    out = root / args.condition / f"seed{args.seed}"
    print(f"IPPO {args.condition} seed {args.seed} on {args.device}", flush=True)
    buyers = train_ippo(cfg, out / "ippo", args.decisions_per_buyer, args.seed, args.device,
                        tensorboard=args.tensorboard, learn_sellers=args.learn_sellers)
    seller_model = out / "ippo/seller_model.zip" if args.learn_sellers else None
    evaluate(out / "ippo/model.zip", buyers, cfg, eval_seeds, out / "eval",
             seller_model_path=seller_model)
    print(f"Paired results: {out / 'eval/eval.csv'}", flush=True)


if __name__ == "__main__":
    main()
