"""Shared-policy IPPO: every buyer learns from its own observations and rewards."""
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

CONDITIONS = ("r1_no_comm", "r2_ratings", "r3_gossip")
_GAMMA, _GAE_LAMBDA = 0.99, 0.95


def _advantages(rewards, values, trajectories):
    """GAE discounts between a buyer's own decisions, never between buyers."""
    advantages = np.empty_like(values)
    for rows in trajectories:
        next_value = gae = 0.0
        for i in reversed(rows):
            delta = float(rewards[i]) + _GAMMA * next_value - float(values[i])
            gae = delta + _GAMMA * _GAE_LAMBDA * gae
            advantages[i] = gae
            next_value = float(values[i])
    return advantages


@torch.inference_mode()
def _episode(env, actor, table, seed):
    obs, infos = env.reset(seed=seed)
    capacity = env.engine.n_ticks * len(env.agents)
    features = np.empty((capacity, actor.observation_space.shape[0]), dtype=np.float32)
    actions = np.empty((capacity, len(table.nvec)), dtype=np.int64)
    values, log_probs = np.empty((2, capacity), dtype=np.float32)
    rewards = np.zeros(capacity, dtype=np.float32)
    history = {a: [] for a in env.agents}
    offset = 0
    while env.agents:
        awake = [a for a, info in infos.items() if info["awake"]]
        end = offset + len(awake)
        decisions = {}
        if awake:
            batch = features[offset:end]
            for row, a in enumerate(awake, start=offset):
                features[row] = obs[a]
                history[a].append(row)
            action, value, log_prob = actor(torch.from_numpy(batch))
            actions[offset:end] = action.numpy()
            values[offset:end] = value.flatten().numpy()
            log_probs[offset:end] = log_prob.numpy()
            decisions = {a: table.to_env(action) for a, action in zip(awake, actions[offset:end])}
        obs, earned, _, _, infos = env.step(decisions)
        for a, reward in earned.items():
            if reward:
                # Buyers in these posted-price conditions only earn after taking an action.
                rewards[history[a][-1]] += reward
        offset = end
    section = slice(offset)
    values = values[section]
    advantages = _advantages(rewards[section], values, history.values())
    return (features[section], actions[section], log_probs[section], advantages,
            values + advantages), float(rewards[:offset].sum())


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
               *, tensorboard: bool = False):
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
    env = MarketParallelEnv(cfg, list(buyers))
    table = ActionTable("buyer", cfg)
    # SB3 supplies the same network, action distribution, optimizer, and checkpoint format as PPO.
    # Its standard collector cannot represent buyers that wake at different ticks.
    model = PPO("MlpPolicy", SingleAgentEnv(cfg, buyers[0]), seed=seed, device=device,
                n_epochs=4, batch_size=256)
    # Small inference batches stay on CPU alongside the simulator; CUDA does the updates.
    actor = (copy.deepcopy(model.policy).to("cpu") if model.device.type == "cuda"
             else model.policy)
    market_rng, batch_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    out.mkdir(parents=True)
    (out / "config.yaml").write_text(yaml.safe_dump(dump_config(cfg), sort_keys=False))
    start = time.perf_counter()
    target = decisions_per_buyer * len(buyers)
    decisions, episode_rewards = 0, []
    writer_context = (writer_cls(str(out / "tensorboard"), flush_secs=15)
                      if writer_cls is not None else nullcontext())
    with writer_context as writer:
        while decisions < target:
            actor.set_training_mode(False)
            batch, reward = _episode(env, actor, table, int(market_rng.integers(10_000, 2**31)))
            if len(batch[0]) == 0:
                continue
            stats = _update(model, batch, batch_rng, log_metrics=writer is not None)
            if actor is not model.policy:
                actor.load_state_dict(model.policy.state_dict())
            decisions += len(batch[0])
            episode_rewards.append(reward)
            report = len(episode_rewards) == 1 or len(episode_rewards) % 25 == 0
            if writer is not None or report:
                rate = decisions / (time.perf_counter() - start)
            if writer is not None:
                writer.add_scalar("rollout/mean_buyer_reward", reward / len(buyers), decisions)
                writer.add_scalar("speed/decisions_per_second", rate, decisions)
                for name, value in zip(("policy_loss", "value_loss", "entropy", "approx_kl"), stats):
                    writer.add_scalar(f"ppo/{name}", value, decisions)
            if report:
                print(f"{decisions:,}/{target:,} decisions; {rate:,.0f} decisions/s", flush=True)
    model.num_timesteps = decisions
    model.save(out / "model.zip")
    result = {"algorithm": "ippo", "buyers": list(buyers), "seed": seed,
              "device": str(model.device), "rollout_device": "cpu",
              "torch_version": str(torch.__version__), "decisions": decisions,
              "target_decisions_per_buyer": decisions_per_buyer,
              "wall_time_s": time.perf_counter() - start, "episode_rewards": episode_rewards}
    (out / "train.json").write_text(json.dumps(result, indent=2) + "\n")
    return buyers


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--decisions-per-buyer", type=int, default=1_000_000)
    parser.add_argument("--eval-seeds", default="200..219")
    parser.add_argument("--tensorboard", action="store_true",
                        help="write live training scalars to the run's ippo/tensorboard directory")
    parser.add_argument("--out", type=Path, default=Path("results/train/ablation_ippo"))
    args = parser.parse_args(argv)
    eval_seeds = parse_seeds(args.eval_seeds)
    if args.decisions_per_buyer <= 0 or args.seed < 0:
        parser.error("--decisions-per-buyer must be positive and --seed nonnegative")
    if (not eval_seeds or len(set(eval_seeds)) != len(eval_seeds)
            or any(not 0 <= s < 10_000 for s in eval_seeds)):
        parser.error("--eval-seeds must be distinct integers from 0 through 9999")
    base = load_config("configs/base.yaml")
    study = yaml.safe_load(Path("configs/studies/ablation_200.yaml").read_text())
    cfg, = plan_study(base, {"name": "ablation_ippo", "seeds": [base.seed],
                            "conditions": {args.condition: study["conditions"][args.condition]}})
    out = args.out / args.condition / f"seed{args.seed}"
    print(f"IPPO {args.condition} seed {args.seed} on {args.device}", flush=True)
    buyers = train_ippo(cfg, out / "ippo", args.decisions_per_buyer, args.seed, args.device,
                        tensorboard=args.tensorboard)
    evaluate(out / "ippo/model.zip", buyers, cfg, eval_seeds, out / "eval")
    print(f"Paired results: {out / 'eval/eval.csv'}", flush=True)


if __name__ == "__main__":
    main()
