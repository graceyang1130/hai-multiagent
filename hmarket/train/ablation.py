"""Train and evaluate a separate PPO buyer in each rule-based ablation condition."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from hmarket.sim.config import load_config
from hmarket.sweeps.study import plan_study
from hmarket.train.evaluate import evaluate, parse_seeds
from hmarket.train.ppo import train_ppo

_TRAIN_SEEDS = range(5)
_AGENT = "b00"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", required=True,
                        help="zero-based task indices (range or comma list), five seeds per rung")
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--n-steps", type=int, default=2048, help="PPO rollout size")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--eval-seeds", default="200..219")
    parser.add_argument("--out", type=Path, default=Path("results/train/ablation_ppo"))
    args = parser.parse_args(argv)

    base = load_config("configs/base.yaml")
    study = yaml.safe_load(Path("configs/studies/ablation_200.yaml").read_text())
    conditions = plan_study(base, {**study, "name": "ablation_ppo", "seeds": [base.seed]})
    tasks, eval_seeds = parse_seeds(args.tasks), parse_seeds(args.eval_seeds)
    n_tasks = len(conditions) * len(_TRAIN_SEEDS)
    if not tasks or any(task not in range(n_tasks) for task in tasks):
        parser.error(f"--tasks must select from 0..{n_tasks - 1}")
    if not eval_seeds or len(set(eval_seeds)) != len(eval_seeds):
        parser.error("--eval-seeds must select at least one seed, without duplicates")
    if args.steps <= 0:
        parser.error("--steps must be positive")

    for task in tasks:
        rung, seed_index = divmod(task, len(_TRAIN_SEEDS))
        cfg, seed = conditions[rung], _TRAIN_SEEDS[seed_index]
        out = args.out / cfg.tags["condition"] / f"seed{seed}"
        out.mkdir(parents=True)
        print(f"Training {cfg.tags['condition']} seed {seed}", flush=True)
        train_ppo(cfg, _AGENT, args.steps, out / "ppo", seed=seed,
                  n_steps=args.n_steps, batch_size=args.batch_size, device=args.device)
        evaluate(out / "ppo/model.zip", _AGENT, cfg, eval_seeds, out / "eval")
        print(f"Paired results: {out / 'eval/eval.csv'}", flush=True)


if __name__ == "__main__":
    main()
