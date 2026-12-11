"""Cross frozen joint-IPPO buyers and sellers with their rule-based counterparts."""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from statistics import mean

from hmarket.metrics.load import load_run
from hmarket.metrics.market import realized_surplus
from hmarket.run import run_simulation
from hmarket.sim.config import config_hash, load_config
from hmarket.train.evaluate import parse_seeds
from hmarket.train.policy_agent import PolicyAgent, load_policy

_METRICS = ("n_purchases", "realized_surplus", "buyer_surplus", "seller_profit_mean", "mean_price_paid")


def _market_metrics(path: Path) -> dict:
    run = load_run(path)
    purchases = run.of("purchase")
    profit = sum(p["price"] - p["cost"] for p in purchases)
    surplus = realized_surplus(run)
    return dict(n_purchases=len(purchases), realized_surplus=surplus,
                buyer_surplus=surplus - profit, seller_profit_mean=profit / len(run.sellers),
                mean_price_paid=mean(p["price"] for p in purchases) if purchases else float("nan"))


def _evaluate(source: Path, out: Path, requested: list[int] | None) -> None:
    source_eval = source / "eval"
    provenance = json.loads((source_eval / "eval_summary.json").read_text())
    cfg = load_config(source / "ippo" / "config.yaml")
    if config_hash(cfg) != provenance["config_hash"] or provenance["deterministic"]:
        raise ValueError("saved comparison must use the checkpoint config and sampled actions")
    with (source_eval / "eval.csv").open() as f:
        rows = {int(row["seed"]): row for row in csv.DictReader(f)}
    seeds = provenance["seeds"] if requested is None else requested
    if not seeds or len(seeds) != len(set(seeds)) or not set(seeds) <= rows.keys():
        raise ValueError("evaluation seeds must be distinct and present in the saved joint comparison")

    buyers = tuple(f"b{i:02d}" for i in range(cfg.buyers.n))
    sellers = tuple(f"s{i}" for i in range(cfg.sellers.n))
    if set(buyers + sellers) != set(provenance["agents"]):
        raise ValueError("saved comparison must replace every buyer and seller")
    arms = {
        "ippo_buyers": (buyers, "model.zip", "model"),
        "ippo_sellers": (sellers, "seller_model.zip", "seller_model"),
    }
    models = {}
    for arm, (_, filename, key) in arms.items():
        path = source / "ippo" / filename
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != provenance[key]["sha256"]:
                raise ValueError(f"{path} differs from the checkpoint in the saved comparison")
        models[arm] = load_policy(path)

    out.mkdir(parents=True)
    (out / "metadata.json").write_text(json.dumps({
        "source": str(source.resolve()), "eval_seeds": seeds, "saved_comparison": provenance,
        "learned_agents": {arm: agents for arm, (agents, _, _) in arms.items()},
    }, indent=2) + "\n")
    variants = ("rules", *arms, "joint_ippo")
    fields = ["seed", "n_ticks", *(f"{arm}_{metric}" for arm in variants for metric in _METRICS)]
    with (out / "eval.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for seed in seeds:
            base = rows[seed]
            row = {"seed": seed, "n_ticks": base["n_ticks"]}
            for arm, suffix in (("rules", "lever"), ("joint_ippo", "policy")):
                row.update({f"{arm}_{k}": base[f"{k}_{suffix}"] or "nan" for k in _METRICS})
            market = replace(cfg, seed=seed)
            for arm, (agents, _, _) in arms.items():
                def factory(spec, rng, model=models[arm]):
                    return PolicyAgent(spec, rng, model, market)

                path = run_simulation(market, out / arm, compress=True,
                                      agent_overrides=dict.fromkeys(agents, factory))
                row.update({f"{arm}_{k}": v for k, v in _market_metrics(path).items()})
            writer.writerow(row)
            f.flush()
    print(f"Cross-play results: {out / 'eval.csv'}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition")
    parser.add_argument("--seed", type=int, required=True, help="joint IPPO training seed")
    parser.add_argument("--eval-seeds", help="optional subset of archived market seeds (range or list)")
    parser.add_argument("--input", type=Path, default=Path("results/train/ablation_ippo_joint"))
    parser.add_argument("--out", type=Path, default=Path("results/train/ablation_ippo_cross_play"))
    args = parser.parse_args(argv)
    sub = Path(args.condition) / f"seed{args.seed}"
    seeds = parse_seeds(args.eval_seeds) if args.eval_seeds is not None else None
    _evaluate(args.input / sub, args.out / sub, seeds)


if __name__ == "__main__":
    main()
