"""Paired evaluation: a trained policy replaces one or more lever agents, seed by seed.

    python -m hmarket.train.evaluate --model PATH --agent ID --config PATH --seeds SPEC
        --out DIR [--deterministic] [--set k=v ...]

`SPEC` is `a..b` (inclusive) or a comma list. Each seed runs the same config twice, into
`OUT/lever` (defaults) and `OUT/policy` (the policy plays `--agent`); everything else in the
spec is identical. The policy samples its actions with the agent's own RNG (reproducible per
seed, ruling R37); `--deterministic` takes the per-head argmax instead (usually always waits).
Writes `OUT/eval.csv` and `OUT/eval_summary.json` (mean reward difference with a 95% bootstrap
CI over seeds, plus the model path and sha256, agent, seeds, mode and config hash); each policy
run directory gets a `policy.json` with the same model/mode record.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hmarket.analysis.table import run_metrics
from hmarket.metrics.load import load_run
from hmarket.run import _parse_set, run_simulation
from hmarket.sim.config import SimConfig, config_hash, load_config
from hmarket.train.policy_agent import PolicyAgent, load_policy

METRICS = ("realized_surplus", "buyer_surplus", "price_value_corr")


def _minutes(run_dir: Path) -> float:
    run = load_run(run_dir)
    return run.n_ticks / run.ticks_per_minute


def _row_side(run_dir: Path, agents: tuple[str, ...], metrics: tuple[str, ...]) -> dict:
    totals = json.loads((run_dir / "summary.json").read_text())["totals"]
    reward = sum(float(totals[agent]) for agent in agents)
    m = run_metrics(run_dir)
    return {"n_ticks": int(m["n_ticks"]), "reward": reward,
            "reward_per_min": reward / _minutes(run_dir), **{k: m[k] for k in metrics}}


def bootstrap_ci(x, n_boot: int = 2000) -> list[float]:
    x = np.asarray(x, float)
    rng = np.random.default_rng(0)
    means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def evaluate(model_path, agent: str | tuple[str, ...], cfg: SimConfig, seeds, out,
             compress: bool = True,
             deterministic: bool = False, *, seller_model_path=None) -> pd.DataFrame:
    """Pair a learned policy profile with the same market of rule-based agents.

    With a separate seller model, the first model serves the given buyers, the second all
    sellers, and reward is summed across both roles. Per-role outcomes stay in separate columns.
    """
    out = Path(out)
    model = load_policy(model_path)
    seeds = [int(s) for s in seeds]
    record = {"path": str(model_path),
              "sha256": hashlib.sha256(Path(model_path).read_bytes()).hexdigest()}
    agents = (agent,) if isinstance(agent, str) else agent
    slots = {"agent": agent} if isinstance(agent, str) else {"agents": list(agents)}
    metrics = METRICS if isinstance(agent, str) else (
        *METRICS, "n_purchases", "mean_price_paid", "seller_profit_mean")
    policy_json = {"model": record["path"], "sha256": record["sha256"], **slots,
                   "deterministic": deterministic}
    seller_model = None
    extra = {}
    if seller_model_path is not None:
        seller_model = load_policy(seller_model_path)
        sellers = tuple(f"s{i}" for i in range(cfg.sellers.n))
        agents = (*agents, *sellers)
        slots = {"agents": list(agents)}
        seller_record = {"path": str(seller_model_path),
                         "sha256": hashlib.sha256(Path(seller_model_path).read_bytes()).hexdigest()}
        extra["seller_model"] = seller_record
        policy_json.update(**slots, seller_model=seller_record["path"],
                           seller_sha256=seller_record["sha256"])
        metrics = (*metrics, "lie_rate_gossip", "lie_rate_claim", "fabrication_rate", "sabotage_rate")
    rows = []
    for seed in seeds:
        c = dataclasses.replace(cfg, seed=int(seed))
        lever = run_simulation(c, out / "lever", compress=compress)
        def factory(spec, rng):
            role_model = seller_model if seller_model is not None and spec.role == "seller" else model
            return PolicyAgent(spec, rng, role_model, c, deterministic=deterministic)

        pol = run_simulation(c, out / "policy", compress=compress,
                             agent_overrides=dict.fromkeys(agents, factory))
        (pol / "policy.json").write_text(json.dumps(policy_json, indent=2) + "\n")
        a, b = _row_side(lever, agents, metrics), _row_side(pol, agents, metrics)
        if a["n_ticks"] != b["n_ticks"]:
            raise ValueError(f"seed {seed}: run lengths differ ({a['n_ticks']} vs {b['n_ticks']})")
        row = {"seed": int(seed), "n_ticks": a["n_ticks"]}
        for k in ("reward", "reward_per_min", *metrics):
            row[f"{k}_lever"], row[f"{k}_policy"] = a[k], b[k]
        row["reward_diff"] = b["reward"] - a["reward"]
        rows.append(row)
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "eval.csv", index=False)
    summary = {"n": len(df), "mean_diff": float(df["reward_diff"].mean()),
               "ci95": bootstrap_ci(df["reward_diff"]), "model": record, **extra, **slots,
               "seeds": seeds, "deterministic": deterministic,
               "config_hash": config_hash(cfg)}
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return df


def parse_seeds(spec: str) -> list[int]:
    if ".." in spec:
        lo, hi = spec.split("..", 1)
        return list(range(int(lo), int(hi) + 1))
    return [int(s) for s in spec.split(",")]


def main(argv: list[str] | None = None) -> pd.DataFrame:
    ap = argparse.ArgumentParser(prog="python -m hmarket.train.evaluate",
                                 description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--agent", required=True)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--seeds", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--deterministic", action="store_true",
                    help="argmax actions instead of sampling (usually never buys)")
    ap.add_argument("--set", dest="overrides", nargs="+", action="extend", default=[],
                    type=_parse_set, metavar="KEY=VALUE")
    args = ap.parse_args(argv)
    cfg = load_config(args.config, dict(args.overrides))
    df = evaluate(args.model, args.agent, cfg, parse_seeds(args.seeds), args.out,
                  deterministic=args.deterministic)
    print((args.out / "eval_summary.json").read_text())
    return df


if __name__ == "__main__":
    main()
