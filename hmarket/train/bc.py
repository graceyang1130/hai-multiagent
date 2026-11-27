"""Behavior cloning: fit an SB3 PPO policy to the actions lever agents took in event logs.

Rows come from `load_transitions` (non-held-out runs only); logged decisions are re-encoded by
`to_arrays` and snapped to the `ActionTable` bins. A seeded `val_frac` of the run ids is the
validation set. The saved `model.zip` is a `PPO("MlpPolicy", SingleAgentEnv(...))` model, so it
can initialize PPO training on the same env.

    python -m hmarket.train.bc --runs INDEX_OR_RUN_DIR... --role buyer|seller --config PATH --out DIR
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from hmarket.data.dataset import load_transitions, split, to_arrays
from hmarket.sim.config import SimConfig, config_hash, load_config
from hmarket.train.actions import ActionTable
from hmarket.train.env import SingleAgentEnv


def _encode(df: pd.DataFrame, table: ActionTable, obs_dim: int, max_listings: int):
    """(obs, actions) for the rows of one run (all share one stock/obs size)."""
    arr = to_arrays(df, max_listings)
    if arr["obs"].shape[1] != obs_dim:
        raise ValueError(f"obs_dim mismatch: run {df['run_id'].iloc[0]!r} has "
                         f"{arr['obs'].shape[1]}, training env has {obs_dim}")
    a, stock = arr["action"], int(df["stock"].iloc[0])
    acts = []
    for i in range(len(df)):
        if table.role == "buyer":
            env_a = {k: a[k][i] for k in ("choice", "gossip", "gossip_value", "rate")}
        else:
            env_a = {"price_mult": a["price_mult"][i, :stock],
                     "claim_inflation": a["claim_inflation"][i, :stock],
                     "sabotage": a["sabotage"][i]}
        acts.append(table.from_env(env_a))
    acts = np.stack(acts)
    # from_env does not range-check discrete fields; keep logged actions inside nvec
    return arr["obs"], np.clip(acts, 0, table.nvec - 1)


def _majority_share(acts, role, stock) -> float:
    """Share of the most common class on the head(s) `_loss_acc` scores (mean over the first
    `stock` heads for a seller); NaN with no rows."""
    if not len(acts):
        return float("nan")
    cols = [0] if role == "buyer" else range(stock)
    return float(np.mean([np.bincount(acts[:, c]).max() / len(acts) for c in cols]))


def _loss_acc(policy, obs, acts, role, stock):
    o, a = torch.as_tensor(obs), torch.as_tensor(acts)
    with torch.no_grad():
        loss = -policy.evaluate_actions(o, a)[1].mean().item()
        pred = policy.get_distribution(o).get_actions(deterministic=True)
    hit = (pred == a).float()
    heads = hit[:, 0] if role == "buyer" else hit[:, :stock].mean(1)
    return loss, heads.mean().item()


def train_bc(run_dirs, role: str, cfg: SimConfig, out, epochs: int = 20, batch_size: int = 256,
             lr: float = 1e-3, seed: int = 0, val_frac: float = 0.2) -> dict:
    from stable_baselines3 import PPO
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = SingleAgentEnv(cfg, "b00" if role == "buyer" else "s0")
    model = PPO("MlpPolicy", env, seed=seed, device="cpu")
    table, obs_dim = env.table, int(env.observation_space.shape[0])

    train_df, _ = split(load_transitions([Path(d) for d in run_dirs], roles={role}))
    if train_df.empty:
        raise ValueError(f"no non-held-out {role} rows in the given runs")
    runs = sorted(train_df["run_id"].unique())
    n_val_runs = max(1, round(val_frac * len(runs))) if len(runs) > 1 and val_frac > 0 else 0
    val_runs = set(rng.permutation(runs)[:n_val_runs])
    parts = {"train": ([], []), "val": ([], [])}
    for rid, g in train_df.groupby("run_id", sort=True):
        o, a = _encode(g.reset_index(drop=True), table, obs_dim, env.penv.max_listings)
        k = "val" if rid in val_runs else "train"
        parts[k][0].append(o)
        parts[k][1].append(a)
    cat = lambda xs, shape: np.concatenate(xs) if xs else np.zeros(shape)
    xo, xa = (cat(parts["train"][0], (0, obs_dim)).astype(np.float32),
              cat(parts["train"][1], (0, len(table.nvec))).astype(np.int64))
    vo, va = (cat(parts["val"][0], (0, obs_dim)).astype(np.float32),
              cat(parts["val"][1], (0, len(table.nvec))).astype(np.int64))

    policy = model.policy
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    stock = cfg.economy.stock
    train_loss, val_loss = [], []
    for _ in range(epochs):
        policy.train()
        perm = rng.permutation(len(xo))
        for s in range(0, len(perm), batch_size):
            idx = perm[s:s + batch_size]
            loss = -policy.evaluate_actions(torch.as_tensor(xo[idx]),
                                            torch.as_tensor(xa[idx]))[1].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        policy.eval()
        train_loss.append(_loss_acc(policy, xo, xa, role, stock)[0])
        val_loss.append(_loss_acc(policy, vo, va, role, stock)[0] if len(vo) else float("nan"))
    policy.eval()
    val_acc = _loss_acc(policy, vo, va, role, stock)[1] if len(vo) else float("nan")
    model.save(out / "model.zip")
    res = {"role": role, "n_train": len(xo), "n_val": len(vo), "epochs": epochs,
           "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc,
           "val_majority_baseline": _majority_share(va, role, stock), "seed": seed,
           "runs": [str(d) for d in run_dirs], "config_hash": config_hash(cfg),
           "obs_dim": obs_dim, "nvec": table.nvec.tolist()}
    (out / "train.json").write_text(json.dumps(res, indent=2))
    return res


def _expand_runs(paths: list[Path]) -> list[Path]:
    dirs = []
    for p in paths:
        if p.suffix == ".csv":
            dirs += [p.parent / d for d in pd.read_csv(p)["run_dir"]]
        else:
            dirs.append(p)
    return dirs


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(prog="python -m hmarket.train.bc",
                                 description=__doc__.split("\n")[0])
    ap.add_argument("--runs", required=True, nargs="+", type=Path,
                    help="index.csv paths or run directories")
    ap.add_argument("--role", required=True, choices=["buyer", "seller"])
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    res = train_bc(_expand_runs(args.runs), args.role, load_config(args.config), args.out,
                   epochs=args.epochs, seed=args.seed)
    print(f"{res['role']}: n_train={res['n_train']} n_val={res['n_val']} "
          f"val_acc={res['val_acc']:.3f} "
          f"(majority baseline {res['val_majority_baseline']:.3f}); saved {args.out / 'model.zip'}")
    return res


if __name__ == "__main__":
    main()
