"""PPO training of one learned agent (buyer or seller id) among lever agents.

Optionally initialized from a behavior-cloned `model.zip` (`hmarket.train.bc`). Saves
`model.zip`, `config.yaml` and `train.json` in `--out`.

    python -m hmarket.train.ppo --config PATH --agent ID --steps N --out DIR [--init PATH]
        [--device cpu|cuda]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from hmarket.sim.config import SimConfig, dump_config, load_config
from hmarket.train.env import SingleAgentEnv


def _check_spaces(bc, env) -> None:
    ob, oe = bc.observation_space, env.observation_space
    if ob.shape != oe.shape:
        raise ValueError(f"observation space mismatch: init {ob.shape} vs env {oe.shape}")
    ab, ae = bc.action_space, env.action_space
    if getattr(ab, "nvec", None) is None or list(ab.nvec) != list(ae.nvec):
        raise ValueError(f"action space mismatch: init {getattr(ab, 'nvec', ab)} "
                         f"vs env {list(ae.nvec)}")


def train_ppo(cfg: SimConfig, agent: str, steps: int, out, seed: int = 0, init=None,
              n_steps: int = 2048, batch_size: int = 64, *, device: str = "cpu") -> dict:
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for PPO training, but PyTorch cannot access a GPU")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env = SingleAgentEnv(cfg, agent)
    mon = Monitor(env)
    model = PPO("MlpPolicy", mon, seed=seed, n_steps=n_steps, batch_size=batch_size,
                verbose=0, device=device)
    if init is not None:
        bc = PPO.load(init, device="cpu")
        _check_spaces(bc, env)
        model.policy.load_state_dict(bc.policy.state_dict())
    t0 = time.time()
    if steps > 0:
        model.learn(total_timesteps=steps)
    wall = time.time() - t0
    model.save(out / "model.zip")
    (out / "config.yaml").write_text(yaml.safe_dump(dump_config(cfg), sort_keys=False))
    res = {"agent": agent, "role": env.table.role, "steps": steps, "seed": seed,
           "wall_time_s": wall, "device": str(model.device),
           "torch_version": str(torch.__version__),
           "episode_rewards": [float(r) for r in mon.get_episode_rewards()],
           "obs_dim": int(env.observation_space.shape[0]),
           "nvec": env.table.nvec.tolist(), "init": str(init) if init is not None else None}
    (out / "train.json").write_text(json.dumps(res, indent=2))
    return res


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(prog="python -m hmarket.train.ppo",
                                 description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--agent", required=True)
    ap.add_argument("--steps", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--init", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-steps", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = ap.parse_args(argv)
    res = train_ppo(load_config(a.config), a.agent, a.steps, a.out, seed=a.seed, init=a.init,
                    n_steps=a.n_steps, batch_size=a.batch_size, device=a.device)
    print(f"{res['agent']} ({res['role']}): {res['steps']} steps, "
          f"{len(res['episode_rewards'])} episodes; saved {a.out / 'model.zip'}")
    return res


if __name__ == "__main__":
    main()
