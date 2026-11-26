"""Run one simulation into a run directory; also the command line entry point.

    python -m hmarket.run --config PATH [--seed N] [--set key=value ...] --out DIR

`--set` takes dotted config paths; values are parsed as YAML (`true`, `0.5`, `[1, 2]`).
The run directory `DIR/<config_hash>-s<seed>/` holds `config.yaml`, `seed.txt`, `events.jsonl`,
`summary.json` (the RunResult plus wall time, which never reaches the event log), and
`llm_usage.json` when an LLM client was used.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import yaml

from hmarket.events.writer import EventWriter
from hmarket.sim.config import SimConfig, config_hash, dump_config, load_config
from hmarket.sim.engine import AgentFactory, Engine


def run_simulation(cfg: SimConfig, out_dir: Path, agent_factory: AgentFactory | None = None,
                   llm_client=None) -> Path:
    run_dir = Path(out_dir) / f"{config_hash(cfg)}-s{cfg.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(dump_config(cfg), f, sort_keys=False)
    (run_dir / "seed.txt").write_text(f"{cfg.seed}\n")

    start = time.perf_counter()
    with EventWriter(run_dir / "events.jsonl") as writer:
        result = Engine(cfg, agent_factory, writer=writer, llm_client=llm_client).run()
    wall = time.perf_counter() - start

    summary = {**dataclasses.asdict(result), "config_hash": config_hash(cfg), "seed": cfg.seed,
               "wall_time_s": wall}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if llm_client is not None:
        usage = getattr(llm_client, "usage", None)
        usage = usage() if callable(usage) else usage
        (run_dir / "llm_usage.json").write_text(json.dumps(usage, indent=2, sort_keys=True) + "\n")
    return run_dir


def _parse_set(item: str) -> tuple[str, object]:
    key, sep, value = item.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"--set expects key=value, got {item!r}")
    return key, yaml.safe_load(value)


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="python -m hmarket.run", description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--set", dest="overrides", nargs="+", action="extend", default=[],
                    type=_parse_set, metavar="KEY=VALUE")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    overrides = dict(args.overrides)
    if args.seed is not None:
        overrides["seed"] = args.seed
    run_dir = run_simulation(load_config(args.config, overrides), args.out)
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
