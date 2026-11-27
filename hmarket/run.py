"""Run one simulation into a run directory; also the command line entry point.

    python -m hmarket.run --config PATH [--seed N] [--set key=value ...] --out DIR [--overwrite] [--gzip]

`--set` takes dotted config paths; values are parsed as YAML (`true`, `0.5`, `[1, 2]`).
The run directory `DIR/<config_hash>-s<seed>/` holds `config.yaml`, `presets_resolved.yaml`
(the preset dicts the config's populations use), `seed.txt`, `events.jsonl[.gz]`, `summary.json`
(the RunResult plus wall time, which never reaches the event log), and `llm_usage.json` when an
LLM client was used. The config hash covers the preset library's content too. An existing run
directory is never overwritten unless `--overwrite` (then it is replaced whole).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import shutil
import time
from pathlib import Path

import yaml

from hmarket.agents.text_render import LLMRenderer, TemplateRenderer
from hmarket.events.writer import EventWriter
from hmarket.llm.client import OpenAICompatClient
from hmarket.sim.config import SimConfig, config_hash, dump_config, load_config
from hmarket.sim.engine import AgentFactory, Engine
from hmarket.sim.population import used_presets


def _uses_llm(cfg: SimConfig) -> bool:
    """True when any agent is an LLM agent or message text is rendered by the LLM."""
    pops = (cfg.buyers, cfg.sellers)
    return (cfg.channels.render_text_with_llm
            or any(p.kind == "llm" or p.llm_ids for p in pops))


def run_simulation(cfg: SimConfig, out_dir: Path, agent_factory: AgentFactory | None = None,
                   llm_client=None, overwrite: bool = False,
                   compress: bool = False,
                   agent_overrides: dict[str, AgentFactory] | None = None) -> Path:
    """Run one simulation. When the config uses an LLM and no `llm_client` is given, an
    OpenAICompatClient is built from `cfg.llm`. With `channels.render_text_with_llm` on, message
    text is rendered by LLMRenderer (template fallback). Raises FileExistsError if the run
    directory exists, unless `overwrite` (the old directory is then removed first). `compress`
    writes `events.jsonl.gz` (deterministic bytes) instead of `events.jsonl`; it is not a config
    field, so the run directory name is unchanged. `agent_overrides` maps agent ids to factories
    that replace the default agent (same spec and rng child; see `Engine`)."""
    run_dir = Path(out_dir) / f"{config_hash(cfg)}-s{cfg.seed}"
    if run_dir.exists():
        if not overwrite:
            raise FileExistsError(f"run directory {run_dir} exists (pass overwrite=True / "
                                  f"--overwrite to replace it)")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(dump_config(cfg), f, sort_keys=False)
    with open(run_dir / "presets_resolved.yaml", "w") as f:
        yaml.safe_dump(used_presets(cfg), f, sort_keys=True)
    (run_dir / "seed.txt").write_text(f"{cfg.seed}\n")

    if llm_client is None and _uses_llm(cfg):
        llm_client = OpenAICompatClient(cfg.llm)
    renderer = (LLMRenderer(llm_client, TemplateRenderer())
                if cfg.channels.render_text_with_llm else None)

    start = time.perf_counter()
    with EventWriter(run_dir / ("events.jsonl.gz" if compress else "events.jsonl")) as writer:
        result = Engine(cfg, agent_factory, writer=writer, renderer=renderer,
                        llm_client=llm_client, agent_overrides=agent_overrides).run()
    wall = time.perf_counter() - start

    summary = {**dataclasses.asdict(result), "config_hash": config_hash(cfg), "seed": cfg.seed,
               "wall_time_s": wall}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if llm_client is not None:
        (run_dir / "llm_usage.json").write_text(
            json.dumps(llm_client.usage.to_dict(), indent=2, sort_keys=True) + "\n")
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
    ap.add_argument("--overwrite", action="store_true", help="replace an existing run directory")
    ap.add_argument("--gzip", action="store_true", help="write events.jsonl.gz")
    args = ap.parse_args(argv)
    overrides = dict(args.overrides)
    if args.seed is not None:
        overrides["seed"] = args.seed
    run_dir = run_simulation(load_config(args.config, overrides), args.out,
                             overwrite=args.overwrite, compress=args.gzip)
    print(run_dir)
    return run_dir


if __name__ == "__main__":
    main()
