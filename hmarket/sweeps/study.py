"""Named-condition studies (ablation ladders, LLM vs lever); also the command line entry point.

    python -m hmarket.sweeps.study --base configs/base.yaml --study configs/studies/ablation.yaml \
        --out results/<name> [--workers N] [--overwrite] [--no-gzip]

Study YAML fields:
- `name`: value of the `study` tag.
- `seeds`: seeds run under every condition: a list, or a range string `"0..199"` (inclusive).
- `conditions: {cname: {dotted.path: value}}`: overrides applied to the base config, in file order.
  A path must exist in the config (every prefix a dict, the last key present), except under the
  open dicts `levers`, `utility`, `params` and `tags`, where new keys are allowed.

Each config gets `tags = {**base.tags, study, condition}`. `--out` receives one run directory per
run, `study.yaml` (a copy) and `index.csv` (as for sweeps, with `condition` a column).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from hmarket.sim.config import SimConfig, _set_dotted, config_from_dict, dump_config, load_config
from hmarket.sweeps.run import run_configs, write_index

_OPEN_DICTS = ("levers", "utility", "params", "tags")


def _check_path(d: dict, path: str) -> None:
    parts = path.split(".")
    cur = d
    for p in parts[:-1]:
        if not isinstance(cur, dict) or p not in cur or not isinstance(cur[p], dict):
            raise ValueError(f"unknown override path {path!r}: no dict at {p!r}")
        cur = cur[p]
    if parts[-1] not in cur and (len(parts) < 2 or parts[-2] not in _OPEN_DICTS):
        raise ValueError(f"unknown override path {path!r}: no key {parts[-1]!r}")


def plan_study(base: SimConfig, study: dict) -> list[SimConfig]:
    """One config per (condition, seed), conditions in file order."""
    name = str(study["name"])
    seeds = study["seeds"]
    if isinstance(seeds, str):  # "lo..hi", inclusive (as `evaluate --seeds`)
        lo, hi = seeds.split("..", 1)
        seeds = range(int(lo), int(hi) + 1)
    cfgs = []
    for cname, overrides in (study.get("conditions") or {}).items():
        d = dump_config(base)
        for path, value in (overrides or {}).items():
            _check_path(d, path)
            _set_dotted(d, path, value)
        d["tags"] = {**base.tags, "study": name, "condition": str(cname)}
        for seed in seeds:
            d["seed"] = int(seed)
            cfgs.append(config_from_dict(d))
    return cfgs


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="python -m hmarket.sweeps.study",
                                 description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--study", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true", help="replace existing run directories")
    ap.add_argument("--no-gzip", action="store_true", help="write plain events.jsonl")
    args = ap.parse_args(argv)
    study = yaml.safe_load(args.study.read_text()) or {}
    study.setdefault("name", args.study.stem)
    cfgs = plan_study(load_config(args.base), study)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "study.yaml").write_text(yaml.safe_dump(study, sort_keys=False))
    index = write_index(cfgs, run_configs(cfgs, args.out, args.workers, args.overwrite,
                                          not args.no_gzip), args.out)
    print(f"{len(cfgs)} runs; index: {index}")
    return index


if __name__ == "__main__":
    main()
