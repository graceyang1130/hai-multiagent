"""Latin-hypercube sweeps with held-out tags; also the command line entry point.

    python -m hmarket.sweeps.run --base configs/base.yaml --sweep configs/sweeps/example.yaml \
        --out results/<name> [--workers N] [--overwrite] [--no-gzip]

Sweep YAML fields:
- `name`: sweep name for the `sweep` tag (default: the sweep file's stem).
- `n_points`, `seeds_per_point`, `sweep_seed`.
- `factors: {dotted.path: [lo, hi] | [v1, v2, ...]}`: a pair of numbers is a continuous LHS
  range (rounded to an int when the base value at that path is an int, e.g. `economy.stock`;
  lever and utility values are never rounded); a longer list, or any non-numbers (strings,
  booleans, dicts), is categorical and takes index floor(u * len). A number set under
  `*.levers.*` or `*.utility.*` becomes a fixed LeverDist.
- `heldout: [{dotted.path: value | [lo, hi]}]`: a run is held out when all paths of any one
  entry match (a pair of numbers matches values in [lo, hi]).

Each config gets `tags = {sweep, point, heldout: "true"|"false"}` and seed `1000 * point + k`.
`--out` receives one run directory per run, `sweep.yaml` and `index.csv` (point, seed, tags,
run_dir relative to `--out`). Runs are deterministic per (config, seed), whatever the worker count.
Existing run directories are an error unless `--overwrite`. Logs are written as
`events.jsonl.gz` unless `--no-gzip`.
"""
from __future__ import annotations

import argparse
import csv
import math
import multiprocessing
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.stats import qmc

from hmarket.sim.config import SimConfig, _set_dotted, config_from_dict, dump_config, load_config


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _is_range(v: Any) -> bool:
    return isinstance(v, (list, tuple)) and len(v) == 2 and all(map(_is_number, v))


def _is_lever_path(path: str) -> bool:
    parts = path.split(".")
    return len(parts) >= 2 and parts[-2] in ("levers", "utility")


def _factor_value(values: list, u: float) -> Any:
    if _is_range(values):
        lo, hi = map(float, values)
        return lo + (hi - lo) * float(u)
    return values[min(len(values) - 1, math.floor(u * len(values)))]


def _get_dotted(d: dict, path: str) -> Any:
    cur: Any = d
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return None
        cur = cur[p]
    if isinstance(cur, dict) and cur.get("dist") == "fixed":  # a fixed lever compares by value
        return cur.get("value")
    return cur


def _matches(actual: Any, want: Any) -> bool:
    if _is_range(want):
        return _is_number(actual) and want[0] <= actual <= want[1]
    return actual == want


def is_heldout(cfg_dict: dict, heldout: list[dict]) -> bool:
    return any(all(_matches(_get_dotted(cfg_dict, p), w) for p, w in cond.items())
               for cond in heldout)


def _as_int_like(base_value: Any, path: str, v: Any) -> Any:
    """A continuous draw for an int config field is rounded to an int (ints stay ints); counts
    must stay non-negative, and population sizes and run lengths positive."""
    if not (isinstance(base_value, int) and not isinstance(base_value, bool) and _is_number(v)):
        return v
    v = int(round(v))
    least = 1 if path.split(".")[-1] in ("n", "n_ticks", "ticks_per_minute") else 0
    if v < least:
        raise ValueError(f"sweep factor {path} drew {v}; must be >= {least}")
    return v


def plan_sweep(base: SimConfig, sweep: dict) -> list[SimConfig]:
    """One config per (point, seed), point-major. A continuous range on a field whose base value
    is an int (e.g. economy.stock) draws rounded ints."""
    factors: dict[str, list] = dict(sweep.get("factors") or {})
    if "n_ticks_range" in factors:
        raise ValueError("n_ticks_range cannot be a sweep factor; set it in the base config")
    n_points = int(sweep["n_points"])
    heldout = list(sweep.get("heldout") or [])
    name = str(sweep.get("name", "sweep"))
    if factors:
        u = qmc.LatinHypercube(d=len(factors), seed=sweep["sweep_seed"]).random(n_points)
    else:
        u = np.zeros((n_points, 0))
    cfgs = []
    for i in range(n_points):
        d = dump_config(base)
        for (path, values), ui in zip(factors.items(), u[i]):
            v = _factor_value(values, ui)
            if _is_range(values) and not _is_lever_path(path):
                v = _as_int_like(_get_dotted(d, path), path, v)
            if _is_lever_path(path) and _is_number(v):
                v = {"dist": "fixed", "a": 2.0, "b": 2.0, "value": float(v)}
            _set_dotted(d, path, v)
        held = "true" if is_heldout(d, heldout) else "false"
        d["tags"] = {**d.get("tags", {}), "sweep": name, "point": str(i), "heldout": held}
        for k in range(int(sweep["seeds_per_point"])):
            d["seed"] = 1000 * i + k
            cfgs.append(config_from_dict(d))
    return cfgs


def _run_one(job: tuple[dict, str, bool, bool]) -> str:
    """Pool worker (module level, so it pickles under spawn): run one config, return its dir."""
    from hmarket.run import run_simulation
    cfg_dict, out, overwrite, compress = job
    return str(run_simulation(config_from_dict(cfg_dict), Path(out), overwrite=overwrite,
                                    compress=compress))


def run_configs(cfgs: list[SimConfig], out: Path, workers: int = 1,
                overwrite: bool = False, compress: bool = True) -> list[Path]:
    """Run every config into `out`; returns run directories in input order. Configs travel to
    workers as plain dicts and each run seeds only from its own config, so results do not depend
    on `workers`. `overwrite` and `compress` are passed to run_simulation."""
    jobs = [(dump_config(c), str(out), overwrite, compress) for c in cfgs]
    if workers <= 1:
        return [Path(_run_one(j)) for j in jobs]
    with multiprocessing.get_context("spawn").Pool(workers) as pool:
        return [Path(p) for p in pool.map(_run_one, jobs, chunksize=1)]


def write_index(cfgs: list[SimConfig], run_dirs: list[Path], out: Path) -> Path:
    tag_keys = sorted({k for c in cfgs for k in c.tags} - {"point"})
    path = out / "index.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["point", "seed", *tag_keys, "run_dir"])
        for c, rd in zip(cfgs, run_dirs):
            w.writerow([c.tags.get("point", ""), c.seed, *(c.tags.get(k, "") for k in tag_keys),
                        Path(rd).relative_to(out).as_posix()])
    return path


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="python -m hmarket.sweeps.run",
                                 description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--sweep", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true", help="replace existing run directories")
    ap.add_argument("--no-gzip", action="store_true", help="write plain events.jsonl")
    args = ap.parse_args(argv)
    sweep = yaml.safe_load(args.sweep.read_text()) or {}
    sweep.setdefault("name", args.sweep.stem)
    cfgs = plan_sweep(load_config(args.base), sweep)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "sweep.yaml").write_text(yaml.safe_dump(sweep, sort_keys=False))
    index = write_index(cfgs, run_configs(cfgs, args.out, args.workers, args.overwrite,
                                    not args.no_gzip), args.out)
    print(f"{len(cfgs)} runs; index: {index}")
    return index


if __name__ == "__main__":
    main()
