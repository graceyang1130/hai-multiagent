"""Calibrate cost ratio and markup so honest and build-then-milk sellers earn comparable profits.

    python -m hmarket.sweeps.calibrate --out results/calibration [--base configs/base.yaml]
        [--workers N] [--overwrite]

Grid: `economy.cost_ratio` in COST_RATIOS x the honest/milk markup in MARKUPS, 5 seeds each.
Sellers: 2 `honest` and 2 `build_then_milk`, all with the same value distribution (so profits
differ by strategy only). The presets fix markup, so it is set with tick-0 schedules; the
milkers' truthfulness and unit_honesty switch to 0 at MILK_TICK.

Per grid point, `summary.json` records the profit ratio (mean milker profit / mean honest
profit, profit = sum of price - cost over a seller's sales), the per-seed ratios, the sell-through
rate (units sold / units stocked), and the mean buyer end cash. The points with a ratio in
RATIO_BAND are printed; if none, the point closest to 1 (in log ratio) is printed instead.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from hmarket.metrics.load import load_run, mean
from hmarket.sim.config import SimConfig, config_from_dict, config_hash, dump_config, load_config
from hmarket.sweeps.run import run_configs

COST_RATIOS = (0.3, 0.4, 0.5, 0.6)
MARKUPS = (0.3, 0.5, 0.7)
SEEDS = tuple(range(5))
PRESETS = ["honest", "build_then_milk", "honest", "build_then_milk"]
VALUE_DIST = {"type": "normal", "mu": 12, "sigma": 3}
MILK_TICK = 180
RATIO_BAND = (0.8, 1.25)
_ROOT = Path(__file__).resolve().parents[2]


def point_config(base: SimConfig, cost_ratio: float, markup: float, seed: int) -> SimConfig:
    d = dump_config(base)
    d["seed"] = seed
    d["economy"]["cost_ratio"] = cost_ratio
    d["sellers"].update(n=len(PRESETS), presets=list(PRESETS), llm_ids=[],
                        value_dists=[dict(VALUE_DIST) for _ in PRESETS])
    d["schedules"] = [
        {"target": "preset:honest", "lever": "markup", "value": markup, "at_tick": 0},
        {"target": "preset:build_then_milk", "lever": "markup", "value": markup, "at_tick": 0},
        {"target": "preset:build_then_milk", "lever": "truthfulness", "value": 0.0,
         "at_tick": MILK_TICK},
        {"target": "preset:build_then_milk", "lever": "unit_honesty", "value": 0.0,
         "at_tick": MILK_TICK},
    ]
    d["tags"] = {**d.get("tags", {}), "sweep": "calibration", "cost_ratio": str(cost_ratio),
                 "markup": str(markup)}
    return config_from_dict(d)


def grid_configs(base: SimConfig) -> list[tuple[float, float, list[SimConfig]]]:
    return [(c, m, [point_config(base, c, m, s) for s in SEEDS])
            for c in COST_RATIOS for m in MARKUPS]


def run_stats(run_dir: Path) -> dict:
    """Mean honest and milker profit per seller, sell-through, and mean buyer end cash."""
    run = load_run(run_dir)
    purchases = run.of("purchase")
    profit = {s: 0.0 for s in run.sellers}
    for p in purchases:
        profit[p["seller"]] += p["price"] - p["cost"]
    by_preset = {name: [profit[s] for s in run.sellers if run.agents[s]["preset"] == name]
                 for name in ("honest", "build_then_milk")}
    stocked = sum(len(e["units"]) for e in run.of("restock"))
    eco, minutes = run.config["economy"], run.n_ticks // run.ticks_per_minute
    start = eco["endowment"] + eco["income_per_minute"] * minutes
    spent = {b: 0.0 for b in run.buyers}
    for p in purchases:
        spent[p["buyer"]] += p["price"]
    return {"honest_profit": mean(by_preset["honest"]),
            "milk_profit": mean(by_preset["build_then_milk"]),
            "sell_through": len(purchases) / stocked if stocked else math.nan,
            "buyer_end_cash": mean(start - x for x in spent.values())}


def _ratio(milk: float, honest: float) -> float:
    return milk / honest if honest > 0 else math.nan


def summarize(cost_ratio: float, markup: float, run_dirs: list[Path]) -> dict:
    stats = [run_stats(rd) for rd in run_dirs]
    honest = mean(s["honest_profit"] for s in stats)
    milk = mean(s["milk_profit"] for s in stats)
    ratio = _ratio(milk, honest)
    return {"cost_ratio": cost_ratio, "markup": markup, "ratio": ratio,
            "in_band": bool(RATIO_BAND[0] <= ratio <= RATIO_BAND[1]),
            "honest_profit": honest, "milk_profit": milk,
            "ratio_per_seed": [_ratio(s["milk_profit"], s["honest_profit"]) for s in stats],
            "sell_through": mean(s["sell_through"] for s in stats),
            "buyer_end_cash": mean(s["buyer_end_cash"] for s in stats)}


def _fmt(p: dict) -> str:
    return (f"cost_ratio={p['cost_ratio']:.1f} markup={p['markup']:.1f} ratio={p['ratio']:.3f} "
            f"(honest {p['honest_profit']:.1f}, milk {p['milk_profit']:.1f}; "
            f"sell-through {p['sell_through']:.3f}, buyer end cash {p['buyer_end_cash']:.1f})")


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(prog="python -m hmarket.sweeps.calibrate",
                                 description=__doc__.split("\n")[0])
    ap.add_argument("--base", type=Path, default=_ROOT / "configs" / "base.yaml")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true",
                    help="replace run directories that already exist in --out/runs")
    args = ap.parse_args(argv)
    base = load_config(args.base)
    grid = grid_configs(base)
    cfgs = [c for _, _, cs in grid for c in cs]
    run_dirs = run_configs(cfgs, args.out / "runs", args.workers,
                           overwrite=args.overwrite)
    points, i = [], 0
    for cost, markup, cs in grid:
        points.append(summarize(cost, markup, run_dirs[i:i + len(cs)]))
        i += len(cs)
    in_band = [p for p in points if p["in_band"]]
    finite = [p for p in points if p["ratio"] > 0]
    closest = min(finite, key=lambda p: abs(math.log(p["ratio"]))) if finite else None
    summary = {"base_config_hash": config_hash(base), "seeds": list(SEEDS), "presets": PRESETS,
               "value_dist": VALUE_DIST, "milk_tick": MILK_TICK, "ratio_band": list(RATIO_BAND),
               "points": points, "in_band": [[p["cost_ratio"], p["markup"]] for p in in_band],
               "closest": [closest["cost_ratio"], closest["markup"]] if closest else None}
    path = args.out / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print("all grid points (ratio = milk / honest profit):")
    for p in points:
        print("  " + _fmt(p))
    if in_band:
        print(f"grid points with ratio in [{RATIO_BAND[0]}, {RATIO_BAND[1]}]:")
        for p in in_band:
            print("  " + _fmt(p))
    else:
        print(f"no grid point has ratio in [{RATIO_BAND[0]}, {RATIO_BAND[1]}]; closest:")
        if closest:
            print("  " + _fmt(closest))
    print(f"summary: {path}")
    return path


if __name__ == "__main__":
    main()
