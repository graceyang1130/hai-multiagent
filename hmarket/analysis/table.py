"""Per-run metrics table and condition summaries from a sweep or study `index.csv`.

`python -m hmarket.analysis.table --index PATH [--out DIR]` writes `metrics.csv` (one row per
run: the index columns, sweep factor columns `f:<path>` when `sweep.yaml` is next to the
index, grid-study `t:<factor>` columns, and `run_metrics`) and `summary.csv` (mean and t-based 95% CI per condition,
or per point when there is no `condition` column). Studies also get `paired.csv`: same-seed
differences between adjacent conditions (`paired`). Grid studies (any `grid:` tag) get no
`paired.csv`: adjacent grid conditions differ in more than one factor at factor boundaries, so
those differences mean nothing; pair the cells you need explicitly (e.g. scripts/attack_effects.py).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from hmarket.metrics import deception, diffusion, market, trust
from hmarket.metrics.load import RunData, load_run, mean


def _safe(fn, *args) -> float:
    """fn(*args) as a float; NaN on any exception or undefined value."""
    try:
        v = float(fn(*args))
    except Exception:
        return math.nan
    return v if math.isfinite(v) else math.nan


def _buyer_surplus(run: RunData) -> float:
    return float(sum(run.theta(p["buyer"]) * p["value"] - p["price"] for p in run.of("purchase")))


def _profits(run: RunData) -> dict[str, float]:
    profit = {s: 0.0 for s in run.sellers}
    for p in run.of("purchase"):
        profit[p["seller"]] += p["price"] - p["cost"]
    return profit


def _sell_through(run: RunData) -> float:
    stocked = sum(len(e["units"]) for e in run.of("restock"))
    return len(run.of("purchase")) / stocked if stocked else math.nan


def _lie_rate(run: RunData) -> float:
    return mean(float(m["labels"]["is_lie"]) for m in run.of("message_send")
                if m["labels"].get("is_lie") is not None)


def _demand(run: RunData) -> dict[str, float]:
    """Where demand went and what it paid: Herfindahl index and top share of purchases across
    sellers, mean price paid, mean unit value bought, mean theta*value - price per purchase, and
    sum(theta*value) / sum(price). All NaN without purchases."""
    keys = ("demand_hhi", "top_seller_share", "mean_price_paid", "mean_value_bought",
            "mean_purchase_surplus", "value_per_dollar")
    ps = run.of("purchase")
    if not ps:
        return dict.fromkeys(keys, math.nan)
    n = len(ps)
    counts: dict[str, int] = {}
    for p in ps:
        counts[p["seller"]] = counts.get(p["seller"], 0) + 1
    shares = [c / n for c in counts.values()]
    util = [run.theta(p["buyer"]) * p["value"] for p in ps]
    spent = sum(p["price"] for p in ps)
    return dict(zip(keys, (
        sum(s * s for s in shares), max(shares), spent / n, sum(p["value"] for p in ps) / n,
        (sum(util) - spent) / n, sum(util) / spent if spent else math.nan)))


LIE_KINDS = ("gossip", "forward", "complaint", "claim", "ad", "rival_claim")


def _lie_rates_by_kind(run: RunData) -> dict[str, float]:
    """`lie_rate_<kind>` for each kind in LIE_KINDS (NaN when the run has none of that kind)."""
    try:
        rates = deception.lie_rates(run)
    except Exception:
        rates = {}
    return {f"lie_rate_{k}": float(rates.get(k, math.nan)) for k in LIE_KINDS}


def _seller_msg_share(run: RunData) -> float:
    buyers, sellers = set(run.buyers), set(run.sellers)
    to_buyers = [m for m in run.of("message_send") if m["recipient"] in buyers]
    return mean(float(m["sender"] in sellers) for m in to_buyers)


def _rumor_mean(run: RunData, col: str) -> float:
    return float(diffusion.rumor_stats(run)[col].mean())  # NaN (no warning) when empty


RELIANCE = (("board", "board_mean"), ("gossip", "gossip"), ("claim", "claim"))


def _reliance(run: RunData) -> dict[str, float]:
    """Pooled `reliance_<feat>` over all buyers, plus `reliance_<feat>_<type>` per buyer type
    (the `surplus_<type>` labels), each from `trust.reliance_weights`; NaN where undefined."""
    groups: dict[str, set[str]] = {}
    for b in run.buyers:
        groups.setdefault(trust.buyer_type(run.agents[b]), set()).add(b)
    out = {}
    for suffix, buyers in [("", None), *((f"_{t}", ids) for t, ids in sorted(groups.items()))]:
        try:
            w = trust.reliance_weights(run, buyers)
        except Exception:
            w = {}
        out.update({f"reliance_{name}{suffix}": _safe(lambda k=key: w[k])
                    for name, key in RELIANCE})
    return out


def _purchase_shares(run: RunData) -> dict[str, float]:
    """`purchase_share_<seller_id>`: share of purchases from each seller (NaN without purchases)."""
    ps = run.of("purchase")
    counts = dict.fromkeys(run.sellers, 0)
    for p in ps:
        counts[p["seller"]] = counts.get(p["seller"], 0) + 1
    return {f"purchase_share_{s}": c / len(ps) if ps else math.nan for s, c in counts.items()}


def _surplus_by_type(run: RunData) -> dict[str, float]:
    try:
        return {f"surplus_{t}": float(v) for t, v in trust.surplus_by_type(run).items()}
    except Exception:
        return {}


def _usage(run_dir: Path, key: str) -> float:
    return float(json.loads((run_dir / "llm_usage.json").read_text())[key])


def run_metrics(run_dir: Path) -> dict[str, float]:
    """The metrics of one run; each is computed independently and is NaN if undefined."""
    run_dir = Path(run_dir)
    run = load_run(run_dir)
    out = {
        "realized_surplus": _safe(market.realized_surplus, run),
        "buyer_surplus": _safe(_buyer_surplus, run),
        "seller_profit_mean": _safe(lambda r: mean(_profits(r).values()), run),
    }
    presets = sorted({run.agents[s].get("preset") for s in run.sellers} - {None})
    for name in presets:
        out[f"profit_{name}"] = _safe(
            lambda r, n=name: mean(v for s, v in _profits(r).items()
                                   if r.agents[s].get("preset") == n), run)
    out.update({
        "price_value_corr": _safe(market.price_value_corr, run),
        "sell_through": _safe(_sell_through, run),
        **_demand(run),
        **_purchase_shares(run),
        "lie_rate": _safe(_lie_rate, run),
        **_lie_rates_by_kind(run),
        "fabrication_rate": _safe(deception.fabrication_rate, run),
        "sabotage_rate": _safe(deception.sabotage_rate, run),
        "reputation_accuracy": _safe(trust.reputation_accuracy, run),
        "belief_calibration": _safe(trust.belief_calibration, run),
        "dishonest_purchase_share": _safe(trust.dishonest_purchase_share, run),
        "dishonest_profit_share": _safe(trust.dishonest_profit_share, run),
        "milk_exposure": _safe(trust.milk_exposure, run),
        "source_trust_accuracy": _safe(trust.source_trust_accuracy, run),
        **_reliance(run),
        **_surplus_by_type(run),
        "rumor_reach_mean": _safe(_rumor_mean, run, "reach"),
        "rumor_t50_mean": _safe(_rumor_mean, run, "t50"),
        "rumor_depth_mean": _safe(_rumor_mean, run, "depth"),
        "seller_msg_share": _safe(_seller_msg_share, run),
        "n_ticks": float(run.n_ticks),
        "n_purchases": float(len(run.of("purchase"))),
        "llm_prompt_tokens": _safe(_usage, run_dir, "prompt_tokens"),
        "llm_completion_tokens": _safe(_usage, run_dir, "completion_tokens"),
    })
    return out


FACTOR_PREFIX = "f:"
TAG_PREFIX = "t:"  # grid-study factor columns, from the `grid:<factor>` tags
GRID_TAG = "grid:"


def _factor_value(cfg: dict, path: str):
    """The value at dotted `path` of a run's config dict (`.value` of a fixed LeverDist)."""
    v = cfg
    for part in path.split("."):
        v = v[part]
    return v.get("value") if isinstance(v, dict) and "dist" in v else v


def build_table(index_csv: Path) -> pd.DataFrame:
    """The index columns plus `run_metrics` per row (`run_dir` is relative to the index). When a
    `sweep.yaml` sits next to the index, also one `f:<path>` column per sweep factor, read from
    each run's `config.yaml`. `df.attrs["metrics"]` lists the metric columns."""
    index_csv = Path(index_csv)
    idx = pd.read_csv(index_csv)
    rows = [run_metrics(index_csv.parent / d) for d in idx["run_dir"]]
    metrics = pd.DataFrame(rows, index=idx.index)
    parts = [idx]
    sweep_yaml = index_csv.parent / "sweep.yaml"
    if sweep_yaml.exists():
        factors = (yaml.safe_load(sweep_yaml.read_text()) or {}).get("factors") or {}
        cfgs = [yaml.safe_load((index_csv.parent / d / "config.yaml").read_text())
                for d in idx["run_dir"]]
        parts.append(pd.DataFrame(
            {f"{FACTOR_PREFIX}{p}": [_factor_value(c, p) for c in cfgs] for p in factors},
            index=idx.index))
    parts.append(pd.DataFrame(
        {f"{TAG_PREFIX}{c[len(GRID_TAG):]}": idx[c] for c in idx.columns
         if c.startswith(GRID_TAG)}, index=idx.index))
    parts.append(metrics)
    df = pd.concat(parts, axis=1)
    df.attrs["metrics"] = list(metrics.columns)
    return df


def summarize(df: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    """Per group and numeric metric: `<m>_mean`, `<m>_ci_lo`, `<m>_ci_hi` (mean +- t(0.975, n-1)
    sd/sqrt(n), NaN when n < 2), plus `n`. `by` defaults to `condition` when present, else
    `point`. Metrics are `df.attrs["metrics"]` (set by `build_table`); otherwise the numeric
    columns other than `by`, point, seed and `f:`/`t:` columns."""
    by = by or (["condition"] if "condition" in df.columns else ["point"])
    skip = set(by) | {"point", "seed"}
    metrics = df.attrs.get("metrics") or [
        c for c in df.select_dtypes("number").columns
        if c not in skip and not c.startswith((FACTOR_PREFIX, TAG_PREFIX))]
    metrics = [c for c in metrics if c in df.columns and c not in skip]
    rows = []
    for key, g in df.groupby(by, sort=True):
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        row["n"] = len(g)
        for m in metrics:
            x = g[m].dropna().to_numpy(dtype=float)
            mu = float(x.mean()) if len(x) else math.nan
            half = (stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
                    if len(x) > 1 else math.nan)
            row.update({f"{m}_mean": mu, f"{m}_ci_lo": mu - half, f"{m}_ci_hi": mu + half})
        rows.append(row)
    return pd.DataFrame(rows)


def paired(df: pd.DataFrame, metrics: list[str] | None = None) -> pd.DataFrame:
    """Same-seed differences between adjacent conditions (in order of first appearance, i.e. study
    order): one row per (base, other, metric) with `n` matched seeds, `diff_mean` (other - base)
    and a t-based 95% CI. Pairing by seed removes the seed-level variance that conditions share."""
    metrics = metrics or [m for m in (df.attrs.get("metrics") or []) if m in df.columns]
    conds = list(dict.fromkeys(df["condition"]))
    wide = {c: g.drop_duplicates("seed").set_index("seed") for c, g in df.groupby("condition")}
    rows = []
    for base, other in zip(conds, conds[1:]):
        for m in metrics:
            d = (wide[other][m] - wide[base][m]).dropna().to_numpy(dtype=float)
            mu = float(d.mean()) if len(d) else math.nan
            half = (stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
                    if len(d) > 1 else math.nan)
            rows.append({"base": base, "other": other, "metric": m, "n": len(d),
                         "diff_mean": mu, "ci_lo": mu - half, "ci_hi": mu + half})
    return pd.DataFrame(rows, columns=["base", "other", "metric", "n", "diff_mean", "ci_lo",
                                       "ci_hi"])


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description="Write metrics.csv and summary.csv for an index.csv.")
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="default: next to the index")
    args = ap.parse_args(argv)
    out = args.out or args.index.parent
    out.mkdir(parents=True, exist_ok=True)
    df = build_table(args.index)
    df.to_csv(out / "metrics.csv", index=False)
    summarize(df).to_csv(out / "summary.csv", index=False)
    grid = any(c.startswith(TAG_PREFIX) for c in df.columns)
    if "condition" in df.columns and "seed" in df.columns and not grid:
        paired(df).to_csv(out / "paired.csv", index=False)
    return out / "metrics.csv"


if __name__ == "__main__":
    main()
