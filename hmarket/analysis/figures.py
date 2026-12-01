"""Figure helpers: means with t-based 95% CIs per (x, hue), as bars or lines, at AAAI
single-column width.

`python -m hmarket.analysis.figures --metrics metrics.csv --x t:buyers --hue t:sellers
--metric buyer_surplus --out fig.pdf [--where t:sellers=milk]`. A `--metric` ending in `*`
(e.g. `surplus_*`) plots every matching column, one series per column (the hue).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from hmarket.analysis.table import summarize  # noqa: E402

WIDTH_IN = 3.3


def order_levels(levels) -> list:
    """Levels in first-appearance order, or sorted by their integer when all contain one."""
    levels = list(dict.fromkeys(levels))
    nums = [re.search(r"-?\d+", str(v)) for v in levels]
    if all(nums):
        return [v for v, _ in sorted(zip(levels, nums), key=lambda p: int(p[1].group()))]
    return levels


def _prepare(metrics: pd.DataFrame, x: str, hue: str, metric: str, ordered: bool):
    for c in (x, hue, metric):
        if c not in metrics.columns:
            raise KeyError(c)
    s = summarize(metrics, by=[x, hue])
    xs = order_levels(metrics[x]) if ordered else list(dict.fromkeys(metrics[x]))
    hs = list(dict.fromkeys(metrics[hue]))
    return s, xs, hs


def _finish(fig, ax, x, metric, out: Path, ylabel: str | None = None) -> Path:
    ax.set_xlabel(x.removeprefix("t:"))
    ax.set_ylabel(ylabel or metric)
    ax.legend(fontsize=6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=3, borderaxespad=0.2)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def _cell(s, x, hue, xv, hv, metric):
    r = s[(s[x] == xv) & (s[hue] == hv)]
    if r.empty:
        return float("nan"), float("nan"), float("nan")
    r = r.iloc[0]
    return r[f"{metric}_mean"], r[f"{metric}_ci_lo"], r[f"{metric}_ci_hi"]


def bar_by(metrics: pd.DataFrame, x: str, hue: str, metric: str, out: Path,
           ylabel: str | None = None) -> Path:
    s, xs, hs = _prepare(metrics, x, hue, metric, ordered=False)
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.2))
    w = 0.8 / len(hs)
    for j, hv in enumerate(hs):
        cells = [_cell(s, x, hue, xv, hv, metric) for xv in xs]
        mu = [c[0] for c in cells]
        err = [[m - c[1] for m, c in zip(mu, cells)], [c[2] - m for m, c in zip(mu, cells)]]
        ax.bar([i + (j - (len(hs) - 1) / 2) * w for i in range(len(xs))], mu, w, yerr=err,
               capsize=1.5, error_kw={"lw": 0.6}, label=str(hv))
    ax.set_xticks(range(len(xs)), [str(v) for v in xs], rotation=30, ha="right", fontsize=6)
    return _finish(fig, ax, x, metric, out, ylabel)


def line_by(metrics: pd.DataFrame, x: str, hue: str, metric: str, out: Path,
            ylabel: str | None = None) -> Path:
    s, xs, hs = _prepare(metrics, x, hue, metric, ordered=True)
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 2.2))
    for hv in hs:
        cells = [_cell(s, x, hue, xv, hv, metric) for xv in xs]
        mu = [c[0] for c in cells]
        ax.errorbar(range(len(xs)), mu, yerr=[[m - c[1] for m, c in zip(mu, cells)],
                                              [c[2] - m for m, c in zip(mu, cells)]],
                    marker="o", ms=3, lw=1, capsize=1.5, label=str(hv))
    ax.set_xticks(range(len(xs)), [str(v) for v in xs], fontsize=6)
    return _finish(fig, ax, x, metric, out, ylabel)


def _series_columns(df: pd.DataFrame, prefix: str) -> list[str]:
    """Columns `<prefix><type>` with data. A `surplus_` column that is a known non-type metric
    is skipped (guard: `surplus_<type>` is reserved for buyer types)."""
    non_type = {"surplus_per_purchase", "mean_purchase_surplus"}
    return [c for c in df.columns if c.startswith(prefix) and c not in non_type
            and df[c].notna().any()]


def main(argv: list[str] | None = None) -> Path:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics", type=Path, required=True)
    ap.add_argument("--x", required=True)
    ap.add_argument("--hue", default="series")
    ap.add_argument("--metric", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kind", choices=("bar", "line"), default=None,
                    help="default: line for a `*` metric, else bar")
    ap.add_argument("--where", action="append", default=[], help="COL=VALUE row filter")
    a = ap.parse_args(argv)
    df = pd.read_csv(a.metrics)
    for w in a.where:
        col, val = w.split("=", 1)
        df = df[df[col].astype(str) == val]
    metric, hue = a.metric, a.hue
    if metric.endswith("*"):
        cols = _series_columns(df, metric[:-1])
        df = df.melt(id_vars=[a.x, "seed"], value_vars=cols, var_name="series",
                     value_name="value").dropna(subset=["value"])
        df["series"] = df["series"].str.removeprefix(metric[:-1])
        metric, hue = "value", "series"
        ylabel = a.metric
    else:
        ylabel = metric
    fn = line_by if (a.kind or ("line" if a.metric.endswith("*") else "bar")) == "line" else bar_by
    return fn(df, a.x, hue, metric, a.out, ylabel)


if __name__ == "__main__":
    main()
