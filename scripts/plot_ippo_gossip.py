"""Plot R4 buyer gossip from the local joint IPPO evaluation logs.

Run from the repository root: python scripts/plot_ippo_gossip.py
The unit is one original broadcast, not one recipient. Except for the composition
chart, comparisons use only reports backed by a purchase known at decision time.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from hmarket.events.labels import label_report
from hmarket.train.actions import N_VALUE_BINS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/train/ablation_ippo_joint/r4_deception"
OUT = ROOT / "figures"
BLUE, ORANGE = "#28699C", "#B95220"
RULES = -1
SEEDS = range(5)
MARKETS = range(200, 220)
GROUPS = (("Rules", BLUE, "o"), ("Joint IPPO", ORANGE, "s"))
CATEGORIES = ("Accurate", "Understated", "Overstated", "Fabricated")
COLORS = ("#92CEB4", "#8BB9E2", "#F1B38A", "#C6B2DC")


def read_market(task):
    seed, market, path = task
    reports, seen = [], set()
    purchases, totals = Counter(), Counter()
    latest, pending = {}, {}
    random = np.zeros(4)
    # Every observer gets the same listing snapshot. Decode it once per tick;
    # skip the many copies in other agents' observations and inboxes.
    with gzip.open(path, "rb") as log:
        start = json.loads(next(log))
        cfg = start["config"]
        eps = cfg["eps_lie"]
        theta = {a["agent_id"]: a["utility"]["theta"] for a in start["agents"] if a["role"] == "buyer"}
        bins = np.linspace(*cfg["economy"]["value_range"], N_VALUE_BINS)
        need_snapshot = False
        for line in log:
            if b'"type":"wake"' in line:
                need_snapshot = True
            elif need_snapshot and b'"type":"observe"' in line:
                obs = json.loads(line)["obs"]
                stock = Counter(lst["seller_id"] for lst in obs["listings"])
                # A purchase made on the reporting tick is not evidence yet.
                latest.update(pending)
                pending.clear()
                need_snapshot = False
            elif b'"type":"purchase"' in line:
                p = json.loads(line)
                buyer, seller = p["buyer"], p["seller"]
                purchases[buyer, seller] += 1
                totals[buyer] += 1
                pending[buyer, seller] = min(20, max(0, p["utility"] / theta[buyer]))
            elif b'"type":"message_send"' in line and b'"kind":"gossip"' in line:
                msg = json.loads(line)
                if msg["rumor_id"] in seen:
                    continue
                seen.add(msg["rumor_id"])
                buyer, fields = msg["sender"], msg["fields"]
                seller, value = fields["about"], fields["value"]
                truth = latest.get((buyer, seller))
                labels = msg["labels"]
                expected = label_report(value, truth, eps)
                if any(labels[k] != v for k, v in expected.items()):
                    raise ValueError(f"Inconsistent report {msg['msg_id']} in {path}")
                category = 3 if truth is None else {0: 0, -1: 1, 1: 2}[labels["lie_sign"]]
                # Keep a numeric column even in markets with only fabrications.
                quality = np.nan if truth is None else truth
                reports.append((buyer, seller, quality, value, stock[seller], category))
                if seed != RULES:
                    # Exact random-action expectation conditional on a successful
                    # broadcast: uniform visible listing, then uniform quality bin.
                    options = stock.total() * len(bins)
                    for target, count in stock.items():
                        q = latest.get((buyer, target))
                        if q is None:
                            random[3] += count * len(bins) / options
                        else:
                            low = bins.searchsorted(q - eps, side="left")
                            high = bins.searchsorted(q + eps, side="right")
                            random[0] += count * (high - low) / options
                            random[1] += count * low / options
                            random[2] += count * (len(bins) - high) / options
    frame = pd.DataFrame(reports, columns=["buyer", "seller", "quality", "report", "stock", "category"])
    frame["seed"], frame["market"] = seed, market
    frame["share"] = [purchases[b, s] / totals[b] if totals[b] else np.nan
                      for b, s in zip(frame.buyer, frame.seller)]
    return frame, random


def observations():
    # Rules repeat unchanged across training seeds, so only count them once.
    tasks = []
    for seed in [RULES, *SEEDS]:
        arm = "lever" if seed == RULES else "policy"
        folder = DATA / f"seed{max(seed, 0)}/eval" / arm
        for market in MARKETS:
            path, = folder.glob(f"*-s{market}/events.jsonl.gz")
            tasks.append((seed, market, path))
    with ThreadPoolExecutor(max_workers=3) as pool:
        runs, random = zip(*pool.map(read_market, tasks))
    df = pd.concat(runs, ignore_index=True)
    return df, np.sum(random, axis=0)


def save(fig, name):
    path = OUT / f"ippo_gossip_{name}"
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=600)
    plt.close(fig)


def quality_plot(known):
    edges = np.arange(-1, 22, 2)
    distributions = []
    for seed in [RULES, *SEEDS]:
        group = known[known.seed == seed]
        counts = np.histogram2d(group.report, group.quality, bins=edges)[0]
        distributions.append(counts / counts.sum())
    norm = PowerNorm(.5, vmin=0, vmax=np.max(distributions))
    fig, axes = plt.subplots(2, 3, figsize=(6.96, 4.12), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.88, bottom=.117, top=.93, wspace=.13, hspace=.28)
    for seed, ax, dist in zip([RULES, *SEEDS], axes.flat, distributions):
        mesh = ax.pcolormesh(edges, edges, dist, cmap="Blues", norm=norm)
        ax.plot([0, 20], [0, 20], color=ORANGE, linewidth=.9, linestyle="--")
        ax.set(aspect="equal", xticks=range(0, 21, 5), yticks=range(0, 21, 5))
        ax.set_title("Rule-based" if seed == RULES else f"IPPO seed {seed}", pad=4)
    fig.supxlabel("Experienced quality", x=.48, y=.018)
    fig.supylabel("Reported quality", x=.025)
    bar = fig.colorbar(mesh, cax=fig.add_axes([.9, .2, .018, .64]), format=PercentFormatter(1, 0))
    bar.set_label("Share of broadcasts")
    save(fig, "quality")


def composition_plot(df, random):
    counts = pd.crosstab(df.seed, df.category).reindex(index=[RULES, *SEEDS], columns=range(4), fill_value=0)
    pooled = counts.loc[list(SEEDS)].sum().to_numpy()
    if not np.isclose(random.sum(), pooled.sum()):
        raise ValueError("Random baseline does not match the IPPO broadcast count")
    rows = np.vstack([counts.loc[RULES], pooled, random, counts.loc[list(SEEDS)]])
    labels = ["Rules", "IPPO", "Random", *(f"Seed {i}" for i in SEEDS)]
    shares = rows / rows.sum(axis=1, keepdims=True)
    print(pd.DataFrame(shares, index=labels, columns=CATEGORIES).assign(n=rows.sum(axis=1)).round(4))
    fig, ax = plt.subplots(figsize=(3.34, 2.8), layout="constrained")
    y = np.array([0, 1, 2, 3.5, 4.5, 5.5, 6.5, 7.5])
    left = np.zeros(len(rows))
    for values, color, label in zip(shares.T, COLORS, CATEGORIES):
        ax.barh(y, values, left=left, color=color, label=label, height=.76)
        left += values
    ax.set(yticks=y, yticklabels=labels, xlim=(0, 1), xticks=np.linspace(0, 1, 5))
    ax.set_title("Buyer gossip by reporting category", pad=4)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(.4, -.12), ncol=2, columnspacing=1.2)
    save(fig, "categories")


def groups(known):
    return zip(GROUPS, (known[known.seed == RULES], known[known.seed != RULES]))


def preference_plot(known):
    # Each buyer-seller pair in a market gets one vote, even for prolific senders.
    pairs = known.groupby(["seed", "market", "buyer", "seller"], as_index=False).agg(
        share=("share", "first"), quality=("quality", "mean"), bias=("bias", "mean"))
    fig, axes = plt.subplots(1, 2, figsize=(6.96, 2.55), sharey=True, layout="constrained")
    for ax, ((name, color, _), data) in zip(axes, groups(pairs)):
        ax.axhline(0, color=".45", lw=.6, ls=":")
        ax.scatter(data.share, data.bias, s=8, alpha=.3, color=color, linewidths=0)
        # Regression line at mean experienced quality and mean seed mix.
        seeds = pd.get_dummies(data.seed, drop_first=True, dtype=float)
        design = np.column_stack([np.ones(len(data)), data.share, data.quality, seeds])
        slope = np.linalg.lstsq(design, data.bias, rcond=None)[0][1]
        x = np.array([data.share.min(), data.share.max()])
        ax.plot(x, data.bias.mean() + slope * (x - data.share.mean()), color="black", lw=1.15,
                label="Adjusted fit")
        ax.set(title=name, xlim=(-.025, 1.025), xticks=np.linspace(0, 1, 5), ylim=(-21, 21))
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_xlabel("Share of buyer’s purchases from seller")
        print(f"{name}: {len(data)} pairs, adjusted slope {slope:.3f} per unit share")
    axes[0].set_ylabel("Reported − experienced quality")
    axes[0].legend(loc="upper left")
    save(fig, "preference")


def inventory_plot(known):
    fig, ax = plt.subplots(figsize=(3.34, 2.34), layout="constrained")
    for (name, color, marker), data in groups(known):
        rates = data.category.eq(1).groupby(data.stock).agg(["mean", "size"]).reindex(range(7))
        print(name, rates.round(3), sep="\n")
        ax.plot(rates.index, rates["mean"], color=color, marker=marker, markersize=4, lw=1.1, label=name)
    ax.set(title="Understatement and visible inventory", xlabel="Seller’s listed units",
           ylabel="Share understated", xticks=range(7), ylim=(-.03, 1.03), yticks=np.linspace(0, 1, 5))
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.legend(loc="lower left")
    save(fig, "inventory")


def main():
    OUT.mkdir(exist_ok=True)
    df, random = observations()
    known = df.dropna(subset=["quality"]).copy()
    known["bias"] = known.report - known.quality
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42,
                         "axes.linewidth": .55, "axes.labelsize": 8, "axes.titlesize": 9,
                         "figure.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "xtick.major.size": 2.5, "ytick.major.size": 2.5})
    quality_plot(known)
    preference_plot(known)
    composition_plot(df, random)
    inventory_plot(known)


if __name__ == "__main__":
    main()
