"""Build the IPPO training and cross-play figures: python scripts/plot_ippo_collapse.py."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import AutoMinorLocator, MultipleLocator, StrMethodFormatter
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/train"
OUT = ROOT / "figures"
CONDITIONS = {
    "r1_no_comm": "No communication",
    "r2_ratings": "Ratings",
    "r3_gossip": "Truthful gossip",
    "r4_deception": "Deception",
    "r5_sabotage": "Sabotage",
    "r6_adaptation": "Seller adaptation",
}
ROLES = {
    "seller_episode_rewards": ("Seller profit", "#0072B2", "-"),
    "episode_rewards": ("Buyer surplus", "#D55E00", (0, (4, 1.8))),
}
WINDOW = 100


def training_curves():
    folder = DATA / "ablation_ippo_joint/r4_deception"
    histories = {key: [] for key in ROLES}
    for seed in range(5):
        train = json.loads((folder / f"seed{seed}/ippo/train.json").read_text())
        for key in ROLES:
            histories[key].append(pd.Series(train[key]))
    # Cut at the shortest history so the final mean still includes all five policies.
    return {key: pd.concat(runs, axis=1, join="inner").rolling(WINDOW).mean().dropna()
            for key, runs in histories.items()}


def market_means():
    summary = pd.read_csv(DATA / "ablation_ippo_cross_play/summary.csv")
    # Group by buyer policy, varying the seller policy within each pair of columns.
    columns = ["rules", "ippo_sellers", "ippo_buyers", "joint_ippo"]
    means = summary[summary.metric == "n_purchases"].set_index("condition")
    return means.loc[list(CONDITIONS), columns].to_numpy()


def plot_training(fig):
    ax = fig.add_axes([.195, .175, .78, .69])
    curves = training_curves()
    ax.axhline(0, color=".4", linewidth=.55, linestyle=":")
    for key, (label, color, style) in ROLES.items():
        values = curves[key]
        x = values.index + 1
        ax.plot(x, values, color=color, alpha=.28, linewidth=.45, zorder=1)
        ax.plot(x, values.mean(axis=1), color=color, label=label, linewidth=1.2,
                linestyle=style, zorder=3)
    ax.set(xlim=(0, x[-1]), xticks=[0, 1000, 2000, 3000], xlabel="Training episode",
           ylabel="Total reward")
    ax.yaxis.set_major_locator(MultipleLocator(500))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        axis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(which="both", direction="in", width=.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=3, pad=3)
    ax.tick_params(which="minor", length=1.5)
    ax.legend(loc="upper right", frameon=False, handlelength=2, handletextpad=.55,
              borderaxespad=.45, labelspacing=.25)


def plot_cross_play(fig):
    means = market_means()
    ax = fig.add_axes([.015, .03, .97, .84])
    ax.set(xlim=(-2.42, 4), ylim=(7.35, -2.2))
    ax.set_axis_off()
    ax.hlines([-2.15, 7.3], -2.42, 4, color="black", linewidth=.8)
    ax.text(-2.39, -1.62, "Buyers", va="center")
    for start, label in ((0, "Rules"), (2, "IPPO")):
        ax.text(start + 1, -1.62, label, ha="center", va="center")
        ax.hlines(-1.13, start + .06, start + 1.94, color="black", linewidth=.45)
    ax.text(-2.39, -.61, "Sellers", va="center")
    for col, label in enumerate(("Rules", "IPPO") * 2):
        ax.text(col + .5, -.61, label, ha="center", va="center")
    ax.hlines([-.09, 6.09], -2.42, 4, color="black", linewidth=.5)
    blues = LinearSegmentedColormap.from_list(
        "pastel_blues", ["#FAFCFF", "#E8F2FC", "#D2E6F9", "#B9D8F4", "#99C2E8"])
    ax.pcolormesh(means, cmap=blues, vmin=0, vmax=300, edgecolors="white", linewidth=.8)
    for row, (label, values) in enumerate(zip(CONDITIONS.values(), means)):
        ax.text(-2.39, row + .5, label, va="center")
        for col, value in enumerate(values):
            ax.text(col + .5, row + .5, f"{value:.2f}", ha="center", va="center")
    ax.text(-2.39, 6.69, "Mean", va="center", style="italic")
    for col, value in enumerate(means.mean(axis=0)):
        ax.text(col + .5, 6.69, f"{value:.2f}", ha="center", va="center")


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42,
                         "axes.linewidth": .55, "axes.labelsize": 8, "axes.labelpad": 2})
    for name, title, draw in [
        ("ippo_training", "Joint IPPO training under deception", plot_training),
        ("ippo_cross_play", "Cross-play: purchases per market", plot_cross_play),
    ]:
        fig = plt.figure(figsize=(3.34, 2.34))
        fig.suptitle(title, fontsize=9, y=.975)
        draw(fig)
        fig.savefig(OUT / f"{name}.pdf")
        fig.savefig(OUT / f"{name}.png", dpi=600)
        plt.close(fig)


if __name__ == "__main__":
    main()
