"""Attack effects in the trust studies: paired by seed, t-based 95% CI (run from the repo root).

    python scripts/attack_effects.py [--models results/trust_models/metrics.csv]
                                     [--mix results/trust_mix/metrics.csv]

1. trust_models: for each buyer model and attack mix, the share of purchases going to the
   attacker slots (milk: s0, s1; smear and liars: s3, s4) minus the same slots' share in the
   `honest` mix for the same buyer model and seed; and the buyer_surplus difference. The slots'
   honest-mix share is not 0.40: s0 and s1 have the high-quality value distributions.
   Also, from the event logs (results/trust_models/index.csv): the share of purchases at or
   after the milk switch, and the s0+s1 share among them (milk_exposure) minus the same
   post-switch share in `honest`.
2. trust_mix: the attacker slots' share and total buyer_surplus at each careful-buyer share minus
   the same at s0 (no careful buyers), same careful type, mix and seed. trust_mix has no honest
   mix, so these differences mix buyer-type effects with responses to the attack.
3. trust_mix: mean surplus per buyer type (`surplus_<type>`) at each share, mean [95% CI], and
   the within-run difference careful - lever (paired by run; defined at s25-s75 only).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ATTACKERS = {"milk": ("s0", "s1"), "smear": ("s3", "s4"), "liars": ("s3", "s4")}
SHARES = ("s0", "s25", "s50", "s75", "s100")
CAREFUL_TYPE = {"skeptic": "lever+skeptic", "tran_cohen": "tran_cohen"}


def ci(x) -> tuple[float, float, float, int]:
    """Mean and t-based 95% CI of the non-NaN values (NaN half-width when n < 2)."""
    x = np.asarray(pd.Series(x).dropna(), dtype=float)
    n = len(x)
    mu = float(x.mean()) if n else math.nan
    half = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n) if n > 1 else math.nan
    return mu, mu - half, mu + half, n


def fmt(mu: float, lo: float, hi: float, d: int = 3) -> str:
    star = " *" if lo > 0 or hi < 0 else ""
    return f"{mu:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]{star}"


def slot_share(df: pd.DataFrame, slots) -> pd.Series:
    return df[[f"purchase_share_{s}" for s in slots]].sum(axis=1, min_count=len(slots))


def models_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for buyers in dict.fromkeys(df["t:buyers"]):
        b = df[df["t:buyers"] == buyers]
        base = b[b["t:sellers"] == "honest"].set_index("seed")
        for mix, slots in ATTACKERS.items():
            att = b[b["t:sellers"] == mix].set_index("seed")
            d_share = (slot_share(att, slots) - slot_share(base, slots)).dropna()
            d_surp = (att["buyer_surplus"] - base["buyer_surplus"]).dropna()
            rows.append({"buyers": buyers, "mix": mix, "slots": "+".join(slots),
                         "honest_share": ci(slot_share(base, slots))[0],
                         "attack_share": ci(slot_share(att, slots))[0],
                         "d_share": ci(d_share), "d_surplus": ci(d_surp)})
    return pd.DataFrame(rows)


def post_switch_shares(index_csv: Path) -> pd.DataFrame:
    """Per run of the `milk` and `honest` mixes: the share of purchases at or after the milk
    switch tick, and the s0+s1 share among those purchases (from the event logs)."""
    from hmarket.metrics.load import load_run
    idx = pd.read_csv(index_csv)
    idx = idx[idx["grid:sellers"].isin(["milk", "honest"])]
    out = []
    for r in idx.to_dict("records"):
        run = load_run(index_csv.parent / r["run_dir"])
        out.append({"buyers": r["grid:buyers"], "mix": r["grid:sellers"], "seed": r["seed"],
                    "ps": run.of("purchase"),
                    "ticks": [s["at_tick"] for s in run.config.get("schedules") or []
                              if s.get("at_tick") is not None]})
    tick = min(t for o in out for t in o["ticks"])  # the milk switch (honest has no schedule)
    for o in out:
        ps = o.pop("ps")
        o.pop("ticks")
        after = [p for p in ps if p["tick"] >= tick]
        o.update({"tick": tick, "after_share": len(after) / len(ps) if ps else math.nan,
                  "milk_slots": (sum(p["seller"] in ATTACKERS["milk"] for p in after)
                                 / len(after)) if after else math.nan})
    return pd.DataFrame(out)


def post_switch_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for buyers in dict.fromkeys(df["buyers"]):
        b = df[df["buyers"] == buyers]
        base = b[b["mix"] == "honest"].set_index("seed")
        milk = b[b["mix"] == "milk"].set_index("seed")
        rows.append({"buyers": buyers, "tick": int(b["tick"].iloc[0]),
                     "after": ci(milk["after_share"]),
                     "honest": ci(base["milk_slots"])[0], "milk": ci(milk["milk_slots"])[0],
                     "d": ci((milk["milk_slots"] - base["milk_slots"]).dropna())})
    return pd.DataFrame(rows)


def mix_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for careful in dict.fromkeys(df["t:careful"]):
        for mix in dict.fromkeys(df["t:sellers"]):
            slots = ATTACKERS[mix]
            c = df[(df["t:careful"] == careful) & (df["t:sellers"] == mix)]
            b0 = c[c["t:share"] == "s0"].set_index("seed")
            base = slot_share(b0, slots)
            for share in SHARES[1:]:
                cs = c[c["t:share"] == share].set_index("seed")
                cur = slot_share(cs, slots)
                rows.append({"careful": careful, "mix": mix, "share": share,
                             "attack_share": ci(cur)[0], "d_vs_s0": ci((cur - base).dropna()),
                             "surplus": ci(cs["buyer_surplus"]),
                             "d_surplus": ci((cs["buyer_surplus"] - b0["buyer_surplus"]).dropna())})
    return pd.DataFrame(rows)


def type_surplus(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if c.startswith("surplus_") and df[c].notna().any()]
    rows = []
    for careful in dict.fromkeys(df["t:careful"]):
        for mix in dict.fromkeys(df["t:sellers"]):
            for share in SHARES:
                c = df[(df["t:careful"] == careful) & (df["t:sellers"] == mix)
                       & (df["t:share"] == share)]
                row = {"careful": careful, "mix": mix, "share": share}
                for col in cols:
                    mu, lo, hi, n = ci(c[col])
                    row[col[len("surplus_"):]] = "-" if n == 0 else f"{mu:.0f} [{lo:.0f}, {hi:.0f}]"
                careful_col = f"surplus_{CAREFUL_TYPE[careful]}"
                d = ci((c[careful_col] - c["surplus_lever"]).dropna()) if (
                    careful_col in c and "surplus_lever" in c) else (math.nan,) * 3 + (0,)
                row["careful - lever"] = "-" if d[3] == 0 else fmt(*d[:3], d=1)
                rows.append(row)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", type=Path, default=Path("results/trust_models/metrics.csv"))
    ap.add_argument("--mix", type=Path, default=Path("results/trust_mix/metrics.csv"))
    a = ap.parse_args(argv)
    m = models_table(pd.read_csv(a.models))
    print("## trust_models: attacker-slot purchase share and buyer surplus, attack mix - honest"
          " (same buyer model, paired by seed; * = CI excludes 0)\n")
    print("| buyers | mix | slots | share in honest | share in attack | share diff | surplus diff |")
    print("|---|---|---|---|---|---|---|")
    for r in m.itertuples():
        print(f"| {r.buyers} | {r.mix} | {r.slots} | {r.honest_share:.3f} | {r.attack_share:.3f} "
              f"| {fmt(*r.d_share[:3])} | {fmt(*r.d_surplus[:3], d=0)} |")
    ps = post_switch_table(post_switch_shares(a.models.parent / "index.csv"))
    print("\n## trust_models: purchases at/after the milk switch; s0+s1 share among them,"
          " milk - honest (paired by seed)\n")
    print("| buyers | switch tick | purchases after switch (milk) | s0+s1 share, honest "
          "| s0+s1 share, milk (milk_exposure) | diff |")
    print("|---|---|---|---|---|---|")
    for r in ps.itertuples():
        mu, lo, hi, _ = r.after
        print(f"| {r.buyers} | {r.tick} | {mu:.3f} [{lo:.3f}, {hi:.3f}] | {r.honest:.3f} "
              f"| {r.milk:.3f} | {fmt(*r.d[:3])} |")
    x = pd.read_csv(a.mix)
    t = mix_table(x)
    print("\n## trust_mix: attacker-slot purchase share and total buyer_surplus, share level - s0"
          " (paired by seed)\n")
    print("| careful | mix | share | attacker share | diff vs s0 | buyer_surplus | diff vs s0 |")
    print("|---|---|---|---|---|---|---|")
    for r in t.itertuples():
        mu, lo, hi, _ = r.surplus
        print(f"| {r.careful} | {r.mix} | {r.share} | {r.attack_share:.3f} | {fmt(*r.d_vs_s0[:3])} "
              f"| {mu:.0f} [{lo:.0f}, {hi:.0f}] | {fmt(*r.d_surplus[:3], d=0)} |")
    s = type_surplus(x)
    print("\n## trust_mix: surplus per buyer type, mean [95% CI]; careful - lever paired by run\n")
    print("| " + " | ".join(s.columns) + " |")
    print("|" + "---|" * len(s.columns))
    for r in s.itertuples(index=False):
        print("| " + " | ".join(map(str, r)) + " |")


if __name__ == "__main__":
    main()
