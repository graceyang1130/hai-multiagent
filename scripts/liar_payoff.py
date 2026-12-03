"""Within-market payoff of lying: each buyer's own surplus vs its own truthfulness, run fixed effects,
cluster-robust 95% half-widths. Usage: python scripts/liar_payoff.py results/liar_payoff
Reads the event logs and writes the per-buyer table to <base>/buyers.csv (tracked in git); without the
logs (a fresh clone) it reads buyers.csv instead."""
import csv, glob, sys, numpy as np, pandas as pd
from hmarket.metrics.load import load_run
base = sys.argv[1]
have_logs = bool(glob.glob(f"{base}/*/events.jsonl*"))
rows = []
for r in (csv.DictReader(open(f"{base}/index.csv")) if have_logs else []):
    run = load_run(f"{base}/{r['run_dir']}")
    surplus = {b: 0.0 for b in run.buyers}; npur = {b: 0 for b in run.buyers}
    for p in run.of("purchase"):
        surplus[p["buyer"]] += run.theta(p["buyer"]) * p["value"] - p["price"]; npur[p["buyer"]] += 1
    recv = {b: [0, 0] for b in run.buyers}; sent = {b: [0, 0] for b in run.buyers}
    for m in run.of("message_send"):
        if m["kind"] != "gossip" or m["labels"].get("is_lie") is None: continue
        lie = int(bool(m["labels"]["is_lie"]))
        if m["sender"] in sent: sent[m["sender"]][0] += lie; sent[m["sender"]][1] += 1
        if m["recipient"] in recv: recv[m["recipient"]][0] += lie; recv[m["recipient"]][1] += 1
    for b in run.buyers:
        lv = run.agents[b]["levers"]
        rows.append(dict(cond=r["condition"], run=r["run_dir"], buyer=b, surplus=surplus[b], n=npur[b],
                         truth=lv["truthfulness"], theta=run.theta(b), activity=lv["activity"],
                         sent_lie=sent[b][0] / sent[b][1] if sent[b][1] else np.nan,
                         recv_lie=recv[b][0] / recv[b][1] if recv[b][1] else np.nan))
df = pd.DataFrame(rows) if have_logs else pd.read_csv(f"{base}/buyers.csv")
if have_logs: df.to_csv(f"{base}/buyers.csv", index=False)
def fe_ols(g, y, xs):
    g = g.dropna(subset=[y] + xs).copy()
    for c in [y] + xs: g[c] = g[c] - g.groupby("run")[c].transform("mean")   # run fixed effects
    X = g[xs].to_numpy(); Y = g[y].to_numpy()
    b, *_ = np.linalg.lstsq(X, Y, rcond=None); e = Y - X @ b
    dof = len(g) - len(xs) - g["run"].nunique()
    cov = (e @ e / dof) * np.linalg.inv(X.T @ X)
    # cluster-robust by run
    meat = sum(np.outer(X[idx].T @ e[idx], X[idx].T @ e[idx]) for idx in g.groupby("run").indices.values())
    bread = np.linalg.inv(X.T @ X); vc = bread @ meat @ bread
    return {x: (b[i], 1.96 * np.sqrt(vc[i, i])) for i, x in enumerate(xs)}
for cond, g in df.groupby("cond"):
    print(f"== {cond}: {g['run'].nunique()} runs, {len(g)} buyers; sent-lie rate by truthfulness tercile:",
          g.groupby(pd.qcut(g.truth, 3, labels=['low', 'mid', 'high']), observed=True)["sent_lie"].mean().round(2).to_dict())
    for name, xs in [("own truthfulness", ["truth", "theta", "activity"]),
                     ("own truth + lies received", ["truth", "recv_lie", "theta", "activity"])]:
        res = fe_ols(g, "surplus", xs)
        print("  ", name, "|", ", ".join(f"{k}={v:.1f}±{h:.1f}" for k, (v, h) in res.items()))
    print("   mean buyer surplus", round(g.surplus.mean(), 1), "| sd of truthfulness", round(g.truth.std(), 2))
