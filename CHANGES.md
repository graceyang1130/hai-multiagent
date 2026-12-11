# Marketplace experiment changes

The **classic marketplace** now has a joint IPPO experiment and a cross-play diagnostic. The **shopping-list marketplace** is a separate experiment with fixed-price sellers, four buyer information conditions, and a focal LLM pilot.

## Shopping-list marketplace

Twenty buyers each need one unit of five distinct items drawn from A–J. Their item lists and private quality minimums stay fixed across six shopping cycles. Five sellers specialize in four items each, so each item has two suppliers. Prices stay fixed; quality varies by seller and item and is revealed only after purchase.

Each cycle renews stock, open slots, and a 30-unit allowance. Unspent cash expires, but evidence carries forward. A buyer can buy one unit per shopping turn for an unfilled slot. A unit that falls below the buyer’s minimum still costs money and leaves the slot open. The reward is **−total spending + 12 per filled slot + 0.25 per quality point above that slot’s minimum**. There is no separate penalty for an unfilled slot.

Only the buyers learn. The four conditions are **no reports**, **truthful public ratings**, **ratings plus truthful private gossip**, and **ratings plus private gossip that can misreport quality**. Reports refer to a specific seller–item pair and must be based on a purchase. The [shopping config](configs/experiments/shopping_lists.yaml) controls prices, stock, quality distributions, budgets, and reward weights. Each condition has five independent training runs evaluated on the same 20 held-out market seeds (200–219).

## Classic marketplace: joint IPPO and cross-play

All 20 buyers share one learned policy, and all five sellers share a separate learned policy. Agents act on local observations and learn from their own rewards; sellers earn sale price minus unit cost. The once-per-minute purchase cap is removed in both the joint IPPO and matched rule-based markets. Sellers can choose prices for new listings in all six conditions; they can reprice existing listings only in seller adaptation.

The six conditions are no communication, ratings, truthful gossip, deception, sabotage, and seller adaptation. Each condition has five training seeds and 20 matched held-out markets per seed. Cross-play adds two evaluations without retraining: **IPPO buyers with rule-based sellers**, and **rule-based buyers with IPPO sellers**. Together with the saved all-rule and joint-IPPO runs, these separate the roles’ contributions to the drop in trade. This diagnostic does not use the shopping-list market.

## Focal shopping LLM study

The [LLM config](configs/experiments/shopping_llm.yaml) pins **Qwen 3.6 35B-A3B FP8**, served by **vLLM** on one Oscar L40S. In each of the four shopping conditions, the pilot pairs an all-IPPO market with one where Qwen replaces only buyer 0. The other 19 buyers keep the same frozen IPPO policy from training seed 0. Five matched market seeds (200–204) per condition give 20 pairs; no model is retrained.

Qwen sees the focal buyer’s private needs, current listings, budget, and the same evidence summaries as IPPO—not hidden stock quality or other buyers’ minimums. It returns JSON choices for buying, rating, and gossip. The simulator enforces the same action eligibility and truthfulness rules as for IPPO.

The full study keeps that focal comparison but expands to all five frozen training seeds per
condition and all 20 held-out market seeds (200–219), for **400 matched pairs**.

## Where to find results

| Experiment | Results | What to open |
|---|---|---|
| Shopping-list IPPO | [`results/train/shopping_lists/`](results/train/shopping_lists/) | `<condition>/seed<N>/eval.csv` for held-out metrics; `train.json` for learning curves; `policy/` for event logs. The full-information calibration is under `no_reports/oracle/`. |
| Classic joint IPPO | [`results/train/ablation_ippo_joint/`](results/train/ablation_ippo_joint/) | `<condition>/seed<N>/eval/eval.csv` for the paired rule-based comparison; `ippo/` for both checkpoints, training logs, and TensorBoard events. |
| Classic cross-play | [`results/train/ablation_ippo_cross_play/`](results/train/ablation_ippo_cross_play/) | [`summary.csv`](results/train/ablation_ippo_cross_play/summary.csv) for all four market compositions; `<condition>/seed<N>/eval.csv` for matched rows. |
| Focal shopping LLM pilot | [`results/train/shopping_llm/`](results/train/shopping_llm/) | `<condition>/eval.csv` for focal and market-wide comparisons; `metadata.json` for checkpoint and model provenance; `usage.json` and `llm/` for usage and decision logs. |
| Full focal shopping LLM study | [`results/train/shopping_llm_full/`](results/train/shopping_llm_full/) | `<condition>/seed<N>/eval.csv` for matched outcomes, with the same provenance, usage, and event logs as the pilot. |

Checkpoints and raw event logs are local Oscar artifacts, not tracked in Git. See the [README](README.md#training-a-learned-agent) for launch commands.
