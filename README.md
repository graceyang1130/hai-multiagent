# hai-multiagent

CSCI 1952A (Brown, Fall 2026) final project: Alex Tran, Grace Yang, Eric Wu.

**Question:** how do self-interested agents behave in a repeated buyer/seller market? How do
incentives, strategic communication (gossip, deception, sabotage) and reputation shape trust
and outcomes? Goals and sources are in [`CLAUDE.md`](CLAUDE.md) and the proposal PDF.

`hmarket` is our testbed: a deterministic market simulator. Behavior comes from tunable
**levers**, every message and trade goes into a labeled event log, and the same engine can run
rule-based, RL or LLM agents.

## Where we are (2026-11-27)

**Experiment-ready.** The decisions that blocked experiments are settled (see
[`docs/decisions.md`](docs/decisions.md)), and the learned-agent pipeline (BC, then PPO, then paired
evaluation against lever agents) works end to end.

**Built, reviewed and tested** (352 tests pass; the 2 live-LLM tests pass with `HMARKET_LLM_LIVE=1`). All work lives on
branch `grace` (pushed to GitHub).

- **Engine:**
  - 30-minute runs in 5-second ticks (360);
  - at most one purchase per buyer per clock minute;
  - agents are never told the time, and an optional end warning can be turned on;
  - deterministic: the same config and seed produce a byte-identical log.
- **Lever agents:** boundedly rational buyers and sellers driven by about 30 continuous levers.
- **Communication:**
  - ratings board, gossip over a network, complaints, seller ads and rival (sabotage) claims;
  - every message has natural-language `text` plus structured `fields`.
- **Ground-truth labels:** lies, fabrications, sabotage and distortion, plus rumor provenance.
  Agents never see them.
- **Metrics and benchmarks:**
  - metrics: efficiency, deception, trust/reputation accuracy and rumor diffusion;
  - benchmarks: the welfare upper bound (MILP), Maki–Thompson/DeGroot/cascade diffusion, and
    logit-Bertrand markup;
  - fits: QRE/EWA.
- **Learned-agent plumbing:**
  - a PettingZoo env for RL;
  - an LLM agent wrapper with a pluggable OpenAI-compatible client (default Qwen via Ollama);
  - a dataset loader that turns logs into (obs, action, action_prob, reward) for training.
- **Sweeps:**
  - Latin-hypercube sweeps with held-out conditions;
  - a calibration grid that sets the defaults so honest and deceptive sellers earn comparable
    profits (ratio 0.97, all grid points 0.88-1.03).

- **Studies and analysis:** `sweeps/study.py` runs named conditions x seeds (ablation ladder,
  small LLM market); `analysis/table.py` turns an index into `metrics.csv` and `summary.csv`.
- **Training:** `train/bc.py`, `train/ppo.py`, `train/evaluate.py` for one learned buyer or seller.

**Smoke run (2 seeds, `results/smoke/`):** buyer_surplus by rung r1..r6 = 707, 672, 706, 1034,
721, 729. BC val_acc 0.880. PPO for 20 000 steps took 100 s (training reward rose from a
first-30 mean of 4.7 to a last-30 mean of 8.4). Evaluated with sampled actions (R37) on seeds
100-104, the learned buyer earned 18.6, -12.4, 17.5, -9.2, 16.9 against 54.9, 7.6, 14.1, 41.6,
48.5 for the lever buyer: mean_diff -27.1, 95% bootstrap CI [-41.7, -11.6]. It buys, but is
worse than the lever buyer; the earlier "earns 0" result was the argmax-always-waits artifact
(R36). A 20k-step smoke policy is a pipeline check, not a finding.

**Notes for the team:**
- Rumors die at the first hop about half the time (unseen-sender trust prior 0.5), so diffusion
  studies should seed several rumors per run.
- At the new defaults buyers end with ~3 of 100 cash (budget-bound), and sell-through barely
  changes with reputation (0.895 vs 0.890) while buyer surplus and top-seller share do respond.

**First Oscar results (2026-11-30, 200 seeds; `results/ablation_200/paired.csv`).** Same-seed
differences between adjacent rungs, 95% CI; * = CI excludes 0. Lie labels follow R39.

| Step | Buyer surplus | Seller profit | Belief error | Price-value corr |
|---|---|---|---|---|
| r1 -> r2 ratings | +21 [11, 31] * | -0.2 | -1.03 * | 0.00 |
| r2 -> r3 gossip (truthful) | +2 | -0.2 | -0.07 * | 0.00 |
| r3 -> r4 claims + lying | +153 [112, 195] * | -10.8 * | +0.23 * | 0.00 |
| r4 -> r5 sabotage | +11 | -1.3 | +0.23 * | 0.00 |
| r5 -> r6 seller adaptation | -168 [-203, -133] * | +18.0 * | +0.40 * | -0.10 * |

- Information channels move beliefs a lot and welfare a little (ratings: belief error -1.03,
  buyer surplus +21); sabotage worsens beliefs but not outcomes.
- Seller adaptation is the largest welfare effect: it moves surplus from buyers to sellers and
  makes prices less informative.
- Lying helps buyers. r4 adds seller claims and lying together, but the diffusion sweep
  (`results/diffusion_200`, 600 runs) isolates buyer truthfulness: the least truthful quartile
  has buyer surplus 735 vs 566 for the most truthful, seller profit 126 vs 141, more purchases
  (256 vs 243) and worse beliefs (2.19 vs 1.74). The r4 split below isolates the cause.
- Network type barely matters for welfare (buyer surplus 628-658); complete graphs spread rumors
  far wider (reach 0.89 vs 0.19-0.28).
- The facetious sweep is random seller price noise (`lever_seller.py`), not messaging: downward
  moves transfer surplus to buyers and upward ones to sellers.
- LLM study (`results/llm_small`, 2 seeds, qwen2.5:7b-instruct Q4): runs end to end in 24 min,
  too small for any comparison.

**Trust studies, local results (2026-11-30, rerun after the final review; 10 seeds per cell;
`results/trust_models`, `results/trust_mix`, `summary.csv` committed).** Tables come from
`summary.csv` and `python scripts/attack_effects.py` (paired by seed, t-based 95% CI; * = CI
excludes 0). Two design fixes in this rerun:
- Every seller has markup 0.5, facetious_prob 0 and sabotage_rate 0, so an attack mix differs from
  `honest` only in the attackers' own levers. Before, attackers drew these levers at random.
- The milkers switch at tick 90, not 180. Buyers are budget-bound, so at 180 only 0.088 of
  lever-buyer purchases came after the switch (0.629 at tick 60, 0.431 at tick 90; 10 seeds). The
  share of purchases at or after tick 90 in the `milk` mix, by buyer model: lever 0.431, beta_reputation
  0.493, solo_bandit 0.472, skeptic 0.490, tran_cohen 0.332.

The attackers' baseline is not 0.40. s0 and s1 have the high-quality value distributions, so in
the `honest` mix they get more than 2/5 of purchases. Each attack is therefore measured against the
same seller slots in the `honest` mix (milk: s0+s1; smear and liars: s3+s4), for the same buyer
model and seed.

| buyers | mix | share to attacker slots, honest | same, attack | difference | buyer surplus difference |
|---|---|---|---|---|---|
| lever | milk | 0.401 | 0.431 | +0.030 [+0.004, +0.056] * | -19 [-56, +18] |
| lever | smear | 0.412 | 0.408 | -0.004 [-0.029, +0.022] | +37 [-9, +84] |
| lever | liars | 0.412 | 0.441 | +0.029 [+0.008, +0.051] * | +28 [-67, +123] |
| beta_reputation | milk | 0.428 | 0.449 | +0.021 [+0.009, +0.033] * | +5 [-35, +45] |
| beta_reputation | smear | 0.405 | 0.410 | +0.005 [-0.017, +0.027] | +61 [-14, +136] |
| beta_reputation | liars | 0.405 | 0.401 | -0.004 [-0.021, +0.013] | +53 [-33, +139] |
| solo_bandit | milk | 0.414 | 0.403 | -0.011 [-0.029, +0.007] | -19 [-53, +16] |
| solo_bandit | smear | 0.421 | 0.443 | +0.023 [-0.016, +0.061] | -44 [-129, +41] |
| solo_bandit | liars | 0.421 | 0.447 | +0.026 [+0.002, +0.050] * | -21 [-90, +48] |
| skeptic | milk | 0.426 | 0.437 | +0.010 [-0.007, +0.028] | -26 [-65, +13] |
| skeptic | smear | 0.403 | 0.415 | +0.012 [-0.026, +0.050] | +52 [-20, +123] |
| skeptic | liars | 0.403 | 0.441 | +0.038 [-0.001, +0.078] | +39 [-68, +146] |
| tran_cohen | milk | 0.389 | 0.393 | +0.004 [-0.002, +0.011] | -15 [-34, +4] |
| tran_cohen | smear | 0.430 | 0.424 | -0.006 [-0.018, +0.006] | -8 [-68, +52] |
| tran_cohen | liars | 0.430 | 0.424 | -0.005 [-0.019, +0.008] | -22 [-78, +35] |

After the milk switch (purchases at tick 90 or later), the s0+s1 share in `milk` (=
`milk_exposure`) against the same post-switch share in `honest`:

| buyers | honest | milk | difference |
|---|---|---|---|
| lever | 0.400 | 0.470 | +0.070 [+0.011, +0.129] * |
| beta_reputation | 0.429 | 0.471 | +0.042 [+0.017, +0.067] * |
| solo_bandit | 0.470 | 0.447 | -0.023 [-0.063, +0.016] |
| skeptic | 0.450 | 0.470 | +0.020 [-0.018, +0.058] |
| tran_cohen | 0.350 | 0.364 | +0.014 [-0.011, +0.039] |

Buyer surplus and `source_trust_accuracy` (correlation of a lever-family buyer's final trust in a
source with that source's truth rate), mean [95% CI]. solo_bandit's trust accuracy is omitted
(undefined in `honest`) and tran_cohen keeps no source trust:

| buyers | honest | milk | smear | liars |
|---|---|---|---|---|
| lever: surplus | 513 [430, 596] | 493 [385, 602] | 550 [458, 642] | 540 [443, 638] |
| lever: trust accuracy | 0.30 [0.23, 0.37] | 0.15 [0.10, 0.20] | 0.33 [0.28, 0.39] | 0.09 [0.02, 0.15] |
| beta_reputation: surplus | 592 [540, 644] | 597 [551, 644] | 653 [596, 711] | 645 [566, 725] |
| beta_reputation: trust accuracy | 0.27 [0.20, 0.33] | 0.08 [0.00, 0.15] | 0.33 [0.28, 0.37] | 0.10 [0.03, 0.17] |
| solo_bandit: surplus | 543 [430, 656] | 524 [408, 641] | 499 [368, 630] | 522 [359, 685] |
| skeptic: surplus | 617 [536, 697] | 591 [488, 693] | 668 [558, 779] | 656 [561, 750] |
| skeptic: trust accuracy | 0.27 [0.22, 0.32] | 0.05 [-0.03, 0.12] | 0.31 [0.26, 0.37] | 0.06 [-0.00, 0.12] |
| tran_cohen: surplus | 258 [121, 395] | 243 [114, 373] | 250 [116, 384] | 237 [100, 373] |

- **No buyer model avoids the attackers.** No share difference has its CI below 0. Four have CIs
  above 0: lever in milk (+0.030) and liars (+0.029), beta_reputation in milk (+0.021) and solo_bandit
  in liars (+0.026). All differences are at most 0.04 in size.
- **After the switch, lever and beta_reputation buyers buy more from the milkers**, not less: +0.070
  [+0.011, +0.129] and +0.042 [+0.017, +0.067] against the same sellers in `honest`. solo_bandit,
  skeptic and tran_cohen show no detectable change. We have not checked the mechanism.
- **No attack changes buyer surplus detectably** for any buyer model: all 15 surplus CIs include 0.
- **Trust accuracy falls when sellers lie.** For lever, beta_reputation and skeptic buyers,
  `source_trust_accuracy` in `milk` and `liars` (0.05-0.15) is below `honest` and `smear` (0.27-0.33),
  and the CIs do not overlap. Under saboteurs (smear) it stays within the honest CI.
- **tran_cohen buyers earn the least** (237-258 against 493-668 for the others). Within each mix
  their CI lies below every other model's, except solo_bandit's in smear and liars. **Caveat:** the
  tran_cohen arm is mostly random exploration. On the rerun `tran_cohen__honest` cell, 0.888 of its
  purchases come from sellers not (yet) reputable. Those are uniform random affordable listings with
  no price check (mean surplus 1.15; 0.325 negative). A buyer makes about 10.9 purchases per run.
  A seller becomes reputable only after 3 good purchases in a row, and one bad purchase at
  reputation 0 drops it to -0.4, a permanent ban (1.59 of 5 sellers banned per buyer at the end).
  The rule follows Tran & Cohen and the spec. These runs show its short-horizon behavior, not a
  tuned reputation learner.

Careful-buyer share (`trust_mix`). A share of k% makes the first k% of buyer ids (b00, ...)
careful, and the rest are default lever buyers. Ids are not randomized. `s0` is the lever row of
`trust_models` and `s100` is the careful type's row. trust_mix has no honest mix, so its
attacker-share differences combine buyer-type effects with responses to the attack.

Mean surplus per buyer by type in the same runs, and careful minus lever paired by run:

| careful | mix | share | lever buyers | careful buyers | careful - lever |
|---|---|---|---|---|---|
| skeptic | milk | s25 | 27 [22, 31] | 23 [17, 30] | -3.6 [-9.9, +2.7] |
| skeptic | milk | s50 | 34 [29, 40] | 25 [22, 29] | -8.9 [-13.6, -4.2] * |
| skeptic | milk | s75 | 39 [30, 49] | 29 [25, 33] | -10.5 [-19.0, -2.0] * |
| skeptic | smear | s25 | 32 [26, 37] | 20 [13, 27] | -11.9 [-18.4, -5.4] * |
| skeptic | smear | s50 | 36 [29, 43] | 24 [18, 30] | -12.0 [-19.3, -4.6] * |
| skeptic | smear | s75 | 38 [30, 45] | 32 [27, 37] | -5.8 [-13.9, +2.4] |
| tran_cohen | milk | s25 | 26 [22, 30] | 15 [11, 19] | -11.4 [-15.8, -7.1] * |
| tran_cohen | milk | s50 | 27 [21, 33] | 11 [6, 17] | -15.6 [-22.3, -8.9] * |
| tran_cohen | milk | s75 | 30 [23, 37] | 11 [7, 16] | -18.5 [-25.7, -11.3] * |
| tran_cohen | smear | s25 | 29 [21, 37] | 15 [5, 24] | -14.3 [-24.6, -4.0] * |
| tran_cohen | smear | s50 | 32 [24, 40] | 14 [9, 18] | -18.2 [-25.1, -11.3] * |
| tran_cohen | smear | s75 | 31 [19, 42] | 12 [6, 18] | -18.5 [-28.5, -8.6] * |

Total buyer surplus at each share minus s0 (493 in milk, 550 in smear), paired by seed:

| careful | mix | s25 | s50 | s75 | s100 |
|---|---|---|---|---|---|
| skeptic | milk | +24 [-37, +86] | +104 [+30, +178] * | +135 [+56, +215] * | +97 [+13, +182] * |
| skeptic | smear | +24 [-50, +98] | +48 [-43, +140] | +114 [+10, +219] * | +118 [+39, +198] * |
| tran_cohen | milk | -23 [-113, +67] | -110 [-201, -18] * | -172 [-240, -105] * | -250 [-357, -143] * |
| tran_cohen | smear | -44 [-118, +29] | -97 [-203, +10] | -214 [-282, -146] * | -300 [-431, -168] * |

- **Skeptics earn less than the lever buyers in the same market** (CIs below 0 in 4 of 6 cells,
  -9 to -12 per buyer). Yet more skeptics raise total buyer surplus (+97 to +135 from s50 on in milk,
  +114 and +118 at s75 and s100 in smear). Where that gain goes is not settled, because per-type
  means at different shares compare different buyer ids. Careful buyers are always the lowest ids,
  so an id effect is not ruled out either.
- **tran_cohen buyers earn 11-19 less than lever buyers in every cell** (all CIs below 0). Total
  surplus falls as their share grows (s50 milk, and s75 and s100 in both mixes). The caveat above
  applies.
- **The attacker-slot share hardly moves with the careful share.** Only tran_cohen in milk at s50
  (-0.023 [-0.041, -0.006]) and s100 (-0.038 [-0.065, -0.012]) have CIs excluding 0. In
  `trust_models`, tran_cohen's own milk effect against honest is +0.004 [-0.002, +0.011]. So these
  differences come from the lever buyers' milk effect (+0.030), which tran_cohen buyers lack, and
  from tran_cohen's lower s0+s1 share even in `honest` (0.389 vs 0.401). They do not show
  tran_cohen buyers avoiding milkers.

**r4 split (2026-11-30, 200 seeds; `configs/studies/r4_split.yaml`, `results/r4_split/paired.csv`).**
Rung r4 (seller claims, buyer lying and seller lying added together) split into one change per
adjacent condition. Same-seed differences, 95% CI; * = CI excludes 0.

| Change | Buyer surplus | Seller profit | Price paid | Purchases | Belief error |
|---|---|---|---|---|---|
| remove buyer lying, no claims | -164 [-205, -124] * | +17.3 [13.5, 21.1] * | +0.47 * | -17 * | -0.41 * |
| add seller claims (truthful) | +9 [-3, 20] | +4.7 [3.7, 5.8] * | +0.19 * | -6 * | -0.07 * |
| add seller lying | +8 [-32, 47] | -1.7 [-5.5, 2.1] | 0.00 | 0 | -0.04 |
| add buyer lying | +137 [93, 180] * | -13.8 [-17.9, -9.7] * | -0.41 * | +14 * | +0.35 * |
| remove seller lying (from both lying) | +20 [-20, 59] | -1.6 [-5.3, 2.0] | -0.05 | +2 | +0.06 |

- The r3 -> r4 gain (+153 buyer surplus) comes from buyer lying; seller claims and seller lying
  do not move buyer surplus (CIs include 0).
- The herding hypothesis is rejected: demand concentration (`demand_hhi`) does not change with
  buyer lying (0.000 [-0.003, 0.002]), and mean unit value bought is the same (10.19 vs 10.21).
- Mechanism (20 runs per condition): 98% of buyer gossip lies are downward, and final buyer
  beliefs are biased low by -1.03 (vs -0.07 with truthful gossip). By design
  `LeverBuyer._report_value` rewards understating a seller's quality in proportion to scarcity
  (`LIE_GAIN`), so buyers badmouth good sellers to keep scarce stock. Collectively this makes
  buyers pessimistic and pickier on price: they pay less and buy more units, moving surplus from
  sellers to buyers. This is tacit buyer-side collusion from individually motivated lies. The
  diffusion sweep, where sellers adapt prices, shows the same direction (735 vs 566).
- Individual liars do not gain (`configs/studies/liar_payoff.yaml`, `scripts/liar_payoff.py`,
  60 seeds per condition). Each buyer's own surplus regressed on its own truthfulness, with run
  fixed effects and θ and activity controls (cluster-robust 95% CI; mean buyer surplus 40-44):
  - `b_lie_noclaims` (truthfulness Beta(2,5)): +2.5 ± 4.7 per unit of truthfulness;
  - `claims_both`: -3.2 ± 6.1;
  - `b_lie_bimodal` (Beta(0.5,0.5); the least truthful third lies in 53% of gossip, the most
    truthful in 0%): -0.5 ± 2.1.

  Lies a buyer receives have no detectable within-market effect either (-2.0 ± 5.9 to
  +0.1 ± 5.5). So the gain from buyer lying is market-wide, shared by liars and truth-tellers
  alike: an unintended public good, not a private payoff.
- Also: `adversarial_200` (600 runs): sabotage and the buyer-skepticism levers have no detectable
  effect on buyer surplus or seller profit (standardized coefficients within about +-15 surplus,
  CIs include 0); sabotage worsens belief error slightly (+0.07 +- 0.03 per SD). The demand metric
  formerly `surplus_per_purchase` is now `mean_purchase_surplus`.

- **Learned buyer (PPO, 1M steps, 5 training seeds; `results/train/buyer_1m`).** b00 is either
  the lever buyer or the learned policy, on the same 20 held-out seeds (100-119). The lever arm
  doesn't depend on the training seed, so CIs use the 20 eval seeds as the unit, averaging the
  5 policies.

  | market | lever b00 reward | learned b00 reward | learned − lever | other buyers' surplus change |
  |---|---|---|---|---|
  | default (training market) | 24.8 | 63.6 | +38.8 [30.1, 47.5] * | +88 [48, 127] * |
  | honest (5 honest sellers, fixed levers) | 21.2 | 61.3 | +40.2 [30.6, 49.8] * | +17 [-20, 54] |
  | milk (2 build-then-milk, switch at 90) | 21.1 | 64.7 | +43.6 [35.3, 51.9] * | +37 [3, 71] * |
  | smear (2 saboteurs) | 17.1 | 64.0 | +46.9 [38.6, 55.3] * | +61 [26, 96] * |

  - The learned buyer wins on every training seed (default market: 30.7 to 45.2).
  - Neither attack hurts it. Relative to honest: milk +3.3 [-0.8, 7.4], smear +2.7 [-2.2, 7.6].
    The lever buyer isn't detectably hurt either (milk -0.1 [-4.5, 4.3], smear -4.1 [-9.9, 1.7]).
  - How it wins (training seed 2, 8 eval runs re-run locally with event logs; learned vs lever b00):
    - **Patience:** last purchase at tick 320 vs 174. It spreads its budget across the run and
      buys cheaper (mean price 6.7 vs 9.0) and more units (14.6 vs 11.4).
    - **It badmouths:** 8x the gossip (213 vs 27 messages per run), and 53% are lies or
      fabrications, mostly downward ("terrible quality, roughly 0"). It lies most about s0, the
      high-value seller it buys from most. PPO rediscovered, at larger scale, the scarcity
      badmouthing built into the lever buyer.
  - Other buyers gain too (+88 in the default market), which fits the r4 mechanism: downward
    gossip makes the whole market pickier on price. Lying paid nothing privately for lever buyers
    (`liar_payoff`), so the learned buyer's own gain is probably mostly patience. This hasn't been
    tested with its gossip switched off.

- **Learned sellers (PPO, 1M steps from scratch, 5 training seeds; `results/train/seller_{s3,s0}_1m`).**
  Same paired design: the seller slot is either lever or learned, on 20 held-out seeds in the
  default market.

  | slot | lever profit | learned profit | learned − lever | buyer surplus change | price-value corr change |
  |---|---|---|---|---|---|
  | s3 (scam, 25% duds) | 158.4 | 230.8 | +72.4 [46.3, 98.6] * | -20 [-80, 41] | -0.07 [-0.10, -0.04] * |
  | s0 (high quality) | 170.9 | 226.9 | +56.1 [35.4, 76.8] * | -12 [-59, 35] | +0.01 [-0.03, 0.04] |

  Every training seed wins (s3: +66 to +79; s0: +50 to +61). How it wins (training seed 0,
  8 runs re-run locally):
  - **Higher prices, fewer units.** s3 charges 10.9 vs 8.6 for units worth about 10.3-10.7 (the
    lever seller undercuts value) and sells 43 vs 50 units. s0 charges 13.1 vs 10.8. At unit
    cost 5, that margin accounts for the whole profit gain: (10.9-5)x42.6 ≈ 251 vs
    (8.6-5)x49.5 ≈ 179.
  - **Maximal messaging.** It reprices 4x as often and sends 8x as many listing claims, 78% of
    them inflated (lever: 31% for s3, 12% for s0). It also sends sabotage against rivals about
    20x as often. Since `adversarial_200` found that sabotage moves no welfare, the sabotage is
    probably a free action, not the source of the gain; this hasn't been tested with messaging
    switched off.
  - Buyer surplus doesn't fall detectably, but the scam seller's prices track quality less
    (lower price-value correlation).

- **LLM buyers (qwen2.5:7b-instruct, `llm_trust`, 5 seeds per cell; `results/llm_trust`).** The
  market has 8 buyers, 3 sellers and 120 ticks. b00 and b01 are LLM buyers with one persona
  (default, trusting, skeptical, or advisor: a hidden Bayesian buyer's estimates in the prompt), or
  lever buyers in the `lever` arm. The sellers are honest, or adversarial: s0 builds then milks
  (switch at tick 60) and s2 sabotages. Mean surplus per buyer:

  | persona | honest: LLM | honest: lever buyers | honest: LLM − lever (same runs) | adversarial: LLM | adversarial: LLM − lever |
  |---|---|---|---|---|---|
  | lever (control) | 45.1 | 45.1 | 0 | 46.3 | 0 |
  | default | 19.3 | 47.3 | -28.0 [-37.2, -18.8] * | 24.7 | -22.2 [-52.3, 7.8] |
  | trusting | 35.5 | 49.7 | -14.3 [-37.4, 8.9] | 40.7 | -11.1 [-29.0, 6.8] |
  | skeptical | 40.6 | 45.2 | -4.6 [-26.1, 16.9] | 26.8 | -20.8 [-34.2, -7.4] * |
  | advisor | 26.6 | 50.2 | -23.6 [-42.2, -5.0] * | 26.4 | -23.3 [-47.1, 0.5] |

  - **LLM buyers trail lever buyers because they buy fewer units, not worse ones.** They buy 4 to
    8 units per run vs 9.5, at similar or better value per unit (value 12.5-14.4 at prices
    7.7-9.3). Of their ~35 turns, 15-30 end in an `invalid_decision`, all violating rules the
    prompt states:
    - buying twice in one minute: 433, although the prompt says "You have already bought a unit
      this minute";
    - forwarding a message they never received: 429;
    - buying a unit_id that isn't listed: 378;
    - buying a unit already sold: 123;
    - rating a seller they never bought from: 115.

    There were no `llm_error`s, so every reply parsed.
  - **No persona detectably changes how attacks land** (adversarial − honest, paired by seed: all
    CIs include 0). Every arm buys from the milker less, by 2 to 5 points, also not significant.
    The advisor doesn't help: its surplus matches `default`. The reliance weights are near 0 for
    lever buyers as well (they are per-unit slopes of a purchase probability), so they don't
    separate the personas at this size.
  - With 5 seeds per cell these are rough. The clear result is the rule-following gap: a 7B model
    loses about half its buying turns to violations, which swamps any trust effect.

## How a run works

- **Setup:**
  - 5 sellers, each with its own value distribution: high, mid, bimodal, scam (25% duds) and low.
  - 20 buyers with tastes θ, connected on a Watts–Strogatz graph.
- **Sellers:**
  - Each seller knows its distribution *and* the value of each unit it lists. It sets prices
    from that knowledge plus its levers:
    - markup;
    - unit honesty (does price track the unit's real value?);
    - facetious pricing (random departures from what buyers expect);
    - reacting to sales and rumors.
  - It can also advertise, exaggerate or sabotage rivals.
- **Buyers:**
  - Buyers start with no knowledge of seller quality. Each keeps a belief per seller, fused from:
    - its own purchases;
    - ratings and gossip, weighted by a learned trust score per source (Beta reputation).
  - Each minute a buyer buys from one seller or waits.
  - It chooses by noisy (logit) comparison of expected value against price, plus exploration
    and herding.
- **Rewards:**
  - Buyers earn utility from what they buy (θ·quality, with optional placebo, status and
    disappointment terms) plus the money they keep.
  - Sellers earn profit.
- **Messages:**
  - Messages spread over the network with latency.
  - Lying has a cost, and levers set how often agents gossip, forward, lie or sabotage.
- **Logs:**
  - Everything is logged to `events.jsonl[.gz]` with labels.
  - Metrics and the training dataset are computed from the log afterwards.

The full design (with the literature behind each choice) is in
[`docs/superpowers/specs/2026-11-25-market-simulator-design.md`](docs/superpowers/specs/2026-11-25-market-simulator-design.md).

## Finding your way around

| If you want to… | Look at |
|---|---|
| Understand the goals and conventions | `CLAUDE.md` (read first), proposal PDF, syllabus PDF |
| See why the simulator works this way | the design spec (above), `docs/lit-notes.md`, `lit/` |
| See decisions made during the build | `docs/decisions.md` (R1–R36 and parked issues) |
| Change market parameters | `configs/base.yaml` (defaults), `hmarket/sim/config.py` (schema) |
| Use or add agent personalities | `configs/presets.yaml` (honest, build_then_milk, saboteur, shader, skeptic, …) |
| See what each lever does and its range | `hmarket/sim/population.py`, spec §5.3 |
| Change how time, wakes and delivery work | `hmarket/sim/engine.py`, `hmarket/sim/world.py` |
| Change buyer or seller reasoning | `hmarket/agents/lever_buyer.py`, `lever_seller.py`, `beliefs.py` |
| Change message wording | `hmarket/agents/text_render.py` |
| Change network shapes | `hmarket/sim/network.py` (complete, ring, watts_strogatz, barabasi_albert, sbm) |
| Read or extend labels | `hmarket/events/labels.py`, `schema.py` |
| Compute results from a run | `hmarket/metrics/` (`load_run`, then market/deception/trust/diffusion/outcomes) |
| Compare against theory | `hmarket/benchmarks/`, `configs/benchmarks/` |
| Plug in an RL policy | `hmarket/wrappers/rl_env.py` |
| Plug in an LLM | `hmarket/wrappers/llm_agent.py`, `hmarket/llm/`, `docs/llm-setup.md` |
| Build training data | `hmarket/data/dataset.py` |
| Run many configs | `hmarket/sweeps/run.py`, `configs/sweeps/` |
| Run a study (conditions x seeds) | `hmarket/sweeps/study.py`, `configs/studies/` |
| Tabulate results | `hmarket/analysis/table.py` |
| Train or evaluate a learned agent | `hmarket/train/`, `configs/train/` |
| Run on Oscar (accounts, ssh, Slurm jobs) | `docs/oscar.md`, `scripts/oscar/` |
| Check the tests | `tests/` (`-m slow` validation scenarios, `-m llm` live LLM) |

## Usage

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/pytest                 # full suite (~3 min); live LLM tests are skipped
HMARKET_LLM_LIVE=1 .venv/bin/pytest -m llm -q   # live LLM tests (needs `ollama serve`)
.venv/bin/pytest -m "not slow"   # skip the slow validation scenarios
```

### A single run

```bash
python -m hmarket.run --config configs/base.yaml --seed 0 --out results/demo \
    --set channels.gossip_enabled=false n_ticks=120
```

- **`--set`:** takes dotted config paths, with values parsed as YAML.
- **Output:** `results/demo/<config_hash>-s<seed>/`, containing:
  - `config.yaml`;
  - `presets_resolved.yaml`;
  - `seed.txt`;
  - `events.jsonl` (`events.jsonl.gz` with `--gzip`);
  - `summary.json`.
- **Hash:** it also covers `configs/presets.yaml`.
- **Re-runs:** an existing run directory is an error unless you pass `--overwrite`.
- **Analysis:** load the run with `hmarket.metrics.load_run(run_dir)`.

### A sweep

```bash
python -m hmarket.sweeps.run --base configs/base.yaml --sweep configs/sweeps/example.yaml \
    --out results/example --workers 4
```

- **Sweep YAML keys:** `n_points`, `seeds_per_point`, `sweep_seed`, `factors` and `heldout`.
- **`factors`:** `path: [lo, hi]` is a continuous range. A longer list, or one of strings or
  booleans, is categorical.
- **`heldout`:** runs that match are tagged `heldout: "true"` and are excluded from training by
  `hmarket.data.dataset.split`.
- **Seeds:** point `i`, seed `k` uses seed `1000*i + k`.
- **Index:** `index.csv` lists every run.

To recalibrate the defaults, run this. Use a fresh `--out` (or pass `--overwrite`).

```bash
python -m hmarket.sweeps.calibrate --out results/calibration2 --workers 4
```

### Studies and analysis

```bash
python -m hmarket.sweeps.study --base configs/base.yaml --study configs/studies/ablation.yaml \
    --out results/ablation --workers 6          # add --overwrite to redo, --no-gzip for plain logs
python -m hmarket.analysis.table --index results/ablation/index.csv   # -> metrics.csv, summary.csv
```

- **Study YAML:** a `seeds` list and named `conditions` of config overrides. `ablation` has six
  rungs (r1 no communication ... r6 adaptation); `llm_small` needs Ollama.
- **Trust studies:** `trust_models` (buyer model x seller mix), `trust_mix` (careful-buyer share x
  seller mix; generated by `scripts/make_trust_mix.py`), `llm_trust` (LLM advisor, needs Ollama)
  and `r4_split`. Grid conditions set per-id populations (`buyers.preset_ids`, `buyers.kind_ids`)
  and tags such as `tags.grid:share`; personas live in `configs/personas.yaml` and the
  Tran & Cohen buyer in `hmarket/agents/tran_cohen_buyer.py`.
- **Attack effects:** `python scripts/attack_effects.py` prints the trust tables in "Where we are"
  (attacker-slot shares against the `honest` mix, post-switch milk shares, per-type surplus), paired
  by seed. Grid studies get no `paired.csv` (adjacent grid conditions differ in several factors).
- **Figures:** `scripts/make_figures.sh` runs `hmarket/analysis/figures.py` on the trust summaries
  and writes PDFs to `paper/figures/`.
- **Sweeps** for the three focus areas: `configs/sweeps/{diffusion,facetious,adversarial}.yaml`.
- **Gzip:** sweeps and studies write `events.jsonl.gz` by default. `hmarket.run --gzip` does it
  for a single run. Loaders read either form.
- **Output:** `summary.csv` has one row per condition with means and t-based 95% CIs.
  `metrics.csv` also has `purchase_share_<seller_id>`, `surplus_<type>` and, per buyer type,
  `reliance_<board|gossip|claim>_<type>`.

### Training a learned agent

```bash
python -m hmarket.train.bc --runs results/ablation/index.csv --role buyer \
    --config configs/train/buyer.yaml --out results/train/bc
python -m hmarket.train.ppo --config configs/train/buyer.yaml --agent b00 --steps 20000 \
    --init results/train/bc/model.zip --out results/train/ppo
python -m hmarket.train.evaluate --model results/train/ppo/model.zip --agent b00 \
    --config configs/train/buyer.yaml --seeds 100..104 --out results/train/eval
```

- **Needs** the `train` extra: `.venv/bin/pip install -e '.[train]'`.
- **BC** clones lever-agent actions from logs (prints `val_acc`). **PPO** trains one agent among
  lever agents, optionally from the BC init. **Evaluate** pairs the learned agent with a lever
  agent on the same seeds and writes `eval.csv` and `eval_summary.json` (`mean_diff`, `ci95`,
  plus the model path and sha256, agent, seeds, mode and config hash).
- **Sampling is the default** (R37): the policy samples each action head with the agent's own
  RNG, so a seed reproduces the run exactly. `--deterministic` takes the argmax instead, which
  almost always waits and so earns nothing; use it only to inspect the greedy policy.
- `configs/train/*.yaml` draw the run length per seed (`n_ticks_range`).

#### PPO versions of the six ablation conditions

Each of the six [`ablation_200` conditions](configs/studies/ablation_200.yaml) trains `b00`
from scratch with five PPO seeds. The other 19 buyers and five sellers stay rule-based.
Each policy is compared with a rule-based `b00` in the same 360-tick condition on evaluation
seeds 200–219. In ratings and truthful gossip, PPO chooses whether to report, but the value
comes from its own purchases. The PPO buyer buys, rates, and gossips; complaints and forwarding
in enabled conditions are available to rule-based peers, not PPO.

```bash
mkdir -p results/slurm
sbatch scripts/oscar/ppo_ablation.sbatch
```

Run locally with `python -m hmarket.train.ablation --tasks 0..29`. Each task writes
`results/train/ablation_ppo/<condition>/seed<N>/` with the checkpoint and condition config
under `ppo/` and paired results under `eval/`. For a treatment comparison, average the five
policy runs within each evaluation seed before comparing conditions; the five runs share the
same rule-based baseline for that seed.

Oscar's GPU nodes use a CUDA 12 driver. Install the CUDA 12.6 PyTorch build in a separate
environment; the default PyPI Torch 2.15 wheel uses CUDA 13.2 and cannot initialize on these
nodes. To use GPUs instead of CPU for tasks 24 and 29, omit them from the CPU submission:

```bash
gpu_env="$HOME/scratch/hmarket-ppo-cuda"
uv venv --python .venv/bin/python "$gpu_env"
UV_CACHE_DIR="$HOME/scratch/.uv-cache-ppo-cuda" uv pip install --python "$gpu_env/bin/python" \
    --index https://download.pytorch.org/whl/cu126 -e . \
    'torch==2.14.1+cu126' 'stable-baselines3==2.9.2'
sbatch --partition=gpu --gres=gpu:1 --array=24,29 \
    --export=ALL,PPO_PYTHON="$gpu_env/bin/python" \
    scripts/oscar/ppo_ablation.sbatch --device cuda
```

Training records the device and PyTorch version in `train.json`; paired evaluation still uses CPU.

#### IPPO across all six ablation conditions

Each [`ablation_200` condition](configs/studies/ablation_200.yaml) trains a separate shared
policy for all 20 buyers. The actor and critic get only the acting buyer's observation, and
each buyer's own purchase rewards determine its updates. By default sellers stay rule-based. Learned
buyers can rate and send direct gossip where enabled. Reporting is constrained to purchase
evidence in the truthful conditions; in conditions 4–6, buyers can misreport quality and
fabricate gossip. The learned buyers do not complain or forward messages.

```bash
mkdir -p results/slurm
for condition in r1_no_comm r2_ratings r3_gossip r4_deception r5_sabotage r6_adaptation; do
    sbatch --job-name="ippo-$condition" scripts/oscar/ippo_ablation.sbatch "$condition" \
        --decisions-per-buyer 400000
done
```

IPPO counts `--decisions-per-buyer` as an average across the 20 buyers, with training ending
at a complete market episode. One million per buyer matches the earlier PPO run's experience
budget; it is not a convergence criterion. The six-condition experiment uses 400,000 per buyer
on every arm. Training and paired evaluation on seeds 200–219 write to
`results/train/ablation_ippo/<condition>/seed<N>/`.
The Slurm time limit is 18 hours per seed. CUDA jobs run simulation and action sampling on CPU
and policy updates on GPU. To launch on GPU, use the CUDA environment above and add
`--partition=gpu --gres=gpu:1` to `sbatch` and `--device cuda` to the script arguments.

For joint IPPO, append `--learn-sellers` to the job script arguments. The five sellers share
a separate, locally observed policy and train on their own sale profits. Each buyer can buy
once **per turn**, even if it has already bought in the same minute. Sellers can set prices
on new listings in every condition, but existing listing prices are fixed until condition 6.
Both market rules apply to the paired rule-based comparison too. The uncapped joint experiment
writes to `results/train/ablation_ippo_joint/` rather than the buyer-only directory. Each seed
saves the buyer checkpoint as `ippo/model.zip` and the seller checkpoint as `ippo/seller_model.zip`.

The joint cross-play adds IPPO buyers with rule-based sellers and rule-based buyers with IPPO
sellers. It reuses the same checkpoints, saved controls, and held-out seeds, without retraining.
Run one CPU array per condition:

```bash
mkdir -p results/slurm
for condition in r1_no_comm r2_ratings r3_gossip r4_deception r5_sabotage r6_adaptation; do
    sbatch --job-name="cross-play-$condition" scripts/oscar/ippo_cross_play.sbatch "$condition"
done
```

Each `results/train/ablation_ippo_cross_play/<condition>/seed<N>/eval.csv` compares all four
market compositions on trades, surplus, seller profit, and prices.

[`notebooks/ippo_results.ipynb`](notebooks/ippo_results.ipynb) visualizes the first three arms'
timing, paired surplus effects, rating coverage, training reward, and purchases by minute.
Install `.[notebook]` and open it with JupyterLab. Re-executing needs the IPPO evaluation logs
and training summaries.

To monitor future IPPO runs, install the `tensorboard` extra in the training environment and
add `--tensorboard` to the `hmarket.train.ippo` or `ippo_ablation.sbatch` arguments:

```bash
uv pip install --python "${PPO_PYTHON:-.venv/bin/python}" -e '.[tensorboard]'
"${PPO_PYTHON:-.venv/bin/python}" -m tensorboard.main --logdir results/train/ablation_ippo
```

Open `http://localhost:6006` (forward the port over SSH if TensorBoard runs on Oscar).
Each seed writes events under `ippo/tensorboard/`. Charts show mean buyer reward per market,
PPO losses, entropy, approximate KL, and throughput against total buyer decisions. The reward
curve comes from training markets, not the held-out evaluation.

### Shopping-list IPPO experiment

[`configs/experiments/shopping_lists.yaml`](configs/experiments/shopping_lists.yaml) defines a
separate market. Five fixed-price suppliers each carry four of the ten item types, with two
suppliers per item. Buyers keep the same five private needs across six cycles. Each cycle
renews stock, needs, and a 30-unit allowance, with a report-only window before the next cycle.
Buyers can buy once on every shopping turn for any unfilled slot. Both successful and failed
purchases cost money; only a qualifying purchase earns `B + alpha * (quality - minimum)`.

Each IPPO arm trains buyer policies only: no reports, truthful public ratings, ratings plus
truthful private gossip, or ratings plus private gossip that can misreport. Both channels
refer to a specific seller and item; each can report a piece of purchase evidence once.
The deception contrast holds the public ratings and fixed prices unchanged.

```bash
mkdir -p results/slurm
CONFIG=configs/experiments/shopping_lists.yaml
for condition in no_reports ratings truthful_gossip deceptive_gossip; do
    sbatch --job-name="shopping-$condition" scripts/oscar/shopping_lists.sbatch "$condition" \
        --config "$CONFIG" --decisions-per-buyer 100000 --tensorboard
done
```

The five training seeds use identical market seeds across arms for evaluation (`200..219`).
Each run saves its resolved `config.yaml`, `train.json`, policy checkpoint and per-market
`eval.csv` under `results/train/shopping_lists/<condition>/seed<N>/`. To test reward weights
without replacing earlier runs, append `--set reward.B=14 reward.alpha=0.5 --out <new-root>`.
The same overrides work for stocks and thresholds, e.g. `--set suppliers.0.stock=11`.
Use `python -m hmarket.shopping.study --config "$CONFIG" --condition no_reports --oracle-only --eval-seeds 100..119`
for a stock/budget check on separate calibration seeds with a greedy buyer that can inspect
quality. This is not a welfare bound.

#### Focal shopping LLM pilot

[`configs/experiments/shopping_llm.yaml`](configs/experiments/shopping_llm.yaml) pairs two
markets on each of seeds 200–204 in all four conditions. Both use the same frozen shopping
IPPO checkpoint (training seed 0); only the focal arm replaces buyer 0 with Qwen 3.6 35B-A3B FP8.
The prompt renders the same local evidence aggregates IPPO receives, and the existing market
rules enforce eligibility and truthfulness. Each condition writes the paired `eval.csv`,
model provenance, and both event logs under `results/train/shopping_llm/`.

The Oscar launcher serves the pinned Hugging Face snapshot on one L40S with vLLM. It runs
offline, with thinking disabled for the short JSON actions. Prepare the runtime and model
cache once, then submit after all four seed-0 checkpoints are available:

```bash
mkdir -p results/slurm
uv venv --python "$(realpath .venv/bin/python)" "$HOME/scratch/hmarket-vllm-0.17.1"
UV_CACHE_DIR="$HOME/scratch/uv-cache" uv pip install \
  --python "$HOME/scratch/hmarket-vllm-0.17.1/bin/python" 'vllm==0.17.1' --torch-backend=cu129
uvx --from huggingface-hub hf download Qwen/Qwen3.6-35B-A3B-FP8 \
  --revision 95a723d08a9490559dae23d0cff1d9466213d989 --cache-dir "${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
sbatch scripts/oscar/shopping_llm.sbatch configs/experiments/shopping_llm.yaml
```

For a smaller live check, add `--condition no_reports --eval-seeds 200 --out <new-root>`.
Without Slurm, point the pilot at a vLLM endpoint serving that checkpoint and setup via
`HMARKET_LLM_BASE_URL`, then run `python -m hmarket.shopping.llm_pilot --config configs/experiments/shopping_llm.yaml`.

The **full focal study** uses the same configuration and model, all five shopping IPPO
checkpoints per condition, and all 20 held-out markets (200–219): 400 matched comparisons.
For the shared-server run, use one GPU job, with several independent markets sending requests
to the same local vLLM server. Submit after the runtime and all 20 checkpoints are ready:

```bash
sbatch --job-name=shopping-qwen-full --cpus-per-task=6 --time=12:00:00 \
  --export=ALL,HMARKET_VLLM_MAX_SEQS=8 scripts/oscar/shopping_llm.sbatch \
  configs/experiments/shopping_llm.yaml --study-task 0..19 --workers 8
```

Full-study outputs go to `results/train/shopping_llm_full/<condition>/seed<N>/`; existing pilot
results are unchanged.
`--study-task` also takes a comma-separated set of checkpoint indices for filling in missing
shards without replacing completed runs. Metadata records worker count and server batch limit.


### LLM agents

- **Setup:** see [`docs/llm-setup.md`](docs/llm-setup.md) (Ollama on a laptop and on Oscar,
  and `python -m hmarket.llm.ping`); Oscar jobs: [`docs/oscar.md`](docs/oscar.md).
- **Enable:** set `buyers.kind: llm` / `sellers.kind: llm`, or list ids in `buyers.llm_ids` /
  `sellers.llm_ids`.
- **Change model:** set `llm.model` and `llm.base_url`. Default is `qwen2.5:3b-instruct`
  (installed locally); use 7B on Oscar.

### RL environment

```python
from hmarket.sim.config import load_config
from hmarket.wrappers.rl_env import MarketParallelEnv

env = MarketParallelEnv(load_config("configs/base.yaml"), controlled=["b00", "s0"])
obs, infos = env.reset(seed=0)
while env.agents:
    actions = {a: env.action_space(a).sample() for a in env.agents}
    obs, rewards, terminations, truncations, infos = env.step(actions)
```

- **Uncontrolled agents** are default lever agents.
- **Training data:** `hmarket.data.dataset.load_transitions(run_dirs)` gives one row per (run,
  agent, wake). `to_arrays(df)` encodes `obs`, `reward`, `heldout`, the env `action` and
  `action_prob`.
- **`action_prob`** is the probability of the agent's own logged stochastic draws, not of the
  encoded action. LLM agents log none (NaN).

## Direction

Our three focus areas, from the team's brainstorm, and the experiments the testbed is built for:

1. **Information diffusion and network structure.**
   - How fast and how far true and false rumors spread on complete, small-world, scale-free
     and community graphs.
   - Whether reputation stays accurate when gossip is distorted.
   - Compare against Maki–Thompson, DeGroot and cascade predictions.
2. **Facetious activity still leaves signals.**
   - When sellers price facetiously or exaggerate, can buyers or an observer still detect it?
     Signals include price–value gaps, claim inflation, timing and message features, and the
     labels let us score detection.
3. **Adversarial communication.**
   - Sabotage and fabricated reports:
     - how much they pay off;
     - how trust weighting resists them;
     - where the profit-versus-dishonesty frontier sits.

At the agent stage, we swap separately trained agents (RL policies or prompted Qwen agents) into
the same market. We then compare them with lever agents and with each other across settings. The
training data comes from lever-agent sweeps with held-out conditions, so we can test
generalization.

## Plan to Dec 11

The dates are a proposal for the team to adjust. The presentation is on Dec 8 or 10, and the
4-page AAAI paper is due **Fri Dec 11**.

1. **Settle the open decisions (done 2026-11-27).** Supply/demand, message rates, money
   valuation, run length and the Qwen model are settled (`CLAUDE.md`).
2. **Re-verify (done).** Calibration and the validation suite were rerun on the new defaults.
3. **Baseline and ablations with lever agents (Milestone 4, ~Dec 1–3; runner ready, smoke done).**
   - Start with no communication.
   - Add channels one at a time: own history, then ratings and gossip, then misleading
     reports, sabotage and seller adaptation.
   - Then run the focus-area sweeps (network type × gossip/sabotage levers).
4. **Learned agents (Milestone 3, ~Dec 1–5, in parallel; pipeline works, needs real training).**
   - LLM agents (Qwen) on a small population.
   - RL or imitation agents trained on the sweep dataset, evaluated on held-out conditions.
   - Compute: Oscar (CPU `batch` for studies and PPO, `gpu` for LLM studies); `docs/oscar.md`.
5. **Analysis, figures and talk (~Dec 5–8).** Then the paper (~Dec 9–11).

Known caveats to report or fix:
- full-information efficiency is 0.734 against the MILP bound (5 seeds, new defaults), so also report
  `efficiency_vs_full_info`;
- the placebo validation test has a thin margin (not rechecked after the latest default changes);
- minor parked issues are listed in `docs/decisions.md`.
