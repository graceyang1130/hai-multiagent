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

**Trust studies, first local results (2026-11-30, 10 seeds per cell; `results/trust_models`,
`results/trust_mix`, `summary.csv` committed).** Mean [95% CI]. `dishonest_purchase_share` is the
share of purchases from dishonest presets (2 of 5 sellers, so ~0.40 if buyers ignore honesty);
`milk_exposure` is defined only in the `milk` mix. `-` = undefined (no dishonest sellers).

| buyers | sellers | buyer_surplus | dishonest_purchase_share | milk_exposure |
|---|---|---|---|---|
| beta_reputation | honest | 535.28 [461.30, 609.25] | - | - |
| beta_reputation | liars | 593.26 [534.15, 652.37] | 0.41 [0.38, 0.44] | - |
| beta_reputation | milk | 540.64 [465.50, 615.79] | 0.46 [0.44, 0.49] | 0.65 [0.54, 0.76] |
| beta_reputation | smear | 613.25 [553.43, 673.06] | 0.41 [0.38, 0.44] | - |
| lever | honest | 509.48 [433.36, 585.60] | - | - |
| lever | liars | 582.49 [477.10, 687.87] | 0.42 [0.39, 0.45] | - |
| lever | milk | 507.30 [436.19, 578.40] | 0.42 [0.41, 0.44] | 0.64 [0.47, 0.82] |
| lever | smear | 587.30 [510.00, 664.60] | 0.41 [0.38, 0.44] | - |
| skeptic | honest | 613.10 [485.19, 741.02] | - | - |
| skeptic | liars | 590.28 [506.41, 674.15] | 0.43 [0.40, 0.45] | - |
| skeptic | milk | 621.38 [492.74, 750.01] | 0.45 [0.42, 0.48] | 0.66 [0.52, 0.80] |
| skeptic | smear | 626.74 [540.86, 712.62] | 0.41 [0.38, 0.44] | - |
| solo_bandit | honest | 539.05 [401.94, 676.15] | - | - |
| solo_bandit | liars | 490.39 [383.60, 597.17] | 0.42 [0.40, 0.45] | - |
| solo_bandit | milk | 541.40 [407.02, 675.78] | 0.40 [0.39, 0.41] | 0.52 [0.39, 0.65] |
| solo_bandit | smear | 503.26 [428.81, 577.71] | 0.43 [0.40, 0.46] | - |
| tran_cohen | honest | 226.17 [78.24, 374.09] | - | - |
| tran_cohen | liars | 244.71 [128.71, 360.72] | 0.42 [0.39, 0.45] | - |
| tran_cohen | milk | 226.20 [78.16, 374.23] | 0.41 [0.38, 0.44] | 0.27 [0.08, 0.45] |
| tran_cohen | smear | 244.36 [147.05, 341.66] | 0.43 [0.40, 0.46] | - |

Careful-buyer share, `milk` sellers (`trust_mix`; the other 19 buyers are default lever buyers; s0 is the same for both rows):

| careful | share | buyer_surplus | milk_exposure |
|---|---|---|---|
| skeptic | s0 | 507.30 [436.19, 578.40] | 0.64 [0.47, 0.82] |
| skeptic | s100 | 621.38 [492.74, 750.01] | 0.66 [0.52, 0.80] |
| skeptic | s25 | 545.95 [472.50, 619.40] | 0.58 [0.43, 0.73] |
| skeptic | s50 | 541.38 [450.39, 632.37] | 0.60 [0.46, 0.75] |
| skeptic | s75 | 547.49 [448.32, 646.66] | 0.58 [0.41, 0.76] |
| tran_cohen | s0 | 507.30 [436.19, 578.40] | 0.64 [0.47, 0.82] |
| tran_cohen | s100 | 226.20 [78.16, 374.23] | 0.27 [0.08, 0.45] |
| tran_cohen | s25 | 451.16 [370.50, 531.83] | 0.65 [0.51, 0.79] |
| tran_cohen | s50 | 435.03 [325.14, 544.92] | 0.53 [0.35, 0.71] |
| tran_cohen | s75 | 320.14 [190.11, 450.17] | 0.50 [0.36, 0.65] |

- Buyer surplus CIs overlap across lever, beta_reputation, skeptic and solo_bandit in every mix.
  `dishonest_purchase_share` is 0.40-0.46; 12 of 15 CIs include ~0.40; the three milk rows
  for beta_reputation, skeptic and lever exclude it (0.46 [0.44, 0.49], 0.45 [0.42, 0.48], 0.42 [0.41, 0.44]).
- `tran_cohen` buyers earn lower buyer surplus (226-245, CIs ending at 374 or below, vs 490-627 for
  the others, CIs starting at 384 or above). Milk exposure is 0.27 [0.08, 0.45]: its CI is below
  lever, beta_reputation and skeptic (0.64-0.66, lower ends 0.47-0.54) but overlaps solo_bandit
  (0.52 [0.40, 0.65]). Its share of purchases from dishonest sellers is 0.41 [0.38, 0.44].
- In the mix study (milk), tran_cohen surplus is 507 [436, 578] at s0, 320 [190, 450] at s75 and
  226 [78, 374] at s100; s25 (451), s50 (435) and s75 (its upper end, 450, is just above the s0 lower
  end, 436) overlap s0, and only s100 is clearly below it. Skeptic surplus is 541-621 at s25-s100,
  each CI overlapping s0; skeptic milk exposure is 0.58-0.66 at every share, CIs overlapping s0.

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
- Next: in a mixed market (per-id presets), do individual liars gain at truth-tellers' expense?
- Also: `adversarial_200` (600 runs): sabotage and the buyer-skepticism levers have no detectable
  effect on buyer surplus or seller profit (standardized coefficients within about +-15 surplus,
  CIs include 0); sabotage worsens belief error slightly (+0.07 +- 0.03 per SD). The demand metric
  formerly `surplus_per_purchase` is now `mean_purchase_surplus`.

**Not done yet:** PPO buyer_1m seeds 0, 1 and 4 and the PPO sellers (Oscar, not yet pulled), and
the 7B `llm_trust` study.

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
- **Figures:** `scripts/make_figures.sh` runs `hmarket/analysis/figures.py` on the trust summaries
  and writes PDFs to `paper/figures/`.
- **Sweeps** for the three focus areas: `configs/sweeps/{diffusion,facetious,adversarial}.yaml`.
- **Gzip:** sweeps and studies write `events.jsonl.gz` by default. `hmarket.run --gzip` does it
  for a single run. Loaders read either form.
- **Output:** `summary.csv` has one row per condition with means and t-based 95% CIs.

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
