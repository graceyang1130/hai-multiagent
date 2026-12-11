# CLAUDE.md

Context for any model or session working in this repo. Read this first.

## Purpose

Final research project for **CSCI 1952A: Human–AI Interaction (Brown, Fall 2026)**.
Team: Alex Tran, Grace Yang, Eric Wu.

**Research question:** How do self-interested autonomous agents behave in a repeated
buyer/seller marketplace, and how do economic incentives, strategic communication
(gossip, deception, sabotage), and reputation shape trust and long-term outcomes?

Goals (from the progress report):
1. **Emergent strategic behavior:** cooperation, deception, collusion in a repeated market.
2. **Trust and reputation:** how agents form and update reputations from transactions and
   messages, and whether reputation encourages honesty or invites manipulation.
3. **Market outcomes:** effects on individual utility, financial reward, and market efficiency.

Planned environment: sellers set prices and offer goods whose quality is drawn from a
continuous distribution, and price doesn't always reflect quality (cheap junk, overpriced
misrepresented goods, possibly Giffen or luxury goods). Reward = money + utility from purchases,
with utility varying by agent and product type. The simulator keeps a hidden true-utility
metric (e.g. cost per utility unit). Agents can share information about each other.

Course requirement: the project has to add new analysis, not just reimplement a paper.

## Source documents

- `HAI Final Project Proposal.pdf`: proposal, progress report, open problems, milestones,
  sources, and meeting notes (collusion detection, information diffusion, network structure).
  **This is the authoritative statement of project goals.**
- `CSCI 1952A_ Human–AI Interaction — Fall 2026.pdf`: course syllabus with project
  requirements and deadlines.
- `lit/`: the core papers.
  - `2603.08853v1.pdf`: Erlei & Meub, *LLM-Agent Interactions on Markets with Information Asymmetries*
  - `0242.pdf`: Tran & Cohen, *Learning Algorithms for Software Agents in Uncertain and Untrusted Market Environments* (IJCAI 2003)
  - `2605.10059v3.pdf`: Lei et al., *Strategic Exploitation in LLM Agent Markets: A Simulation Framework for E-Commerce Trust*
  - `aaai06.pdf`: Regan, Poupart & Cohen, *Bayesian Reputation Modeling in E-Marketplaces Sensitive to Subjectivity, Deception and Change*
  - `Negotiation and honesty ... Diplomacy _ Nature Communications.pdf`: Kramár et al., Nature Comms 2022

## Deadlines

- Dec 8 or Dec 10: ~10 min in-class presentation
- **Fri Dec 11: final paper, 4 pages, AAAI format**

## Open design decisions

Record each decision here (or in `docs/decisions.md` once there are several), with a one-line reason.

- [x] **RL vs LLM agents: both supported.** RL policies via `hmarket.wrappers.rl_env.MarketParallelEnv`
      (structured messages, fixed-size obs/actions) and prompted LLM agents via
      `hmarket.wrappers.llm_agent` (free-text messages), on the same engine, log and metrics, so
      the study can compare them. Which to train first is an experiment choice.
- [x] Market parameters balanced so honest and deceptive strategies compete: cost ratio 0.5, markup
      Beta(2, 2), stock 6 / restock 4; milk/honest profit ratio 0.97, all 12 grid points in the band [0.8, 1.25].
- [x] Messages carry information: every message has structured `fields` plus text; ground-truth
      labels (is_lie, is_lie_mean, is_sabotage, is_fabricated, is_distortion) come from fields,
      and lever buyers score each source's reports against their own purchases. Seller ads and
      rival claims are capped per minute so buyer gossip is not drowned (settled below).
- [x] Operational definitions and metrics for trust, deception, diffusion and efficiency:
      `hmarket/metrics/` (lie/fabrication/sabotage rates, trust calibration and reliance,
      rumor reach/t50/depth, efficiency vs the MILP bound and vs a full-information run). Collusion
      has no dedicated metric yet.
- [x] **Compute: Oscar** (free Exploratory accounts). CPU `batch` for studies/PPO, `gpu` +
      CCV's Ollama module for LLM studies; code synced by rsync (private repo). `docs/oscar.md`.

### Decisions needed before experiments

All settled 2026-11-27 (design: `docs/superpowers/specs/2026-11-27-experiment-readiness-design.md`):

- [x] **Supply/demand balance.** Stock 6, restock 4; sell-through ~0.89-0.92, buyers end with ~3
  of 100 cash (budget-bound).
- [x] **Seller ad/sabotage message rates.** Capped at one ad and one rival claim per seller per
  minute; seller levers Beta(1, 9).
- [x] **Money valuation consistency.** Linear money (`money_risk_aversion = 0`) for choice and reward.
- [x] **Run length.** `n_ticks_range` draws the length per seed; used in `configs/train/*.yaml`
  (base default stays 360).
- [x] **Qwen model.** `qwen2.5:3b-instruct` installed locally and pinned as the default; on Oscar
      `qwen2.5:7b-instruct` (id `845dbda0ea48`). CCV's shared models have no qwen2.5 instruct tag, so
      it was pulled into `~/scratch/ollama_models` (2026-11-30; `docs/oscar.md` section 5).

## Milestones

1. Literature review: metrics, environments, validation, ablations.
2. Simulator with simple buyer and seller strategies and no communication. Verify that
   transactions, budgets, quality, and rewards work, then record baseline utility, volume,
   and welfare.
3. Agents (RL or LLM) on a small population, plus a compute estimate.
4. Add features one at a time: own transaction history, then shared reports, then misleading
   reports, sabotage, and seller adaptation. Adding them separately lets us attribute effects.
5. Experiments, analysis, paper, and talk.

## Foundational docs: never delete, move, or rewrite

These files define the project. Every session depends on them:

- `CLAUDE.md` (this file): edit it to keep it current, but never remove it
- `HAI Final Project Proposal.pdf`
- `CSCI 1952A_ Human–AI Interaction — Fall 2026.pdf`
- everything in `lit/`

They stay in the repo, at these paths, for the life of the project. Add new reference
papers to `lit/` and list them above. Don't swap the originals for summaries. If the
project's goals change, record the change in this file and leave the source PDFs as they are.

## Repo conventions: keep this directory resumable

Any session should be able to pick up where the last one stopped, using only the repo.

- **Document lean and clean.** Write short, current docs. Delete stale working docs
  (never the foundational docs above). Don't keep long narrative logs.
- **Update this file's "Status" and "Repo map" sections** at the end of every working
  session, or whenever structure or decisions change.
- Put design specs and plans in `docs/` and link them from the Repo map.
- Make experiments reproducible: fixed seeds, configs saved to files, and results written
  next to the config that produced them.
- Don't commit large artifacts such as model checkpoints or raw logs. Commit configs and
  summary results (`.gitignore` whitelists the study-level files under `results/`).

## Repo map

```
CLAUDE.md                 this file: purpose, status, conventions
README.md                 overview: status, how a run works, navigation, usage, direction, plan to Dec 11
CHANGES.md                experiment designs, evaluation comparisons, and result locations
pyproject.toml            package `hmarket` (pip install -e '.[dev]')
.gitignore                ignores .llm_cache/, .venv/ and results/ except study-level tables,
                          eval summaries and train.json (run dirs, event logs, model.zip stay local)
HAI Final Project Proposal.pdf
CSCI 1952A_ ... .pdf      syllabus
lit/                      reference papers
docs/lit-notes.md         what we borrow from lit/ + related work (verified citations)
docs/llm-setup.md         Qwen via Ollama (laptop, Oscar) / vLLM (GPU), model pinning, ping check
docs/oscar.md             Oscar: account, ssh, setup, Slurm jobs, timing, LLM jobs, submitted runs (section 6)
docs/decisions.md         build rulings (R1–R40) + parked issues: what was decided, cost if wrong
docs/superpowers/specs/2026-11-25-market-simulator-design.md   simulator design (approved)
docs/superpowers/plans/2026-11-25-market-simulator.md   18-task implementation plan (done)
docs/superpowers/specs/2026-11-27-experiment-readiness-design.md   experiment-readiness design (settled decisions, studies, training)
docs/superpowers/plans/2026-11-27-experiment-readiness.md   experiment-readiness plan (Tasks 1-11, done)
docs/superpowers/specs/2026-11-29-trust-reputation-design.md   trust/reputation studies design (Q1-Q4, agents, metrics)
docs/superpowers/plans/2026-11-29-trust-reputation.md   trust/reputation plan (Tasks 1-8, done)
hmarket/                  the simulator package
  run.py                  run one config: python -m hmarket.run --config ... --out ...
  sim/                    config, engine (clock/wakes/delivery/schedules), world, network,
                          population (lever ranges, presets), distributions, utility, reward
  agents/                 lever buyer/seller, beliefs, factory, template text rendering,
                          tran_cohen_buyer.py (Tran & Cohen reputation buyer)
  events/                 event schema, JSONL writer, ground-truth labels
  metrics/                market, deception, trust, diffusion, observer, outcomes (from logs)
  benchmarks/             welfare upper bound, markup, diffusion, QRE/EWA fits
  llm/                    OpenAI-compatible client (cache, retries, usage), ping
  wrappers/               rl_env.py (PettingZoo ParallelEnv), llm_agent.py
  data/dataset.py         transitions from event logs; train/heldout split by tag
  sweeps/                 run.py (LHS sweeps, held-out tags, index.csv), calibrate.py,
                          study.py (named conditions x seeds, gz logs)
  analysis/               table.py: index.csv -> metrics.csv + summary.csv (means, CIs);
                          figures.py (trust figures -> paper/figures/)
  train/                  bc.py (behavior cloning), ppo.py (one learned agent), evaluate.py
                          (paired lever-vs-learned, eval.csv + eval_summary.json)
                          ablation.py (PPO buyer vs lever buyer in each of the six ablation rungs)
                          ippo.py (role-local buyer and optional seller policies; TensorBoard)
  shopping/               shopping-list market, buyer IPPO study, and focal LLM pilot
configs/base.yaml         default config (mirrors SimConfig(); calibrated defaults)
configs/presets.yaml      seller/buyer presets (honest, build_then_milk, saboteur, ...)
configs/personas.yaml     LLM agent personas (system-prompt text, advisor flag)
configs/benchmarks/       full_info, zero_intelligence, solo_bandit
configs/sweeps/          example, diffusion, facetious, adversarial (LHS sweeps; *_200 = 200 points)
configs/studies/         ablation (6 rungs), ablation_200 (200 seeds), llm_small, trust_models,
                          trust_mix, llm_trust, r4_split, liar_payoff (run with study.py)
configs/experiments/     llm_small.yaml (base config for the LLM study)
                          shopping_lists.yaml (repeat shopping, fixed prices, reward weights)
                          shopping_llm.yaml (frozen IPPO peers vs one Qwen buyer)
configs/train/           buyer.yaml, seller.yaml (training configs, n_ticks_range)
results/                  tracked: per study index/metrics/summary/paired.csv, eval.csv + eval_summary.json,
                          train.json (learning curves); calibration/summary.json
scripts/oscar/            sync.sh / pull.sh (laptop <-> Oscar), setup.sh, study/train/llm_study .sbatch,
                          submit_all.sh (all real runs with dependencies), submit_trust.sh
                          (llm_trust + learned-buyer evals in default/honest/milk/smear markets)
                          ppo_ablation.sbatch (six rungs × five PPO seeds, CPU or CUDA)
                          ippo_ablation.sbatch (all six ablation rungs with IPPO)
                          ippo_cross_play.sbatch (frozen joint IPPO crossed with rule-based buyers and sellers)
                          shopping_lists.sbatch (four information arms, five IPPO seeds each)
                          shopping_llm.sbatch (paired focal Qwen FP8 pilot and full study via vLLM)
                          vllm.sh (shared loopback Qwen server startup for shopping evaluations)
scripts/make_trust_mix.py generates configs/studies/trust_mix.yaml; scripts/make_figures.sh
                          rebuilds the figures; scripts/attack_effects.py prints the README trust tables;
                          scripts/liar_payoff.py: within-market payoff of lying
notebooks/ippo_results.ipynb   IPPO pilot plots: gossip, surplus, ratings, training, and purchase timing
paper/figures/            PDF figures for the paper (trust_models_*, trust_mix_*)
figures/                  Joint IPPO training and cross-play, PDF/PNG (scripts/plot_ippo_collapse.py)
                          R4 buyer gossip diagnostics, PDF/PNG (scripts/plot_ippo_gossip.py)
tests/                    pytest suite; -m slow = validation scenarios, -m llm = live LLM
```

## Status

Work branch: **`grace`** (all work lives here; `main` holds only the initial commit).

- 2026-11-25: Lit review done (`docs/lit-notes.md`); team chose **simulator first**. Design:
  `docs/superpowers/specs/2026-11-25-market-simulator-design.md` (5 s ticks, 360 per run, one
  purchase per buyer per minute, single good); plan `docs/superpowers/plans/2026-11-25-market-simulator.md`.
- 2026-11-26: **Simulator built and reviewed** (plan Tasks 1-18, then a
  whole-branch review fix wave): engine, lever agents, event log + labels, metrics, benchmarks,
  LLM client/agent wrapper, PettingZoo env, transition dataset (obs, encoded actions, action
  probabilities), LHS sweeps with held-out tags, calibration. Usage in `README.md`.
  - **Calibrated defaults:** `economy.cost_ratio = 0.5`, markup Beta(2, 2); build_then_milk /
    honest profit ratio 0.97 (all grid points 0.88-1.03, inside the band [0.8, 1.25]), sell-through ~0.90, buyer end cash ~3 of
    100. Results: `results/calibration/summary.json` (recomputed 2026-11-27 on the new defaults).
  - Known issues: full-information efficiency is 0.734 vs the MILP bound (5 seeds at the
    2026-11-27 defaults; design aim 0.85; the bound assumes unit-level knowledge, so also report
    `efficiency_vs_full_info`); the placebo validation test has a thin margin (not rechecked).
  - The fix wave changed run outputs: config hashes (now cover `configs/presets.yaml`), RL
    `obs_dim` (481 -> 609, then 618 at the 2026-11-27 defaults), LLM cache keys, and event labels/rumor ids. Old run
    directories and caches are not comparable.
- 2026-11-27: **Experiment-ready** (plan `docs/superpowers/plans/2026-11-27-experiment-readiness.md`,
  Tasks 1-11). Decisions above settled; study runner, analysis table, gzip logs, BC/PPO/evaluate
  pipeline and live LLM tests added. 352 tests pass, 2 live-LLM tests pass with
  `HMARKET_LLM_LIVE=1`. Smoke numbers and notes for the team: `README.md` -> "Where we are".
  Open: the 20k-step PPO smoke policy trails the lever buyer under sampled evaluation (R36/R37;
  numbers in README); train longer before any learned-agent claim.
- 2026-11-27 (later): **Oscar set up on the repo side** (`docs/oscar.md`, `scripts/oscar/`): ssh
  entry `oscar` with a shared connection (one Duo per session), rsync sync, uv venv, Slurm scripts
  for studies, PPO arrays and LLM studies.
- 2026-11-30: **Trust and reputation plan approved** (focus: trust and reputation). Design
  `docs/superpowers/specs/2026-11-29-trust-reputation-design.md`, plan
  `docs/superpowers/plans/2026-11-29-trust-reputation.md`; done, see the last entry.
- 2026-11-30: **Oscar live; all real runs submitted** (~14:00 EST, `scripts/oscar/submit_all.sh`).
  Setup and smoke passed on the cluster (350 passed; PPO 64 steps/s, so 1M steps is about 4.3 h).
  Jobs: ablation 9807317 -> BC 9807318 -> PPO buyer_1m 9807319_[0-4] (afterok chain); sweeps
  diffusion 9807320, facetious 9807321, adversarial 9807322; LLM study 9807323 (qwen2.5:7b-instruct,
  pulled to scratch). Fixes: `llm_study.sbatch` model folder, pinned module, `set -u`, 6 h,
  `OVERWRITE`.
- 2026-11-30 (later): **Lie labels fixed (R39)**: faithful forwards had counted as lies (truthful
  r3 lie_rate 0.38, now 0). Table adds `lie_rate_<kind>` and `paired.csv`. 200-seed ablation and
  200-point sweeps ran on Oscar (~10 min each on 32 cores); findings in README "Where we are"
  (ratings fix beliefs but barely welfare; seller adaptation is the biggest welfare effect; buyer
  lying raises buyer surplus). `adversarial_200` (job 9811819) ran too (see the last entry).
- 2026-11-30 (evening): **Trust/reputation plan done (Tasks 1-8).** Per-id populations and
  personas, Tran & Cohen buyer, `agent_final` + trust metrics (R40), grid studies, LLM advisor,
  local results and figures (`paper/figures/`), docs. **r4 split (200 seeds):** the r3 -> r4
  buyer-surplus gain (+153) comes from buyer lying (+137 [93, 180]); seller claims and seller
  lying do not move it. Buyers lie downward (98%), making beliefs pessimistic and buyers pickier
  on price (tacit buyer-side collusion); the herding hypothesis is rejected (README).
  `adversarial_200`: sabotage and skepticism levers have no detectable effect. **Pending on
  Oscar:** (done, see below) pull PPO buyer_1m seeds 0, 1, 4 and the seller PPO runs (jobs 9815693, 9815694), run
  `llm_trust` on 7B and the milk/smear PPO evaluations (`docs/oscar.md` section 6). Individual
  liars gain nothing within a market (`liar_payoff`): the lying gain is a market-wide public good.
  **Next:** paper draft (due Dec 11).
- 2026-11-30 (night): **Final-review fix wave (R41).** Trust mixes now vary only the attack levers;
  milk switch at tick 90; llm_trust s1 honest; `purchase_share_<seller>` and per-type reliance
  metrics; `scripts/attack_effects.py` (attacks against the `honest` baseline). Both lever trust
  studies were rerun. No buyer model avoids attackers detectably, no attack moves buyer surplus, and
  trust accuracy falls under lying sellers. The tran_cohen arm is mostly exploration (README caveat).
- 2026-11-30 (late): **Learned buyer results.** All 5 buyer_1m PPO seeds beat the lever buyer in the
  same slot (+38.8 [30, 48] reward on 20 held-out seeds; README table). The learned buyer is patient:
  it buys later, cheaper and more. It also badmouths heavily (8x the gossip, about half lies,
  mostly downward), which raises other buyers' surplus. It wins by +40 to +47 in the honest, milk
  and smear mixes, and neither attack hurts it (`scripts/oscar/submit_trust.sh`). Runs are
  reproducible within one platform only (macOS vs Linux floats differ; decisions.md parked issues).
  `llm_trust` 7B ran next (see below).
- 2026-12-01: **Learned sellers.** PPO sellers beat the lever seller in their slot: s3 (scam) +72
  [46, 99] profit, s0 (high quality) +56 [35, 77], on every training seed. They do it with
  higher prices and fewer units, plus maximal claims (78% inflated) and sabotage. Buyer surplus
  isn't detectably lower; s3 lowers price-value correlation (README).
- 2026-12-01: **`llm_trust` on 7B done** (job 9833413 timed out at 6 h; the cache-replay resume
  9838145 finished all 50 runs). LLM buyers earn less than lever buyers in the same runs (default
  persona -28 [-37, -19]) because about half their turns violate rules the prompt states (buying
  twice a minute, forwarding unseen messages, unlisted unit ids). Their per-unit choices are fine.
  No persona or the advisor changes how attacks land (5 seeds, wide CIs). Results are now tracked in
  git (study-level files only; `.gitignore`). **Next:** paper draft (due Dec 11).
- 2026-12-07: Added PPO buyer arms for all six ablation conditions: a separate `b00` trains
  from scratch in each rung, with matched rule-based evaluations on seeds 200–219. The original
  ablation remains all rule-based. Launch and output paths are in README → Training a learned agent.
- 2026-12-07: PPO can target Oscar GPUs using the CUDA 12.6 PyTorch build documented in README.
  The CPU environment is unchanged, and paired evaluation uses CPU on either platform.
- 2026-12-07: Added shared-policy IPPO for all buyers in baseline, ratings, and truthful gossip.
  Sellers stay rule-based; IPPO is paired against the all-rule-based market on seeds 200–219.
  Oscar pilot (400,000 decisions per buyer): baseline `10247734` (CPU); ratings seed 0
  `10247735_0` and truthful gossip seed 0 `10247736_0` (GPU). Seeds 1–4 moved to CPU arrays
  `10250473` (ratings) and `10250474` (truthful gossip), with the same PyTorch build and budget.
- 2026-12-07: Future IPPO runs can log buyer reward and PPO diagnostics live via `--tensorboard`.
- 2026-12-08: IPPO pilot plots and their analysis are in `notebooks/ippo_results.ipynb`.
- 2026-12-09: Added joint IPPO for all six rungs: all buyers and sellers learn separately by
  role. Both evaluation arms allow multiple purchases per minute, and listed prices are fixed
  until the seller-adaptation rung. Joint runs live in `results/train/ablation_ippo_joint/`.
  Oscar batch arrays `10382023`–`10382028` (r1–r6, five seeds each, 400,000 buyer turns
  per buyer on average) log live reward curves for both roles.
- 2026-12-09: Added a separate shopping-list experiment with fixed-price specialists, private
  item thresholds, recurring budgets, and item-specific reporting. Its YAML and launcher are
  linked from README → Shopping-list IPPO experiment.
  Oscar batch `10383012`–`10383015`: no reports, ratings, truthful gossip, deceptive gossip
  (five seeds each; 100,000 decisions per buyer; held-out markets 200–219). On separate
  calibration seeds, the greedy full-information reference filled 89% of slots and 49% of lists.
- 2026-12-09: Added focal Qwen evaluation in the shopping experiment. The matched arms replace
  just buyer 0; all other buyers use the same frozen IPPO policy. See README → Focal shopping LLM pilot.
  The original Ollama smoke `10385175` failed before evaluation; dependent pilot `10385176` was cancelled.
- 2026-12-10: Shopping LLM pilot now uses Qwen 3.6 35B-A3B FP8 via vLLM on one Oscar L40S.
  Oscar cache repair `10386476` completed. GPU smoke `10386493` finished the paired ratings
  market with 87 valid model decisions and no invalid responses; pilot `10386494` completed all 20 pairs.
- 2026-12-10: Added matched cross-play for joint IPPO. It switches one role at a time back
  to rules without retraining; all four market compositions are compared on the same seeds.
  Oscar arrays `10412407`–`10412412` cover six conditions, five training seeds each, and 20
  held-out markets per seed. Outputs: `results/train/ablation_ippo_cross_play/`.
  All 30 tasks completed. Switching only buyers back to rules recovered 57% of lost trades;
  switching only sellers recovered 6%. See the study's `summary.csv` for per-condition results.
- See `CHANGES.md` for the shopping-list, joint IPPO, cross-play, and focal Qwen experiment overview.
- 2026-12-11: Full focal Qwen study submitted as Oscar GPU array `10448364`. Four shopping
  conditions × five frozen IPPO training seeds × 20 held-out markets (200–219) yields 400
  matched pairs. Outputs: `results/train/shopping_llm_full/`; the pilot remains separate.
  The initial array was cancelled. Replacement job `10449586` removes its partial outputs,
  benchmarks 1, 4, and 8 simultaneous requests on one vLLM server, then runs all 400 pairs
  with the fastest measured setting. The shopping IPPO checkpoints and Qwen pilot are retained.
- 2026-12-11: `figures/ippo_training.pdf` shows five deception-condition training histories;
  `figures/ippo_cross_play.pdf` shows held-out purchases in all six cross-play conditions.
- 2026-12-11: `figures/ippo_gossip_*.pdf` compares joint IPPO and rule-based buyer reports
  in R4. The plotting script uses local event logs and counts each broadcast once.
