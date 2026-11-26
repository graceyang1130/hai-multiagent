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
- [ ] Market parameters balanced so honest and deceptive strategies compete: cost ratio and markup
      calibrated (Status); supply/demand balance still pending (see below).
- [x] Messages carry information: every message has structured `fields` plus text; ground-truth
      labels (is_lie, is_lie_mean, is_sabotage, is_fabricated, is_distortion) come from fields,
      and lever buyers score each source's reports against their own purchases. Whether they
      stay informative at default seller message rates is a decision below.
- [x] Operational definitions and metrics for trust, deception, diffusion and efficiency:
      `hmarket/metrics/` (lie/fabrication/sabotage rates, trust calibration and reliance,
      rumor reach/t50/depth, efficiency vs the MILP bound and vs a full-information run). Collusion
      has no dedicated metric yet.
- [ ] Compute: CS dept cluster or Oscar.

### Decisions needed before experiments

- **Supply/demand balance.** Defaults saturate demand (sell-through 0.96-0.98, buyers end with
  ~11-18 of 100 cash), so trade share barely responds to reputation. Choose more buyer cash or
  income, or less supply.
- **Seller ad/sabotage message rates.** At defaults ~87% of a buyer's inbox is seller messages
  (ads, rival claims), drowning buyer gossip. Choose lower default rates or a cap.
- **Money valuation consistency.** Lever buyers price linearly (WTP vs price), but buyer reward
  values money with CARA a = 0.01 (an extra unit is worth 0.37 at 100 cash). Align one to the other.
- **Run length.** n_ticks is fixed (360), so learned agents can learn the hidden end. Decide
  whether to randomize it per run.
- **Qwen model.** Install and pin a model tag (`docs/llm-setup.md`); none is installed yet.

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
  summary results.

## Repo map

```
CLAUDE.md                 this file: purpose, status, conventions
README.md                 overview: status, how a run works, navigation, usage, direction, plan to Dec 11
pyproject.toml            package `hmarket` (pip install -e '.[dev]')
.gitignore                ignores results/, .llm_cache/, .venv/
HAI Final Project Proposal.pdf
CSCI 1952A_ ... .pdf      syllabus
lit/                      reference papers
docs/lit-notes.md         what we borrow from lit/ + related work (verified citations)
docs/llm-setup.md         Qwen via Ollama (laptop) / vLLM (GPU), model pinning, ping check
docs/decisions.md         build rulings (R1–R30) + parked issues: what was decided, cost if wrong
docs/superpowers/specs/2026-11-25-market-simulator-design.md   simulator design (approved)
docs/superpowers/plans/2026-11-25-market-simulator.md   18-task implementation plan (done)
hmarket/                  the simulator package
  run.py                  run one config: python -m hmarket.run --config ... --out ...
  sim/                    config, engine (clock/wakes/delivery/schedules), world, network,
                          population (lever ranges, presets), distributions, utility, reward
  agents/                 lever buyer/seller, beliefs, factory, template text rendering
  events/                 event schema, JSONL writer, ground-truth labels
  metrics/                market, deception, trust, diffusion, observer, outcomes (from logs)
  benchmarks/             welfare upper bound, markup, diffusion, QRE/EWA fits
  llm/                    OpenAI-compatible client (cache, retries, usage), ping
  wrappers/               rl_env.py (PettingZoo ParallelEnv), llm_agent.py
  data/dataset.py         transitions from event logs; train/heldout split by tag
  sweeps/                 run.py (LHS sweeps, held-out tags, index.csv), calibrate.py
configs/base.yaml         default config (mirrors SimConfig(); calibrated defaults)
configs/presets.yaml      seller/buyer presets (honest, build_then_milk, saboteur, ...)
configs/benchmarks/       full_info, zero_intelligence, solo_bandit
configs/sweeps/example.yaml   example LHS sweep (barabasi_albert held out)
results/calibration/summary.json   calibration grid results (force-added; results/ is ignored)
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
    honest profit ratio 1.09 (all grid points 0.98-1.19). Results: `results/calibration/summary.json`
    (computed before the fix wave; rerun `python -m hmarket.sweeps.calibrate` before relying on it).
  - Known issues: demand saturation (above); full-information efficiency 0.743 vs the MILP bound
    (design aim 0.85; the bound assumes unit-level knowledge, so also report
    `efficiency_vs_full_info`); the placebo validation test has a thin margin.
  - The fix wave changed run outputs: config hashes (now cover `configs/presets.yaml`), RL
    `obs_dim` (481 -> 609 at defaults), LLM cache keys, and event labels/rumor ids. Old run
    directories and caches are not comparable.
  - **Next step:** settle "Decisions needed before experiments", then run the study sweeps
    (proposed timeline in `README.md` → "Plan to Dec 11").
