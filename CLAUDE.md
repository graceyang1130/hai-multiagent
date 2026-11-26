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

- [ ] **RL vs LLM agents.** Option 1 is RL policies with structured messages, where trust is
      learned as weights. Option 2 is prompted LLM agents with free-text messages, which
      allows richer gossip but costs more and makes "learning" depend on context history.
- [ ] Market parameters (quality spread, production costs, buyer utilities) balanced so honest
      and deceptive strategies actually compete.
- [ ] Making messages carry information, so agents can't learn to ignore them and deception
      stays observable.
- [ ] Operational definitions and metrics for trust, deception, collusion, and market efficiency.
- [ ] Compute: CS dept cluster or Oscar.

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
README.md                 install, single run, sweep, calibration, LLM link, RL env snippet
pyproject.toml            package `hmarket` (pip install -e '.[dev]')
.gitignore                ignores results/, .llm_cache/, .venv/
HAI Final Project Proposal.pdf
CSCI 1952A_ ... .pdf      syllabus
lit/                      reference papers
docs/lit-notes.md         what we borrow from lit/ + related work (verified citations)
docs/llm-setup.md         Qwen via Ollama (laptop) / vLLM (GPU), model pinning, ping check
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

- 2026-11-25: Repo set up with source docs and lit. No code yet.
- 2026-11-25: Lit review done (`docs/lit-notes.md`). Team chose **simulator first**: a lever-driven
  testbed (gossip, sabotage, facetious pricing, rumor response, network diffusion); learned
  agents come later through the same interface. Design doc: `docs/superpowers/specs/2026-11-25-market-simulator-design.md`
  (5 s ticks, 360 per run, one purchase per buyer per minute, single good). Approved 2026-11-25. Plan written (`docs/superpowers/plans/2026-11-25-market-simulator.md`); next step: team review of plan, then build.
- 2026-11-26: **Simulator built** (plan Tasks 1-18 on branch `simulator`): engine, lever agents,
  event log + labels, metrics, benchmarks, LLM client/agent wrapper, PettingZoo env, transition
  dataset, LHS sweeps with held-out tags, calibration. Usage in `README.md`.
  - **Calibrated defaults** (`python -m hmarket.sweeps.calibrate`; grid cost_ratio
    {0.3..0.6} x honest/milk markup {0.3, 0.5, 0.7}, 5 seeds, 2 honest + 2 build_then_milk
    sellers with the same value dist N(12, 3), milkers switch truthfulness and unit_honesty to
    0 at tick 180): all 12 points have milk/honest profit ratio in [0.8, 1.25] (0.98-1.19) and
    differ by less than the seed noise (per-point SE 0.06-0.14). Chosen: **keep
    `economy.cost_ratio = 0.5` and markup Beta(2, 2) (center 0.5); measured ratio 1.092**
    (closest to 1: cost 0.3 / markup 0.3, 1.007). Results: `results/calibration/summary.json`.
  - Known issues: the market is near demand saturation. Buyers end with ~11-18 of 100 cash at
    defaults (7-10 in the calibration population), and units sold / units stocked is 0.96-0.98
    at defaults (0.95-0.96 in calibration; earlier Task 11 estimate under another definition:
    ~77%). Markup barely moves profit (sellers reprice toward selling
    their restock), reputation shows up in prices more than in trade share, and milking is rarely
    punished (ratio >= 1 at 11 of 12 points). Full-information efficiency at defaults is 0.743
    (design aim 0.85). The placebo validation test has a thin margin.
  - **LLM: the Qwen tag is not yet chosen or verified.** The config default is
    `qwen2.5:7b-instruct`, but no model is installed or pinned (user approval pending); see
    `docs/llm-setup.md` to pick and pin one.
  - **Next step: train learned agents (RL via `MarketParallelEnv`, and/or LLM agents).**
    Open items: pin a Qwen model; loosen demand saturation (more buyer cash/income or less
    supply) so honesty and reputation affect trade share; decide RL vs LLM; run the study
    sweeps and analysis for the paper.
