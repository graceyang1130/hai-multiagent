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
README.md                 one-line project description
.gitignore
HAI Final Project Proposal.pdf
CSCI 1952A_ ... .pdf      syllabus
lit/                      reference papers
docs/lit-notes.md         what we borrow from lit/ + related work (verified citations)
docs/superpowers/specs/2026-11-25-market-simulator-design.md   simulator design (approved)
docs/superpowers/plans/2026-11-25-market-simulator.md   18-task implementation plan
```

## Status

- 2026-11-25: Repo set up with source docs and lit. No code yet.
- 2026-11-25: Lit review done (`docs/lit-notes.md`). Team chose **simulator first**: a lever-driven
  testbed (gossip, sabotage, facetious pricing, rumor response, network diffusion); learned
  agents come later through the same interface. Design doc: `docs/superpowers/specs/2026-11-25-market-simulator-design.md`
  (5 s ticks, 360 per run, one purchase per buyer per minute, single good). Approved 2026-11-25. Plan written (`docs/superpowers/plans/2026-11-25-market-simulator.md`); next step: team review of plan, then build.
