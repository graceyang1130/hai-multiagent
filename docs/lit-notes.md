# Literature notes

Short notes on the papers that shape the simulator and agent design. The papers in `lit/` were read
in full. The rest were checked at the abstract level (title, authors, venue). Preprints from 2026
are not peer-reviewed. Check any number marked (unverified) before citing it.

## Core papers (in `lit/`)

**Erlei & Meub 2026, LLM-Agent Interactions on Markets with Information Asymmetries (arXiv 2603.08853).**
- Setup: a credence-goods market with 4 expert (seller) and 4 consumer agents, all GPT-5.1. There
  are 16 known rounds and no messaging. Reputation is private: experts keep stable IDs in one
  condition and get shuffled IDs in the other. Objective prompts vary (self-interested, default,
  inequity-averse, efficiency-loving).
- Finding: repeated play lowers prices but does not stop fraud. Fraud rates sit near 0 or near 1.
  Reputation's effect flips sign depending on the objective prompt.
- Borrow: efficiency normalized by the outside option, (W − W_out)/(W_max − W_out). Stating a
  theory benchmark for each condition. Splitting fraud into intended vs realized.
- Gaps: no communication, no public ratings, binary quality, a known horizon, a single model.

**Lei et al. 2026, Strategic Exploitation in LLM Agent Markets / TruthMarketTwin (arXiv 2605.10059).**
- Setup: 10 sellers and 10 buyers on GPT-4o, for 10 rounds. Each round runs communicate → list
  (advertised quality, true quality, warrant) → buy in random order → ±1 rating. Sellers can
  re-enter to wipe their reputation.
- Finding: adding warrants (escrow plus buyer challenge) cuts deception from 45.8 to 14.0 per run.
- **Pitfall: demand is saturated.** Everything sells, so reputation has no economic effect. Our
  market needs scarce demand and an outside option for buyers. Other problems: raters are told to
  be honest, the probes are leading, and the communication condition is confounded with other changes.
- Borrow: the phase protocol, `<THOUGHT>`+`<ACTION>` JSON output, and the re-entry/whitewashing lever.

**Tran & Cohen 2003 (IJCAI), Learning Algorithms for Software Agents in Uncertain and Untrusted Markets.**
- Buyers learn the expected value of a purchase by reinforcement, f ← f + α(v − f), and keep
  sets of reputable and disreputable sellers. Reputation is hard to build and easy to lose.
- Seller groups to reuse: A has random quality in [32, 42]. B lures buyers at q = 45, then cheats
  at q = 1. C has fixed quality and learns price by RL. D learns both price and quality.
- Parameters: quality equals cost, v = 3.5q − p, and exploration decays.

**Regan, Poupart & Cohen 2006 (AAAI), BLADE.**
- A Bayesian model, with Dirichlet distributions, of each seller's properties and of each
  advisor's rating function. It *reinterprets* consistent liars rather than discarding them.
- Implication: a liar who always inverts the truth is harmless. Deception only works when it is
  inconsistent or targeted. Collusion works when an advisor is honest about everyone except its
  partner.
- Beats BRS and TRAVOS on reputation error. Handles change by decaying old evidence.

**Kramár et al. 2022 (Nature Comms), Negotiation and Honesty in AI Methods for Diplomacy.**
- Contracts restrict next-turn actions. Deals are either binding or cheap talk.
- Deviators beat naive negotiators by 2–3×, but lose to a majority of sanctioning agents.
  Sanctioners use the objective Q_i − αQ_j.
- The Learned Deviator betrays once, late, against weak partners. It honours 99.8% of deals and
  deviates around turn 82 of 101. **This predicts end-of-market exit scams.**
- Limitation: detection is perfect and private. There is no reputation and no gossip.

## Related work, grouped by what we borrow

**LLM markets**
- *Magentic Marketplace* (Bansal et al., arXiv 2510.25779): LLM agents favour the first offer they
  see. Randomize offer order.
- *Fish, Gonczarowski & Shorrer* (arXiv 2404.00806): LLM pricing agents collude in repeated
  Bertrand competition. Prompt wording changes the outcome.
- *Agrawal et al.* (arXiv 2507.01413): turning on seller-to-seller talk raises collusion in a
  double auction. This is our template for a seller-channel switch.
- *Agent Bazaar* (Karten et al., arXiv 2605.17698): a lemon market with Sybil sellers and an
  "Economic Alignment Score". **This is the closest competitor, so we need to position against it.**
- *BazaarBench* (Wang et al., arXiv 2610.06748): delegation safety, with instructions varied across
  ordinary, deadline pressure and adversarial.
- *CARP* (Yang et al., arXiv 2607.28330): LLM merchants invent product attributes even when told to
  be honest. Measures welfare against a perfect-information oracle.

**RL collusion**
- *Calvano et al. 2020 (AER)*: tabular Q-learning sellers collude. Collusion index
  Δ = (π − π_Nash)/(π_Mon − π_Nash), plus impulse-response tests. Check the exact hyperparameters
  in the paper.
- *Klein 2021 (RAND)*: sequential pricing produces Edgeworth cycles.
- *Arunachaleswaran et al. 2025 (ITCS)*: prices can be supra-competitive without any threat
  strategy, so report collusion measured by outcomes and by strategy separately.

**Reputation models (buyer baselines)**
- *Beta Reputation System* (Jøsang & Ismail 2002): Beta(r+1, s+1) with forgetting.
- *TRAVOS* (Teacy et al. 2006): discounts witnesses by their past accuracy.
- *FIRE* (Huynh et al. 2006): separate trust channels for direct experience, witnesses and
  certified references.
- *Sybil attack* (Douceur 2002) and *Sybilproof reputation* (Cheng & Friedman 2005): identity
  reset cost as a parameter.

**Economics anchors**
- *Akerlof 1970*: without reputation, quality unravels (the lemons problem).
- *Crawford & Sobel 1982*: cheap talk gets coarser as interests diverge. Measure the mutual
  information between claim and quality.
- *Kreps & Wilson 1982*: with a known horizon, sellers milk their reputation at the end.
- *Bolton, Katok & Ockenfels 2004 (Mgmt Sci)*: a three-arm lab design (no feedback, feedback,
  fixed partners), with published human data. **This is the spine of our experiment.**
- *Gode & Sunder 1993*: efficiency is realized surplus over maximum surplus. Zero-intelligence
  traders serve as a baseline.

**Emergent communication (RL)**
- *Cao et al. 2018 (ICLR)*: self-interested RL agents do not use *ungrounded* cheap talk. Use
  grounded, structured messages instead.
- *Foerster et al. 2016*: RIAL, where messages are actions.
- *Jaques et al. 2019*: influence measured as the KL divergence between policies with and without
  a message. Usable as a reliance metric.
- *Blumenkamp & Prorok 2020*: an arms race between a deceiver and listeners.
- *Lewis et al. 2017 (Deal or No Deal)*: deception emerges from reward alone.

**LLM deception and gossip**
- *ALIGN* (Zhu, …, Poupart; arXiv 2602.07777, ICML 2026): gossip-driven indirect reciprocity
  among LLM agents. **This is the closest gossip work.**
- *RepuNet* (Ren et al., arXiv 2505.05029, AAMAS 2026): reputation plus network rewiring. Agents
  prefer positive gossip.
- *When Agents Lie* (Shi et al., arXiv 2607.05132): a private intent → public announcement → action
  protocol. Over 90% of deviations were premeditated. **Use this protocol.**
- *GovSim* (Piatti et al., NeurIPS 2024): a communication ablation.
- *Concordia* (Vezhnevets et al., arXiv 2312.03664): the game-master pattern, where a
  deterministic engine owns the ground truth.
- *Park et al. 2024 (Patterns)*: the definition of deception we cite.
- *Hagendorff 2024 (PNAS)*: deception abilities in LLMs.
- *MACHIAVELLI* (Pan et al. 2023): the reward vs violation frontier.

**Metric definitions**
- *Ward et al. 2023 (NeurIPS)*: a formal definition of deception.
- *MASK* (Ren et al. 2025): honesty means the claim matches the agent's own belief, which is
  different from accuracy.
- *Xie et al. 2024 (NeurIPS)*: trust measured with trust-game behaviour.

## Foundations: price, utility, and goods
Citations were checked by two research passes on 2026-11-25. **[U]** marks a formula taken from
memory or from secondary sources; check it before putting it in the paper.

- **Giffen goods.** Slutsky: ε_p = ε_p^h − b·ε_w. A Giffen good needs an *inferior* staple with a *large budget
  share* and a subsistence floor. Source: Jensen & Miller 2008 AER 98(4) (rice in Hunan).
  - Minimal model: maximize fancy x_F subject to p_B·x_B + p_F·x_F ≤ w and a_B·x_B + a_F·x_F ≥ K.
    This gives x_B* = (p_F·K − a_F·w)/(a_B·p_F − a_F·p_B), and ∂x_B*/∂p_B > 0 in the middle-wealth
    band. Checked numerically: at w = 15, x_B goes 7.5 → 8.3 → 9.4 as p_B goes 1.0 → 1.2 → 1.4.
  - **Requires** at least 2 goods, multi-unit purchases, a binding per-period budget, and utility
    that is not quasi-linear. It **cannot emerge** in a single-good market where each buyer buys
    one unit and gets v − p.
  - Signature to look for: an inverted-U in the price response across wealth bands.
- **Luxury vs Veblen goods are different things.**
  - A luxury good has income elasticity > 1. It needs non-homothetic utility, e.g. Stone–Geary
    Σβ ln(x − γ).
  - A Veblen good has demand that rises with price because price itself gives utility. Leibenstein
    1950 QJE writes this as d(P, P^c), where P^c is the "conspicuous price"; that version is
    hard-coded. Bagwell & Bernheim 1996 AER make it emerge: purchases are visible, wealth is
    heterogeneous, and others reward the inferred type.
  - A pseudo-Veblen effect emerges for free when buyers infer quality from price.
- **Price as a quality signal.**
  - Milgrom & Roberts 1986 JPE: separation works because high-quality sellers earn repeat purchases.
  - Wolinsky 1983 RES: markups grow as consumers know less.
  - Bagwell & Riordan 1991 AER: high prices fall over time as information spreads.
  - Shapiro 1983 QJE: the reputation premium is p(q) = c(q) + r·[c(q) − c(q₀)]. It needs future
    rents, which short memory or cheap identity resets destroy.
- **Placebo effects of price.** Shiv, Carmon & Ariely 2005 JMR; Plassmann et al. 2008 PNAS (wine:
  20 subjects, no payment).
  - Model: experienced u = (1−ω)·q + ω·E[q | p, info]. The weight ω is a lever and defaults to 0.
- **Reference dependence (the "scam" feeling).** Kőszegi & Rabin 2006 QJE:
  - u = m(c) + μ(m(c) − m(r)). Gains are weighted by η and losses by ηλ. The reference point r is
    the buyer's *expectation*.
  - The model has multiple equilibria, so we must pick a selection rule.
  - λ ≈ 2.25 comes from Tversky & Kahneman 1992 JRU (not 1979) **[U values]**.
- **Market design.** Roth 2008 EJ: markets need thickness, must avoid congestion, and must be safe
  and simple. Further sources:
  - Einav et al. 2018 JPE: posted prices vs auctions.
  - Stigler 1961: search costs produce price dispersion.
  - Diamond 1971: with positive search costs, the equilibrium is the monopoly price.
  - Akerlof 1970: the lemons problem.
- **Willingness to pay (WTP).**
  - Logit demand: McFadden 1974; Berry 1994; BLP 1995.
  - The CARA mean-variance form μ − (ρ/2)σ² is exact **only for normal distributions**. For
    bimodal or scam distributions use the MGF form, CE = −(1/ρ)ln E[e^{−ρq}], or simulate.

## Foundations: how agents learn and talk
- **Bayesian quality learning.** Erdem & Keane 1996 Mktg Sci: Normal-Normal updating where each
  source has its own noise variance, plus a risk penalty on the uncertainty that remains.
  - Beta Reputation System (Jøsang & Ismail 2002): Beta(r+1, s+1) with forgetting
    r_n = λ·r_{n−1} + r_new. It warns against counting the same report twice.
- **Exploration.** Thompson sampling; UCB.
  - Gershman 2018 Cognition: humans mix *directed* exploration (an uncertainty bonus) with
    *random* exploration (Thompson-style).
- **Bounded rationality.**
  - Logit/QRE (McKelvey & Palfrey 1995): P ∝ exp(λU).
  - EWA (Camerer & Ho 1999 Econometrica) nests reinforcement learning and fictitious play. Its δ
    parameter weights foregone payoffs. This is the best-fitting model of seller adaptation.
  - Roth–Erev 1995 is a simpler reinforcement baseline.
  - Kirman & Vriend 2001 JEDC (the Marseille fish market) is the closest agent-based model to ours.
- **Social learning and diffusion.**
  - DeGroot / Golub & Jackson 2010: a crowd learns the truth only if no single agent's influence
    dominates.
  - DeMarzo, Vayanos & Zwiebel 2003 QJE (*persuasion bias*): repeated information is double-counted.
    This is gossip echo, and we control it with a dedup lever.
  - Information cascades (Bikhchandani, Hirshleifer & Welch 1992; Banerjee 1992): herding on what
    others are buying.
  - Maki–Thompson rumor model: spreaders stop when they meet someone who already knows. Under
    homogeneous mixing about 80% of the population ends up hearing a rumor.
  - Independent cascade and linear threshold models (Kempe, Kleinberg & Tardos 2003).
  - Vosoughi et al. 2018 Science: false news spreads farther, driven by novelty.
  - Topology:
    - Watts–Strogatz (small-world) and Barabási–Albert (scale-free) graphs.
    - On scale-free graphs the epidemic threshold approaches 0, so hubs make rumors unstoppable.
    - Centola & Macy 2007: complex contagions spread better on clustered networks.
- **Lying costs.**
  - Gneezy 2005 AER: lying rises with the liar's gain and falls with the harm to the receiver.
  - Abeler, Nosenzo & Raymond 2019 Econometrica: people care about honesty *and* about being seen
    as honest. Utility U = r − κ₁θ₁|r−ω| − κ₂θ₂Λ(r)·(range/2).
  - Kartik 2009 REStud: with lying costs, self-reports are inflated.
- **Trust in sources.**
  - TRAVOS weights each source by its past accuracy.
  - Bounded-confidence models (Hegselmann–Krause 2002; Deffuant et al. 2000) ignore reports that
    are too far from the current belief.
- **Sabotage.**
  - Lazear 1989 JPE: bigger prize spreads bring more sabotage.
  - Chowdhury & Gürtler 2015 Public Choice: saboteurs target the strongest rival. With 3 or more
    contestants, sabotage becomes a public good that attackers free-ride on.
- **Agent-based economics practice.**
  - Arthur 1994 (El Farol): agents use inductive predictors, and no common-expectation equilibrium
    exists.
  - Gode & Sunder zero-intelligence traders: separate the effect of the institution from the effect
    of cognition.
  - Tesfatsion 2006.
