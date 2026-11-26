# Market simulator: design

Status: **approved by the team** (2026-11-25). Background and citations are in
`docs/lit-notes.md`. Project purpose is in `CLAUDE.md`.

## 1. Intent

We are building a **simulator first**, as a testbed. In a repeated marketplace, sellers know the
true value of what they sell and buyers have to learn it. Agent behavior is set by **levers**:
tendencies to gossip, sabotage rivals, price facetiously, react to rumors and to buyer activity,
and so on. By sweeping the levers we can test many hypotheses about trust, reputation, information
diffusion on networks, and adversarial communication. Learned agents (RL or LLM), trained in
separate sandboxes, are swapped in later through the same interface. The simulator's logs have to
be good enough to train those agents and to compare them against each other.

Three focus areas carry through the design:
1. information diffusion and network structure;
2. facetious activity still leaving detectable signals in statements and behavior;
3. adversarial communication.

### Goals
- A deterministic engine (seeded, replayable) that owns all ground truth.
- Continuous product values. Prices are set by sellers. Experienced utility can depend on price.
- Behavior driven by levers, built on established models of bounded rationality, so the market
  cannot be solved trivially with game theory.
- Gossip and rumors that spread over a configurable network, with full provenance and
  true/false labels.
- Logs that serve as training data for later agents, with an agent interface that does not depend
  on market size or network.
- Offline benchmarks that results can be compared against.
- **Learned agents run before Dec 11** (team decision, 2026-11-25). v1 therefore ships the full
  plumbing for them:
  - the step API;
  - an RL wrapper (fixed-size tensors with masks, PettingZoo-style parallel env);
  - an LLM wrapper (observation → text prompt, JSON decision → validated `Decision`,
    provider-agnostic client with retries, caching and token logging);
  - a dataset loader that turns logs into (obs, action, action_prob, reward) for imitation or
    offline RL.
- Which learned agents to train (RL, LLM, or both) is decided at the agent stage. The plumbing
  supports either.

### Non-goals (v1)
- Multiple goods, baskets, or literal Giffen demand. Possible later.
- Regulators, platforms or any other third parties.
- Human participants. A GUI.
- Scope cuts for the paper. The team will decide those later, and the full design is built.

### Anti-goals (failure even if it "works")
- Ground truth that an LLM can change or invent. The engine alone decides values and payoffs.
- Built-in conclusions, for example deception that is always detected, or a dial agent with a
  closed-form optimal strategy that sweeps trivially recover.
- Runs that cannot be replayed exactly from config + seed.
- Information leaks: buyers seeing a unit's value, or any agent seeing labels or benchmarks.

### Constraints
- Paper due Dec 11, 2026. The infrastructure, environment, lever agents, metrics and
  learned-agent plumbing are needed **as soon as possible**. Learned agents must be trained and
  run before Dec 11.
- Team of 3. The code has to split cleanly into engine / agents / metrics.
- Runs on laptops. No GPU needed.

## 2. Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| Fixed agent *types* (honest, cheater, milker…) | Easy to build, but covers only a handful of hypotheses | Rejected. Types are recovered as *points in lever space* (§6.4). |
| **Lever-driven testbed** with continuous dials | Covers many hypotheses and suits training data and sweeps. More parameters to calibrate. | **Chosen** |
| Clock A: 30 synchronous one-minute rounds | Simplest. But timing carries no information, and gossip moves one hop per minute. | Rejected |
| **Clock B: fine ticks (5 s)**, one purchase per minute | Timing, bursts and rumor races become observable. Still fixed-step, so RL works. | **Chosen** |
| Single good vs multi-good baskets | Multi-good would be needed for literal Giffen behavior. | **Single good.** Giffen and luxury goods were examples of the price–utility relationship, which §4.2 covers. |

Decisions made by the team: simulator first; levers; the seller knows both its distribution and
the value of each unit; 30-minute runs; at most one purchase per buyer per minute; 5-second ticks;
single good. **Calls made by me are marked (call)** and are open to override.

## 3. Time model

- **Ticks:** 1 tick = 5 s of simulated time. A run is 30 min = **360 ticks** (config `n_ticks`).
- **Purchase limit (team decision):** at most **one purchase per clock minute** per buyer.
  Minute m is ticks 12m to 12m+11.
  - Within a minute a buyer can look, hear gossip, and reconsider before it commits. This models
    deliberating between purchases.
  - The limit resets at the start of each minute.
- **Who acts when:**
  - Each tick, each agent wakes with probability `activity_i` (a lever).
  - Agents that wake act in a random order drawn from the run's RNG.
  - Being first in a tick matters, because good units are limited.
- **Messages:** a message sent at tick t is delivered at t + latency(edge). Latency is drawn once
  per edge from `latency_ticks` (default 1–3). (call) A recipient handles its inbox when it next
  wakes.
- **Ratings** posted at tick t are visible from tick t+1.
- **End time (team decision):** agents are **never told** the run length or the clock.
  - Setting `end_warning_minutes` (default off; typical value 10): when that many minutes remain,
    every agent receives a one-time notice that the market closes in 10 minutes.
  - This is the switch for testing end-game scams (Kreps–Wilson; the Diplomacy "late deviator").

## 4. World

### 4.1 Sellers and units
- **Distribution:** seller j has a value distribution D_j: any sampleable distribution from config,
  e.g. normal, beta, bimodal mixture ("lottery"), heavy left tail ("scam").
  - Default scale: values on [0, 20] in money units. (call)
- **Units:** a seller holds up to `stock_j` listed units. Each unit's value q is drawn from D_j
  when it is created. The seller sees q; buyers do not. Units restock at `restock_rate_j` per
  minute. (call)
- **Cost:** per-unit cost c_j = `cost_ratio` × E[D_j], default 0.5. (call; an Akerlof-style own
  valuation is a config alternative)
- **Listings:** a listing shows unit id, price, seller id, and an optional claimed value. The
  claim is a message and may be false.

### 4.2 Utility
- **Base value:** q is the drawn value.
- **Experienced utility of buyer i** for a unit bought at price p:
  `u = θ_i·[(1−ω_i)·q + ω_i·E_i[q|p,info]] + s_i·g(p) + η_i·μ_λ(θ_i·q − θ_i·E_i[q])`
  - The ω term is **placebo**: an expectation that rises with price raises experienced utility
    (Plassmann et al. 2008).
  - s·g(p) is **status**, a Veblen-style term with g(p) = ln(p/p_ref).
  - μ_λ is **disappointment**, Kőszegi–Rabin gain–loss. Gains are weighted by η and losses by ηλ,
    with λ default 2.25. The reference point is the buyer's expectation at the moment it bought.
  - **Price as signal** is the fourth channel. It is a *belief* effect (§5.1), not a utility term.
- **Defaults:** ω = s = η = 0, so u = θ·q and utility equals scaled quality. Each channel is a
  separate switch, so they can be studied one at a time.

### 4.3 Money and reward
- **Buyers:** start with endowment W_i (default 100) and get income `income_i` per minute
  (default 0). (call) They cannot spend more than they hold.
  - Reward R_i = Σ u + V(money at the end), with V concave (CARA, `money_risk_aversion`), so money
    is worth less the more a buyer has.
  - The outside option, not buying, is worth 0 this tick.
- **Sellers:** reward = Σ (p − c) over units sold.

### 4.4 Network
- **Buyer graph G**, chosen by `network.type`:
  - complete;
  - ring lattice;
  - Watts–Strogatz (small world);
  - Barabási–Albert (hubs);
  - stochastic block (communities).
  - Size and parameters come from config, and graphs are generated with networkx from the run seed.
- **Sellers** are attached as broadcast nodes reaching `seller_reach` (a fraction of buyers,
  chosen at random). Messages from sellers to buyers use these edges.
- **Seller-to-seller channel:** switch, default off.

### 4.5 Negotiation (switch, default off)
- The buyer may send one counteroffer on a listing. The seller accepts or rejects on its next wake.
- Pending offers expire after `offer_ttl` ticks. (call)

## 5. Agent cognition: the lever agent

Every agent implements the same interface (§7). The **lever agent** is the default implementation.
It is bounded-rational and parameterized. All levers are in [0, 1] unless noted.

### 5.1 Buyer
**State:**
- a belief about each seller's value: Normal, with mean and precision (μ_ij, τ_ij), starting
  from a prior;
- a trust score for each source k (neighbor, seller, rating board), held as Beta(a_ik, b_ik)
  with T_ik = a/(a+b);
- the set of rumor IDs already heard.

**Belief update** (precision-weighted, with forgetting `memory_i`):
- `τ' = memory·τ + Σ w_s·τ_s`
- `μ' = (memory·τ·μ + Σ w_s·τ_s·y_s)/τ'`

| Signal | Weight w_s |
|---|---|
| own purchase (q inferred from u) | 1 |
| public rating mean | n_ratings × T_i,board |
| gossip m from k | `rumor_susceptibility` × T_ik × 1(\|m−μ\| ≤ `open_mindedness`·range) × (1 − `echo_dedup`·already_heard) |
| activity: recent sales or sold-out at j | `herding` |
| price as signal: y = a + b·p, with (a, b) fitted to the buyer's own past purchases | `price_signal_reliance` |

**What a buyer learns, and what reports say (call):**
- **Own purchase:** the buyer observes its experienced u, not q. It estimates
  q̂ = u/θ_i using only its own taste. Placebo, status and disappointment therefore *distort*
  its learning, which is the intended effect.
- **Reports:** every report (gossip, rating, claim) is stated on the **q̂ scale**: "how good it
  was", normalized by the sender's own taste. Honest buyers with different tastes then agree,
  apart from placebo and noise.
- **Lie label:** `is_lie` compares a report with the *sender's own* q̂ (for sellers, with the
  true q). Honest disagreement is never labeled a lie.
- **Listing claims** are one more signal for that listing only:
  WTP_l = CE over the belief, shifted by `claim_reliance` × T_i,j × (claim − μ_ij). T_i,j is the
  buyer's trust in seller j as a source. Lying in claims therefore pays until trust in that
  seller erodes.

**Ratings (call):**
- **Who rates:** after each purchase, the buyer rates with probability `rating_rate` (a lever).
- **Scale and honesty:** ratings use the q̂ scale. They carry the same bias as gossip
  (`truthfulness`, plus the gain from understating good sellers to compete for their units).
- **Who may rate:** buyers who bought from the seller only (switch `ratings_verified`, default
  on). With the switch off, anyone can rate, which allows fake reviews and sabotage.
- **Board:** shows, per seller, the mean, the count, and the last k ratings.
- **Ratings off:** turning the board off (`ratings_enabled=false`) gives the no-feedback arm.

**Trust update:** after a buyer's own purchase from j, every source that reported on j is scored.
a += 1 if its report was within ε of the buyer's experience, otherwise b += 1. Old counts decay by
`memory`.

**Willingness to pay:**
- WTP_ij = CE_ρ(belief_ij) + `exploration`·c/√τ_ij.
- CE_ρ is the certainty equivalent under risk aversion ρ_i, computed exactly or by sampling. Do
  not use the mean-variance shortcut, which fails for non-normal value distributions.

**Choice:** when a buyer wakes and has not yet bought this minute, it picks a listing or waits.
- The probability of choosing listing l is ∝ exp(`rationality`·(WTP − p_l)). Waiting has
  utility 0.
- Thompson-style sampling from the belief adds random exploration.
- `rationality` is a positive scale, not limited to [0, 1].

**Gossip about its own purchase:** with probability `gossip_rate`, the buyer reports to a random
subset of its neighbors.
- The report is m = u + bias. The bias is the softmax-best trade-off between the gain from lying
  and a lying cost (1 − `truthfulness`)⁻¹-scaled × |m − u| (Abeler et al. 2019). (call: the exact
  softmax form is the builder's choice.)
- The gain from lying is positive when the buyer **competes** for scarce good units. It can then
  understate good sellers.

**Forwarding:** a received rumor is forwarded with probability
`forward_rate` × T_ik × (1 + `novelty_boost`·|m − μ|).
- A rumor is never forwarded to a neighbor known to have heard it. This is Maki–Thompson
  stifling: knowledge is tracked per edge when the neighbor has replied about the same rumor ID.
  (call)

### 5.2 Seller
**Knowledge:** D_j, the value q of every unit, its own cost, its own sales, public ratings, and
messages it receives.
- **No engine leak:** sellers never see buyer-to-buyer gossip.
- **What sellers can learn from:**
  - their own ratings;
  - their sales rate;
  - **complaints**, messages that buyers send to the seller after a purchase. These are sent with
    probability `complain_rate` when q̂ falls short of what the buyer expected.
  - In the adaptation rule below, `net_negative_rumors_about_j` is built only from those signals.
- **Retaliation target:** the rival whose sales share rose most while j's fell. (call)

**Perceived reputation R̂_j:** the mean of recent public ratings, adjusted by its sales rate.

**Pricing a unit of value q:**
- Anchor: `p* = c + markup·[unit_honesty·(θ̄·q) + (1−unit_honesty)·R̂_j − c]`.
- **Facetious pricing:** with probability `facetious_prob`, the price moves away from the anchor
  by d ~ |N(0, `facetious_scale`·range)|.
  - The sign is up with probability `facetious_up_bias`. Up trades on price-as-signal; down is
    a lure.
- Every price is logged with its gap to the unit's true value and its gap to R̂_j.

**Adaptation on each wake:**
- `log p ← log p + responsiveness·[(sales_rate − target)/target + ψ·1(rival sold out) − rumor_reaction·net_negative_rumors_about_j]`
- Repricing is limited to once per `reprice_cooldown` ticks. (call)

**Talk:**
- **Self-claims** on listings: claimed value = q + inflation, with inflation from the same
  lying-cost trade-off scaled by `truthfulness` (Kartik 2009).
- **Rival claims:** with probability `sabotage_rate`, send a false negative claim about the
  strongest rival, judged by recent sales share. Recipients are drawn from the seller's reach.
- **Counter-gossip:** when net negative rumors about j cross a threshold, either defend (a
  self-claim) or, if the sabotage level is high, retaliate against the rival believed to be the
  source.

### 5.3 Lever table

Each lever is drawn per agent from a configurable distribution (default Beta(2, 2) on its range).

**Schedules (call):**
- A lever can be given a **schedule**: piecewise-constant in time, or switching on a trigger such
  as "end warning received", which needs `end_warning_minutes`. Agents cannot see the clock, so
  time-based schedules use the engine's tick and are fixed by the experimenter.
- This is how build-then-milk sellers and end-game scams are expressed.
- Every lever change is logged as a `lever_change` event.

**Intent log (call):** before a lever agent talks, it logs an `intent` event (planned report vs
its own q̂). For lever agents, intent and the message always match. The premeditation metric
therefore applies only to LLM agents later, and is not a v1 metric.

| Lever | Agent | Meaning |
|---|---|---|
| activity | both | chance of waking each tick |
| gossip_rate, truthfulness, forward_rate, novelty_boost | both | talk |
| rumor_susceptibility, open_mindedness, echo_dedup | buyer | how much rumors move beliefs |
| herding, price_signal_reliance, exploration, rationality, risk aversion ρ, memory | buyer | inference and choice |
| θ (taste), ω (placebo), s (status), η, λ (disappointment) | buyer | utility channels |
| markup, unit_honesty, facetious_prob/scale/up_bias | seller | pricing |
| responsiveness, rumor_reaction, sabotage_rate | seller | adaptation and adversarial talk |

## 6. Logs, labels and training data

### 6.1 Event log
An append-only event stream, one record per event, versioned by `schema_version`. Event types:
- `wake`
- `observe`, which carries what the agent saw: a full snapshot each minute plus diffs in between
  (call)
- `list`
- `reprice`
- `message_send`, `message_deliver`
- `purchase`
- `rate`
- `offer`
- `restock`
- `reward`

Every action event carries:
- the agent id;
- the tick;
- the action;
- **the probability the policy assigned to that action**, which makes off-policy evaluation and
  imitation learning possible;
- the agent's lever vector id;
- its private belief summary.

### 6.2 Message content: natural language plus structure (team decision)
Every message (gossip, forwarded rumor, rating comment, complaint, claim, ad, counter-gossip) is
logged with both:
- **`text`:** the natural-language content as the recipient sees it;
- **`fields`:** the structured content (about-seller, reported q̂, sentiment, recommend).

How each agent type produces them:
- **LLM agents** write `text` freely. The engine parses it into `fields`, using the model's own
  JSON output and falling back to an extraction prompt.
- **Lever agents** produce `fields` from their equations, then render `text`:
  - by default, from varied templates;
  - with switch `render_text_with_llm` on, by the configured LLM, so the language is natural
    while the content stays controlled.
- Recipients that are LLM agents read `text`. Lever and RL agents read `fields`.
- Labels (§6.3) are computed from `fields`. The raw `text` is kept for language analysis: tone,
  hedging, and deception cues in phrasing (focus area 2).

### 6.3 Ground-truth labels
Attached to each message and listing:
- `is_lie`: |claimed − true| > ε, where "true" is the speaker's own experience or knowledge;
- `lie_sign`;
- `is_sabotage`: a false negative about a rival;
- `rumor_id`, `origin`, `hop`, `parent_msg`;
- the price gaps from §5.2.

These are logged but **never shown to agents**.

### 6.4 Observer view
A derived table of what an outsider could see:
- message volume and timing per agent;
- bursts;
- the gap between claims and prices;
- rumor cascade shapes.

It is used to test whether facetious or adversarial activity leaves detectable fingerprints.

### 6.5 Sweeps and coverage
- A sweep runner samples configs by Latin hypercube over levers and settings.
- **Held-out regions** (for example `network.type = barabasi_albert`, or sabotage above 0.7) are
  tagged and excluded from training splits, so agents can be tested on settings they did not see.
- Named presets reproduce the classic types as points in lever space: honest, always-cheat,
  shader, build-then-milk, saboteur, zero-intelligence buyer, Beta-reputation buyer, skeptic.
  These presets are the sanity checks.

### 6.6 Storage
- Events go to JSONL (or Parquet) under `results/<sweep>/<run_id>/`, next to `config.yaml` and
  `seed`.
- Large logs are not committed. Summaries are.

## 7. Agent interface (so agents can be swapped in from other sandboxes)

```python
class Agent:
    def act(self, obs: Observation) -> Decision: ...  # Decision = actions + messages + action_probs
```

- **Observation** is a structured, market-size-agnostic object: own state, visible listings (a
  variable-length list), inbox messages, and the public rating board.
  - Agents do not see the clock. The observation carries only "a new minute has started" (needed
    for the purchase limit) and the end-warning flag, if that setting is on.
- **RL wrapper:** turns the observation into fixed-size tensors with max-N padding and masks.
  - The action space has three parts: choose a listing or wait; price as a continuous multiplier
    on the anchor; message as a structured (target, about, reported q̂) triple.
- **LLM wrapper:** renders the observation as a text prompt and parses a JSON decision.
  - The private `plan` field is logged as the `intent` event, so the premeditation metric applies.
  - Free-text messages are parsed into the same structured fields, so labels and metrics are the
    same for every agent type.
  - Both wrappers are in v1.
- Agents never get a handle to the engine. They see only their `Observation`.
- The engine validates every `Decision`: one purchase per minute, budget, stock, and allowed recipients.
  Invalid decisions are logged and dropped.
- **Step API (call):** the engine exposes `reset(config, seed)` and `step()`, which advances one
  tick. Any agent can instead be marked **external**. For external agents, `step()` returns their
  pending observations and waits for their decisions. Online training and training from logs are
  then both possible without changing the engine.

## 8. Metrics and benchmarks

**Metrics, computed from logs:**
- normalized allocative efficiency;
- price–value correlation, and price gaps;
- lie and sabotage rates;
- reputation accuracy: corr(beliefs, E[D_j]);
- belief calibration;
- reliance weights;
- rumor reach, speed, depth and distortion along the provenance tree;
- reward by lever profile;
- profit-versus-dishonesty frontiers.

**Welfare (call):**
- The headline is *material* surplus Σ(θ·q − c).
- *Full-u* welfare, which includes the placebo, status and disappointment terms, is reported
  separately.
- **Upper bound:** a static assignment of every unit produced in the run to buyers, maximizing
  Σ(θ·q − c). It respects each buyer's 30-purchase cap and budget, and ignores timing.
- Efficiency = realized surplus / upper bound.

**Offline benchmarks:**
- the full-information allocation, which is the welfare upper bound;
- a single-buyer Bayes-optimal learner with no social channel;
- the logit-Bertrand reference markup;
- DeGroot / Golub–Jackson results and Maki–Thompson reach (about 80% under homogeneous mixing) on
  the actual graph;
- zero-intelligence buyers;
- QRE/EWA parameters fitted to logs.

## 9. Validation (must pass before any experiment)
- **Invariants:**
  - money is conserved;
  - the one-purchase-per-minute limit and the budget are never violated;
  - buyers never receive q before buying;
  - the same config and seed give a byte-identical log.
- **Scenario checks:**
  - Full information with honest presets → efficiency ≈ 1.
  - No reputation channels → lemons drift. The share of high-value sellers in trades should fall.
  - Complete graph with forwarding on → rumor reach within the Maki–Thompson range.
  - Each utility channel switched on alone moves its intended metric. For example, placebo on
    should raise the correlation between price and rating.
- **Calibration:**
  - Before any study, sweep the presets until honest and deceptive sellers earn comparable
    profits in the baseline. Then those strategies genuinely compete (proposal open problem #3).
  - Record the chosen defaults.

## 10. Code layout (call)
```
sim/clock.py sim/engine.py sim/world.py sim/network.py sim/messages.py
sim/config.py        # dataclasses + YAML; presets
agents/base.py agents/lever_buyer.py agents/lever_seller.py agents/presets.py
logging_/events.py   # schema + writer
metrics/ benchmarks/ sweeps/run.py tests/
```
Python 3.11+, numpy, networkx, pyyaml, and pytest; pandas/pyarrow for analysis.
- **RL:** the wrapper implements the PettingZoo `ParallelEnv` API, so standard trainers can
  plug in. Pin the version when it is added.
- **LLM (team decision):** **open-source models, with a Qwen-family instruct model as the
  default.**
  - The client sits behind one interface (`llm/client.py`) that speaks the OpenAI-compatible
    chat API. That API is served locally by Ollama on laptops, or by vLLM on Oscar or department
    GPUs.
  - Changing the model means changing `llm.model` and `llm.base_url` in config. Any other
    open-source model or hosted API can be plugged in the same way.
  - The client logs the model id, temperature, seed, and token counts for every call. The exact
    Qwen model and size are chosen at setup and pinned in config.
- **Extra modules:** `wrappers/rl_env.py`, `wrappers/llm_agent.py`, `data/dataset.py`.

## 11. Left to the builder
- Exact softmax forms and temperatures inside the lying-cost choice.
- Default numeric ranges for each lever, settled through the §9 calibration.
- File formats (JSONL vs Parquet).
- Performance work.
- The exact R̂_j estimator.
- The internal shape of the observation diff.
