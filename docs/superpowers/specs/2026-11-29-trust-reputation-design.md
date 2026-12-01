# Trust and reputation studies: design

Status: draft, 2026-11-29. Plan: `docs/superpowers/plans/2026-11-29-trust-reputation.md`.

## 1. Intent

The paper focuses on **trust and reputation**. The team will read the takeaway off the
simulations rather than fix it in advance. So the goal is to build and run a set of experiments
that can answer the open questions below whichever way the data falls. The experiments vary how
buyers form trust and which reputation attacks sellers use, and they measure both outcomes and
how accurate the trust itself is.

**Questions:**
- **Q1, trust models.** How do buyers with different trust mechanisms fare under honest and under
  adversarial sellers? We measure surplus, exposure to dishonest sellers, and how accurate their
  trust is. The mechanisms:
  - own experience only;
  - public ratings;
  - social Bayesian with trust in each source;
  - Tran & Cohen reputation thresholds;
  - prompted LLM;
  - learned PPO.
- **Q2, attacks.** Which reputation attacks work against which trust model? Attack success is the
  dishonest sellers' share of purchases and profit. The attacks:
  - build-then-milk: earn a reputation, then exploit it;
  - sabotage: smear rivals;
  - shading: lying claims.
- **Q3, population mix.** Do a few careful buyers protect credulous ones through ratings and
  gossip? Or do the credulous ones dilute the signal? We measure surplus by buyer type within the
  same market, as the share of careful buyers varies.
- **Q4, LLM trust (the human–AI interaction angle).** Do prompted LLM buyers rely on seller claims
  more than Bayesian agents do? Do a skeptical persona, or a reputation advisor in the prompt,
  change that?

**Non-goals:**
- new adversary mechanics such as fake accounts, cartels or identity resets;
- multiple agents learning at once;
- a dedicated collusion metric.

All of these are too large for the Dec 11 deadline.

**Anti-goal:** a study whose metrics can only confirm one story. Each question needs a control
condition where the effect could come out null: honest sellers, or all-lever buyers.

## 2. Agents

**Buyer trust models** (the variable of interest):

| Name | Mechanism | Status |
|---|---|---|
| `lever` | Normal beliefs about sellers; Beta trust in each message source; uses board, gossip and claims | exists |
| `beta_reputation` preset | ignores gossip, claims and herding; board plus own experience | exists |
| `solo_bandit` preset | own experience only | exists |
| `skeptic` preset | discounts rumors and claims | exists |
| `tran_cohen` kind | Tran & Cohen (2003): reputation in [-1, 1], reputable/disreputable thresholds, learned expected value, exploration ρ; rates truthfully, no gossip | **new** |
| LLM personas | `default`, `trusting`, `skeptical` persona text | **new wiring** |
| LLM + advisor | LLM buyer whose prompt adds a reputation estimate from a shadow `lever` buyer | **new** |
| PPO buyer | learned (existing pipeline); evaluated in the attack markets | runs only |

**Tran & Cohen buyer** (our adaptation; the poster gives the scheme, the constants are ours):
- **State per seller:** reputation `r` (starts at 0) and expected value `f` (starts at the
  value-range midpoint).
- **After each purchase** of realized value `q`, with surplus `v = θ·q − price`:
  - update the expected value: `f ← f + α(q − f)`;
  - if `v ≥ 0`: `r ← r + μ(1 − r)` when `r ≥ 0`, else `r ← r + μ(1 + r)`;
  - if `v < 0`: the same update with `ν` in place of `μ`.
- **Constants:** `ν = −2μ`, so reputation is "hard to build, easy to tear down".
  α = 0.3, μ = 0.2, Θ = 0.4 (reputable at or above), θ = −0.4 (disreputable at or below),
  ρ = 0.1.
- **Choosing, at each wake with no purchase yet this minute:**
  - With probability ρ, or when no reputable seller has an affordable listing, explore: buy a
    uniformly random affordable listing from a seller that isn't disreputable.
  - Otherwise buy the affordable listing from a reputable seller with the highest `θ·f − price`,
    and only if that is positive.
  - Never buy from a disreputable seller.
- **Ratings:** when ratings are enabled, it rates every purchase truthfully with `q`.
- **Short-horizon behavior (measured 2026-11-30):** with about 11 purchases per buyer per run,
  most purchases (0.89) are exploratory, from sellers not yet reputable. A seller needs 3 good
  purchases in a row to become reputable, and one bad purchase at r = 0 gives r = −0.4, a permanent
  ban (about 1.6 of 5 sellers per buyer), so these runs test the rule's short-horizon behavior
  rather than a converged reputation learner.

**Seller attack mixes** (5 sellers; the value distributions stay the defaults by index; every
seller has markup 0.5, facetious_prob 0 and sabotage_rate 0 unless its preset sets them, R41):

| Mix | Presets s0..s4 | Schedule |
|---|---|---|
| `honest` | all `honest` | none |
| `milk` | s0, s1 `build_then_milk`; rest `honest` | milkers' truthfulness and unit_honesty set to 0 at tick 90 (was 180; R41: buyers are budget-bound) |
| `smear` | s3, s4 `saboteur`; rest `honest` | none |
| `liars` | s3, s4 `shader`; rest `honest` | none |

## 3. Metrics (new, per run; NaN when undefined)

- `dishonest_purchase_share` and `dishonest_profit_share`: the share of purchases, and of seller
  profit, going to sellers whose preset is in `DISHONEST_PRESETS` = {build_then_milk,
  always_cheat, shader, saboteur}.
- `milk_exposure`: among purchases at or after the earliest milk schedule tick, the share from
  `build_then_milk` sellers.
- `source_trust_accuracy`: Pearson correlation between each lever buyer's final trust in a
  source and that source's truth rate (1 − its lie rate over labelled messages). It pools every
  (buyer, source) pair where the source sent the buyer at least one labelled message. It reads a
  new once-per-agent `agent_final` event logged at run end.
- `surplus_<type>`: mean buyer surplus per buyer type, where type = kind, plus the preset if any,
  plus the persona if any.
- `reliance_board`, `reliance_gossip`, `reliance_claim`: the existing `reliance_weights`, now
  added to the table, pooled and per buyer type (`reliance_<feat>_<type>`, for Q4).
- `purchase_share_<seller_id>`: share of purchases per seller. An attack's effect is the attacker
  slots' share minus the same slots' share in `honest`, paired by seed
  (`scripts/attack_effects.py`), because the slots' honest share is not 2/5.

## 4. Studies

| Study | Conditions | Seeds | Runs where |
|---|---|---|---|
| `trust_models` | 5 lever-family buyer models × 4 seller mixes (grid) | 10 | laptop |
| `trust_mix` | careful type {skeptic, tran_cohen} × careful share {0, .25, .5, .75, 1} × mix {milk, smear} | 10 | laptop |
| `llm_trust` | small LLM market: b00, b01 as {lever control, default, trusting, skeptical, advisor} × {honest, adversarial} | 5 | Oscar 7B (3B smoke locally) |
| PPO | PPO buyer evaluated in the `milk` and `smear` markets; PPO seller trained against lever buyers | per runbook | Oscar or laptop |

`study.py` gets a `grid:` form: named factor groups whose cartesian product gives the
conditions. Conditions are named `<level>__<level>`, and the levels are stored as tags
(`grid:<factor>`). The table adds a `t:<factor>` column for each one so figures can split by
factor.

**Population mix:** buyers get per-id `kind_ids` and `preset_ids` maps, and both roles get
per-id `personas`. Persona texts live in `configs/personas.yaml`, which the config hash covers.

## 5. Constraints

- **Determinism is preserved:** the same config and seed give a byte-identical log. New agents
  draw only from their own RNG; the advisor's shadow buyer gets a child RNG.
- **Defaults are unchanged:** existing configs keep their behavior. The new `agent_final` event
  changes log bytes, so it is recorded as a ruling.
- **Figures:** matplotlib goes in a new `analysis` extra. Figures are generated from
  `metrics.csv` and committed only as small PNG/PDF files under `paper/figures/`.

## 6. Left to the builder

Plot styling, internal helper structure, and the persona wording, within the intent: trusting
believes claims and ratings readily; skeptical verifies against its own experience.
