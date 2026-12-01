# Build decisions (rulings)

These are the decisions made during the simulator build (2026-11-25/26) where the plan was silent,
conflicted with itself, or was overridden by the spec. Each entry gives the decision and what it
costs if it turns out to be wrong. The spec (`docs/superpowers/specs/2026-11-25-market-simulator-design.md`)
remains the authority.

## Engine and data
- **R1.** Fixed and preset lever values are not clamped to LEVER_RANGES. The ranges only scale
  beta/uniform draws. *Cost:* a mistyped extreme value isn't clamped (unknown lever keys are now
  rejected).
- **R2.** A fallback text renderer existed until templates arrived (superseded by `TemplateRenderer`).
- **R4.** `UTILITY_RANGES` lives in `population.py` (θ ∈ [0.8, 1.2] etc.).
- **R6.** Agents' inbox copies have `tick_sent = deliver_tick = -1`, and the log keeps the true
  ticks. Later, origin, hop and parent_msg were redacted too. *Cost:* agents get no message timing.
- **R7.** The truth for a buyer report's label is the sender's own q̂ = utility/θ from its latest
  purchase from that seller, so honesty is judged against the sender's belief. `is_lie_mean` was
  added for multi-purchase summaries. *Cost:* lie labels measure honesty relative to the sender's
  belief, not to the product's true quality.
- **R8.** θ̄ is the mean θ of the run's buyers. It is used for gap_true and the seller price anchor.
- **R9 / R27.** Non-serializable intents, bad action_probs, and RL actions that are arrays or NaN
  are rejected or sanitized, never crash the run.
- **R14.** It is enough for a decision's intent to cover every planned report, including listing
  claims. The engine's order of sub-actions is unchanged.
- **R28.** Each observe event carries the decision's action_probs. The dataset's `action_prob` is
  the product of those, which covers the purchase-or-wait choice.
- **R29.** Rewards earned before an agent's first wake go into its first row. Agents that never
  wake appear in `df.attrs["unattributed_rewards"]`.

## Lever agents
- **R10 / R12.** Herding and price-signal updates happen once per observed minute and once per
  seller. *Cost:* the herding effect is weaker.
- **R11.** Lever agents receive the ChannelConfig (the market's rules are public) and skip
  disabled channels.
- **Forward noise.** The truthfulness noise is a standard deviation.
- **R13.** The seller price multiplier is clamped to [0.25, 4] times the anchor.
- **R16–R18.** Purchase expectation depends on price through the buyer's fitted price→q̂ line.
  The line is used only once the buyer's past prices span at least 1.0, its prediction is clipped
  to the value range, and the final expectation is also clipped to the range.

## Validation
- **R15.** The default supply saturates demand, so the reputation trade-share test uses an
  adjusted scenario (stock 10, restock 5). A price-premium test covers the default supply.

## LLM agents
- **R19.** No Ollama or vLLM was installed and no model was downloaded during the build. Live
  tests are skipped (`HMARKET_LLM_LIVE=1`).
- **R20 / R23.** LLM agents keep a private memory of their last 5 plans and the last 20 messages
  they heard, and they can forward remembered messages. *Cost:* longer prompts.
- **R21.** Claim records that are never delivered use template text, so they cost no LLM calls.
- **R22.** A client failure after retries becomes an `llm_error` on that turn. The run stops
  after 20 consecutive failures.

## RL environment
- **R3.** `encode_observation(..., awake=)` takes an awake flag. Sleeping agents get a placeholder
  observation.
- **R24.** The per-listing slot holds the seller's listed units divided by stock. The original
  sold_out feature was always 0.
- **R25.** Continuous actions are clipped to their declared ranges, and NaN means "none".
- **R26.** This overrides the layout the plan pinned. Listing rows have an `is_own` flag, and
  sellers get an own-state block (cost, listed count, sales, and their own unit slots). Buyers
  get zeros there. A later fix added seller identity features to buyer rows.

## Experiment-readiness defaults (2026-11-27)
New defaults: cost floor on adaptive pricing, one ad and one rival claim per seller per minute,
seller levers Beta(1, 9), stock 6, restock 4, money risk aversion 0, model qwen2.5:3b-instruct.
- **R31.** `test_unsold_lowers_price`: price falls 12 -> 7.28 -> 5.0 (cost) and stays, where it
  used to fall to 0.25x. *Cost:* none; the old floor was the bug.
- **R32.** Tests written for 3 units per seller and CARA a = 0.01 pin them in their own config:
  `test_engine_market.py` (`OLD_ECON`) and the encode/decode round trips in `test_rl_env.py`
  (`STOCK3`). `test_dataset.py` expects obs_dim 618 (stock 6, was 609) and price_mult width 6.
  *Cost:* these tests no longer exercise the shipped defaults.
- **R33.** `test_complete_graph_rumor_reach` no longer pins old defaults. Not a bug: the first hop
  forwards with probability forward_rate x trust(sender) x (1 + boost x novelty), and trust in an
  unseen sender is the Beta(1, 1) prior 0.5, so about half the seeds die at the first hop (reach
  1/20) at any defaults; old seeds 0-2 just happened to spread. The test now runs 8 seeds at the
  new defaults, asserts dead seeds stop at 0.05, at least 2 spread, and spread ones reach [0.6, 1].
  *Cost:* none for the market; diffusion studies should seed several rumors per run.
- **R34.** `test_counter_*` setup wake now ends the minute (`new_minute=True` on the test wake),
  since the setup wake consumes the per-minute rival cap. A capped retaliation is dropped, not
  deferred. *Cost:* a seller that already sabotaged this minute does not also retaliate.
- **R35.** Recalibration on the new defaults (60 runs, `results/calibration/summary.json`): the
  point (cost_ratio 0.5, markup 0.5) has milk/honest profit ratio 0.972, inside [0.8, 1.25], so
  `cost_ratio = 0.5` and markup Beta(2, 2) stay. All 12 grid points are in band (0.877-1.027);
  sell-through 0.89-0.92, buyer end cash 2.6-4.0 of 100. *Cost:* buyers end nearly out of cash,
  so spending is budget-bound; ratios below 1 mean milking slightly underperforms honesty.
  Acceptance test `test_default_market_reputation_matters` (seeds 0-4, on vs off): sell-through
  0.895 / 0.890, buyer surplus 667.2 / 498.2, top-2 share 0.396 / 0.366; passed first run.

## Process
- **R5.** Commit trailers name the model that wrote each commit.
- **Task 17.** The first commit has no record of a failing test run. This is parked, since it
  can't be fixed after the fact.

## Team decisions from R30: settled 2026-11-27
Settled by [`docs/superpowers/specs/2026-11-27-experiment-readiness-design.md`](superpowers/specs/2026-11-27-experiment-readiness-design.md).
Originally listed here as deliberately not fixed:
- money valuation: now linear (`money_risk_aversion = 0`), so buyer choice and reward agree;
- the default flood of seller ads and sabotage: capped at one ad and one rival claim per seller
  per minute, with Beta(1, 9) seller levers;
- demand saturation: stock 6, restock 4; buyers end with ~3 of 100 cash (budget-bound), sell-through
  ~0.89-0.92 (R35);
- run length: `n_ticks_range` draws the length per seed (used in `configs/train/*.yaml`; the base
  default stays 360);
- Qwen: `qwen2.5:3b-instruct` installed locally and pinned as the default; 7B on Oscar.

- **R36.** End-to-end smoke (2026-11-27, `results/smoke/`): the PPO policy (20 000 steps) earned
  reward 0.0 on all 5 eval seeds. Cause: evaluation took the per-head argmax, and the 33-way
  choice head's argmax is "wait" even when buying holds most of the probability mass, so the
  evaluated agent never bought. Training reward was not zero (first-30 episodes mean 4.7, last-30
  mean 8.4). Superseded by R37; numbers are in `README.md` -> "Where we are". *Cost:* any earlier
  "learned agents need more training" reading was wrong.
- **R37.** `PolicyAgent` samples each MultiDiscrete head from the policy's distribution with the
  agent's own RNG stream (inverse CDF), default `deterministic=False`; `--deterministic` keeps
  the argmax (`model.predict`). Overrides spec 6.4 "calls the saved policy deterministically":
  argmax always waits (R36), and SB3's own `deterministic=False` samples from an unseeded torch
  RNG, which would break byte-identical logs. Evaluation output records model path + sha256,
  agent, seeds, mode and config hash (`eval_summary.json`, `policy.json`). *Cost if wrong:*
  evaluation is a stochastic-policy estimate, not the greedy policy; a seed fully determines it.
- **R38.** `configs/sweeps/adversarial.yaml` deviates from the proposal's "share of skeptic
  buyers": buyers have a single population preset, so it sweeps the skeptic levers
  (`rumor_susceptibility`, `open_mindedness`, `echo_dedup`) instead. *Cost if wrong:* it varies
  how skeptical every buyer is, not how many buyers are skeptical; mixed populations need new
  config support.
- **R39.** (2026-11-30) A forward is labeled against the value it relays, not the forwarder's
  own experience: `is_lie` = distortion of the parent's value (`lie_sign` its direction),
  `is_fabricated` False, `is_lie_mean` None; `contradicts_own` keeps the old relay-vs-own check.
  Before this, faithful forwards counted as lies (74-78% of forwards in truthful r3 runs, making
  r3's lie_rate 0.38) or as fabricated. Runs before 2026-11-30 have inflated `lie_rate` and
  `fabrication_rate`. The table now also writes `lie_rate_<kind>` and, for studies, `paired.csv`
  (same-seed differences between adjacent conditions). *Cost if wrong:* knowingly relaying a
  claim you believe false is not counted as a lie; use `contradicts_own` for that. (The demand
  metric `surplus_per_purchase` was renamed `mean_purchase_surplus` in the same pass.)
- **R40.** (2026-11-30) The engine logs one `agent_final{agent, summary}` per agent that has
  `final_summary()` (lever and Tran & Cohen buyers), in agent-id order just before `run_end`.
  This changes the log bytes of every config: runs before this date do not compare byte-for-byte
  (same config and seed are still identical after it). Lever buyers' summary carries final
  beliefs and `trust` per source with evidence; `source_trust_accuracy` reads it. *Cost if
  wrong:* old run directories need a re-run to get trust metrics. `run_start` now also records
  `persona` per agent (null for most agents), and the config dump carries empty `kind_ids`,
  `preset_ids` and `personas` maps.
- **R41.** (2026-11-30, final-review fixes) In every trust-study seller mix (`trust_models`,
  `trust_mix`, `llm_trust`) all sellers get fixed markup 0.5, facetious_prob 0 and sabotage_rate 0
  (presets still override their own levers), so an attack mix differs from `honest` only in the
  attack levers. The milk switch moves from tick 180 to 90 (the share of lever-buyer purchases
  after the switch was 0.088 at 180, 0.431 at 90). `llm_trust` keeps tick 60, and its adversarial
  s1 is `honest`. Attack effects are measured against the same seller slots in `honest`, not
  against 0.40 (`scripts/attack_effects.py`). *Cost if wrong:* trust results from before this
  rerun are not comparable.

## Parked minor issues (final review)
- Runs are byte-identical for the same config and seed on one platform, but not across platforms.
  The same lever-only eval run (seed 102) gives buyer surplus 510.0 on macOS arm64 and 518.2 on
  Oscar (Linux x86-64), probably from floating-point differences. Compare runs only within one
  machine type: all paper numbers come from Oscar, or all from the laptop.
- Under η > 0, a receiving buyer's trust check compares a clipped report with its own unclipped q̂.
- The RL own-q̂ feature isn't clamped under η > 0. This only affects scaling.
- LLM message values aren't clipped while their truth is clamped. This is intentional, since the
  scale is 0–20.
