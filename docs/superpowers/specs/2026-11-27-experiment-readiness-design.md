# Experiment readiness: market defaults, training, studies (design)

Status: **approved** (2026-11-27). This builds on the simulator spec
(`2026-11-25-market-simulator-design.md`, still the authority for everything not changed here)
and settles CLAUDE.md "Decisions needed before experiments".

## 1. Intent

The simulator is built, but two things block the study.
1. **The default market can't show the effects we want to measure.**
   - A diagnostic sweep (2026-11-27, about 250 runs) found that at default settings 27% of
     sales are below cost and 16% go for under 0.5.
   - The cause is that every lever defaults to Beta(2, 2) on its range. Sellers therefore have
     an average 50% chance per price of a large random facetious cut, and nothing stops a price
     going below cost.
   - Every unit sells, and turning reputation on or off barely changes who sells.
   - The same sweep, with low facetious, ad and sabotage rates plus a cost floor, shows:
     - buyers' budgets bind;
     - sell-through is 0.78–0.95;
     - reputation on raises buyer surplus by 15–130%;
     - reputation on shifts sales toward the high-value sellers.
2. **Nothing trains or evaluates a learned agent yet.** The RL environment and dataset exist,
   but there are no training scripts. Learned agents must run before Dec 11.

This design makes the default market informative, adds training and evaluation for RL and
LLM agents, and adds the configs and analysis tooling for the paper's studies.

### Goals
- The default market is one where honest and deceptive strategies compete and the
  reputation channels measurably matter.
- One command each:
  - train a behavior-cloning (BC) agent;
  - train a PPO agent;
  - evaluate a trained agent against the lever agent it replaces;
  - run a small LLM market;
  - run a named study;
  - turn a sweep or study into a metrics table.
- Training can't exploit a known end of the run.
- Sweeps fit on a laptop disk (about 2–3 GB free).

### Non-goals
- Multi-agent RL with a shared policy. One learned agent per training run, among lever agents.
- Hyperparameter tuning beyond sensible SB3 defaults.
- Figures for the paper. The analysis table is the input to them, and plotting is done later.
- Changing the agent decision models beyond the cost floor and the message caps.

### Anti-goals
- Defaults tuned so a hoped-for result appears. The defaults are fixed from the diagnostic
  criterion in §3, and the study sweeps vary the levers.
- A trained agent that sees anything a lever agent can't (labels, unit values, the clock).
- Results that can't be reproduced from config + seed + saved model.

### Constraints
- About 2–3 GB of free disk once the model and torch are installed.
- Laptop only (Apple Silicon, 17 GB RAM). No GPU, so PPO trains on CPU.
- Deadline Dec 11. Training must be runnable by about Dec 1.
- Team-approved choices:
  - SB3 PPO with a discretizing wrapper (over a custom PPO);
  - `qwen2.5:3b-instruct` via Ollama on the laptop, with 7B on Oscar for real runs;
  - the default changes listed in §3.

## 2. Approaches considered

| Choice | Options | Decision |
|---|---|---|
| RL library | (a) **SB3 PPO**, single learned agent, actions discretized to MultiDiscrete; (b) custom PyTorch PPO with mixed heads and shared policy | **(a)** (team). Less custom code, well tested. SB3 cannot take our Dict action space directly, hence the wrapper. |
| Making the market informative | (a) more supply / less cash only; (b) **lower noise/adversarial lever defaults + cost floor + message caps + more supply** | **(b)**. The sweep showed (a) alone changes nothing (sellers fire-sale and everything sells). |
| Money valuation | linear in both choice and reward / CARA in both | **Linear** (team). Lever buyers already choose linearly, and it is easier to explain. CARA stays an option. |
| Run length | fixed / **optional random per run** | **Optional**: `n_ticks_range`, off by default, on in training configs (team). |
| Disk | keep raw JSONL / **gzip logs** | **gzip** (call). A 500-run sweep is about 4.5 GB raw, about 10× less gzipped. |
| Qwen | 7B locally / **3B locally + 7B on Oscar** | **3B locally** (team, disk). |

## 3. Market default changes

All of these go in `SimConfig()` defaults and `configs/base.yaml`, which mirrors them.

1. **Cost floor.**
   - The seller's adaptive price is `p = max(c, p*·exp(logM))`, applied before the facetious move.
   - A facetious move can still go below cost (by design facetious pricing can be anywhere on
     the line), and the existing final clamp `[0.01, max_price]` stays.
2. **Lower defaults for noise and adversarial levers.** `sellers.levers` gets default
   distributions, and every other lever stays Beta(2, 2):
   - `facetious_prob`: Beta(1, 9) (mean 0.1);
   - `facetious_scale`: Beta(1, 9);
   - seller `gossip_rate` (ads): Beta(1, 9);
   - `sabotage_rate`: Beta(1, 9).

   Sweeps and presets override them as before.
3. **Message caps.** A lever seller sends at most **one ad** and at most **one rival claim**
   per clock minute. The counter-gossip replies ("defend" ad and "retaliate" rival claim) count
   toward the same caps. Listing claims are not capped, since there is one per new unit.
4. **Supply.** `economy.stock = 6`, `economy.restock_per_minute = 4`. The RL observation's
   own-unit slots follow `stock`, so `obs_dim` changes.
5. **Money.** `economy.money_risk_aversion = 0.0` (linear). The LLM buyer prompt must state
   money's value correctly for a = 0 (one unit of cash is worth one unit of utility).
6. **Recalibrate.** Rerun `sweeps.calibrate` on the new defaults. If the build-then-milk /
   honest profit ratio for the chosen default `cost_ratio` and markup falls outside
   [0.8, 1.25], pick the grid point closest to 1 and record it. Add `--overwrite` to
   `calibrate` (parked issue).

**Acceptance criterion (the diagnostic, kept as a slow validation test).** Over 5 seeds at the
new defaults:
- sell-through < 0.95;
- mean buyer surplus with ratings+gossip+complaints on is greater than with them off;
- the high-value sellers' (s0, s1) trade share is greater with them on than off.

## 4. Run length randomization

- **Config.** `n_ticks_range: [lo, hi] | null` (default null). Both ends are multiples of
  `ticks_per_minute`, and `lo ≤ hi`.
- **Draw.** When set, the engine draws the run's length uniformly over whole minutes in
  [lo, hi] from a dedicated stream of the run seed, so it is deterministic per seed. It
  overrides `n_ticks`.
- **Recording.**
  - The realized length goes in the `run_start` event.
  - Everything downstream that reads `n_ticks` from config uses the realized value: the
    benchmarks' upper bound, calibration, metrics' minutes, `end_warning` timing, and schedule
    validation against the lower bound.
- **Visibility.** Agents still never see it.

## 5. Compressed event logs

- **Writing.** `run_simulation(..., compress=False)` and `--gzip` on `hmarket.run` write
  `events.jsonl.gz`.
  - Use gzip with `mtime=0` and no filename in the header, so the output stays byte-identical
    for the same config and seed.
  - Sweeps and studies default to compressed.
- **Reading.** One helper finds a run's log (`events.jsonl` or `events.jsonl.gz`).
  `read_events`, `load_run` and `load_transitions` accept either.
- **Hashing.** Compression is not part of `SimConfig`, so it doesn't change the config hash.

## 6. Training and evaluation (`hmarket/train/`, optional extra `[train]`)

- **Dependencies.** `torch` and `stable-baselines3` go in a new optional extra `train`, so the
  core install stays light. Tests for this package skip when they're missing.

### 6.1 Single-agent environment
- `SingleAgentEnv(gymnasium.Env)` wraps `MarketParallelEnv` with exactly one controlled agent
  (a buyer or a seller id).
- `reset(seed)` uses a new engine seed per episode (from the gymnasium seed sequence).
- **Sleeping ticks.**
  - Ticks where the controlled agent is asleep are stepped internally with a no-op action.
  - The agent gets an observation only when awake.
  - Rewards earned while asleep are added to the next step's reward.
- **Actions.** They are a `MultiDiscrete` view of the Dict action space, mapped back by a
  fixed table:
  - Buyer:
    - `choice` 33;
    - `gossip` 33;
    - `gossip_value` 11 bins (0, 2, …, 20);
    - `rate` 12 bins (none, 0, 2, …, 20).
  - Seller, per own-unit slot:
    - `price_mult` from 9 bins {0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0};
    - `claim_inflation` from 9 bins {0, …, 8}.

    Plus `sabotage` 6.
  - The binning table is in one place, and the inverse table maps logged actions to bins for BC.
- **Training configs.** These have `n_ticks_range: [300, 420]`.

### 6.2 Behavior cloning
- **CLI.**
  ```
  python -m hmarket.train.bc --runs <index.csv or run dirs> --agent-role buyer
      --out results/train/bc-buyer
  ```
- **Data.** Transitions come from lever-agent logs via `load_transitions` / `to_arrays`.
  - Only rows of the chosen role are used, and held-out runs are excluded.
  - Actions are discretized with §6.1's inverse table.
- **Training.** An SB3 PPO policy (same architecture as §6.3) is trained by maximizing the
  log-likelihood of the logged actions, with a validation split by run.
- **Output.**
  - It saves an SB3 model zip plus `train.json` (data, epochs, losses, seed).
  - It also reports validation accuracy on the `choice` head (buyers) or `price_mult` (sellers).

### 6.3 PPO
- **CLI.**
  ```
  python -m hmarket.train.ppo --config configs/train/buyer.yaml --agent b00
      --steps N [--init bc.zip] --seed S --out results/train/ppo-b00
  ```
- **Training.** SB3 `PPO("MlpPolicy")` with default hyperparameters, except `n_steps`, which
  is sized to about one episode.
- **Output.** It saves the model zip, the config and `train.json`: steps, the episode reward
  curve, wall time and seed.

### 6.4 Evaluation
- **Policy agent.** `PolicyAgent` implements the agent protocol (`act(obs) -> Decision`) by
  encoding the observation, calling the saved policy deterministically and decoding the
  action. Trained agents therefore run inside normal `run_simulation` runs with full logs and
  metrics.
- **CLI.**
  ```
  python -m hmarket.train.evaluate --model m.zip --agent b00 --config C --seeds 0..K
      [--heldout]
  ```
- **Comparison.** For each seed, it runs the market twice: once with the learned agent in that
  slot and once with the default lever agent (same seed, so the same population and value
  draws).
- **Output.** It writes `eval.csv` with, per seed:
  - the agent's total reward in both conditions;
  - the difference;
  - the market metrics from §8.

  Plus a summary with the mean difference and a 95% bootstrap CI.

## 7. LLM experiments

- **Default model.** `llm.model` becomes `qwen2.5:3b-instruct` (installed locally).
  `docs/llm-setup.md` keeps the 7B instructions for Oscar.
- **Small-market config.** `configs/experiments/llm_small.yaml`:
  - 8 buyers, 3 sellers, 10 minutes;
  - 2 LLM buyers and 1 LLM seller, the rest lever agents.
- **Runs.** These go through the study runner (§8) like any other condition, so LLM agents get
  the same metrics.
- **Token use.** The table reports token use from `llm_usage.json`.
- **Smoke test.** A live smoke test (`-m llm`) runs this config for 1 minute.

## 8. Studies and analysis

- **Study runner.**
  ```
  python -m hmarket.sweeps.study --study configs/studies/<name>.yaml --out results/<name>
      [--workers N]
  ```
  - A study is a list of named **conditions**, each a dict of dotted overrides on a base
    config, × `seeds`. This complements the LHS sweeps for designs with discrete conditions.
  - It writes the same `index.csv` format as sweeps, with a `condition` tag.
- **Studies to ship.**
  - `ablation.yaml` (Milestone 4 ladder, each rung adds one channel or behavior). The rungs:
    1. no communication (own history only);
    2. + ratings;
    3. + gossip and complaints;
    4. + misleading reports (buyer truthfulness Beta(2, 5), seller claim inflation via
       truthfulness Beta(2, 5));
    5. + sabotage (`sabotage_rate` Beta(5, 2));
    6. + seller adaptation (`responsiveness` and `rumor_reaction` at their defaults versus 0 in
       earlier rungs).
  - Focus-area LHS sweeps in `configs/sweeps/`:
    - `diffusion.yaml`:
      - network type ∈ {complete, ring, watts_strogatz, barabasi_albert, sbm};
      - buyer gossip_rate, forward_rate and truthfulness;
      - sbm held out.
    - `facetious.yaml`: seller facetious_prob, facetious_scale, facetious_up_bias and
      unit_honesty.
    - `adversarial.yaml`: sabotage_rate, seller truthfulness, and the share of skeptic buyers.
- **Analysis table.**
  ```
  python -m hmarket.analysis.table --index results/<x>/index.csv
  ```
  - It writes `metrics.csv` with one row per run: the index columns (point, seed, condition,
    tags, factor values) plus:
    - realized surplus;
    - buyer surplus;
    - per-seller profit and its mean by preset;
    - price–value correlation;
    - sell-through;
    - lie, fabrication and sabotage rates;
    - reputation accuracy;
    - belief calibration;
    - rumor reach, t50 and depth;
    - seller share of buyer-received messages;
    - `n_ticks` realized;
    - LLM tokens when present.
  - It also writes `summary.csv`: the mean and 95% CI of each metric by condition, or by
    point for sweeps.
  - Metrics that can't be computed for a run are NaN, never an error.

## 9. Validation
- The existing suite stays green, with tests updated where defaults changed their expected
  numbers. A test's *meaning* may not change silently: any rewritten assertion is recorded in
  `docs/decisions.md`.
- New tests:
  - the cost floor;
  - the message caps;
  - `n_ticks_range` determinism and validation;
  - gzip byte-identity and readers;
  - the MultiDiscrete round trip (bins ↔ Dict actions);
  - `SingleAgentEnv` (skips sleeping ticks and conserves rewards);
  - BC and PPO each run end-to-end on a tiny config for a few hundred steps;
  - `PolicyAgent` inside `run_simulation`;
  - the study runner and analysis table on a 2-condition × 2-seed study;
  - §3's acceptance criterion (slow).

## 10. Settled after the builder check (calls, open to override)
1. **Reward.**
   - The learned agent's reward is the engine's per-step reward:
     - buyer: utility + Δcash (linear money);
     - seller: price − cost per sale.
   - In `SingleAgentEnv`:
     - rewards earned while asleep are added to the next awake step;
     - rewards after the last awake step are added to the final (terminal) step;
     - so the episode total equals the agent's run total.
   - PPO uses SB3's default `n_steps` (2048), not "one episode".
   - Evaluation reports the total and the reward per minute.
   - Both conditions of a seed share its realized run length, since it is drawn from the run
     seed.
2. **Paired evaluation.**
   - The learned agent is swapped in through `run_simulation(agent_factory=...)`. The factory
     returns a `PolicyAgent` for the target id with that id's **unchanged spec**, and the
     default agents for everyone else.
   - Wakes are drawn by the engine from one stream using each spec's `activity`, and each agent
     has its own RNG child stream. So all other agents' random draws, and the wake sequence,
     match the lever condition until market state diverges because of the learned agent's
     actions.
   - The factory closure gives `PolicyAgent` the `cfg`, spec and encoding sizes that
     `encode_observation` / `decode_action` need.
   - A saved model records its `obs_dim`, role and action table. `PolicyAgent` fails loudly on
     a mismatch.
3. **BC data.**
   - BC covers **both roles**. Logged decisions become env actions through the existing
     `encode_action`, the inverse of `decode_action` (seller `price_mult` is relative to the
     same base decode uses). They are then mapped to the nearest §6.1 bin.
   - Information lost to binning, and actions that depend on hidden state, are accepted. BC
     imitates the policy's behavior given its observations.
   - BC trains on the non-held-out runs of a sweep (`split`), with a validation split by run.
4. **Roles.**
   - Buyer is the primary learned agent.
   - `configs/train/seller.yaml` and seller PPO also ship: the same code with a MultiDiscrete
     of 2·stock + 1 heads.
   - A model is tied to its config's observation size (see 2).
5. **Ablation ladder, exact.**
   - **Throughout:** every rung uses the new defaults (facetious low), and only these paths
     change.
   - **Rungs 1–5** fix `sellers.levers.responsiveness` and `rumor_reaction` to 0.
   - **Rungs 1–4** fix `sellers.levers.sabotage_rate` to 0.
   - **Rungs 1–3** fix buyer and seller `truthfulness` to 1.
   - **The rungs:**
     1. all of `ratings/gossip/complaints/seller_claims/rival_claims_enabled` false;
     2. ratings on;
     3. + gossip and complaints on;
     4. + seller_claims on, `buyers.levers.truthfulness` and `sellers.levers.truthfulness`
        Beta(2, 5);
     5. + rival_claims on, `sellers.levers.sabotage_rate` Beta(5, 2);
     6. + responsiveness and rumor_reaction at their default draws.
6. **Acceptance test.**
   - s0 and s1 are the high-value sellers by construction: the default `value_dists` have
     means 15 and 12, and the others have means of about 10, 10.25 and 6.
   - If the criterion fails after the changes, the levers are **not** retuned to make it pass.
     The failure is recorded and brought to the team.
7. **Cost floor.**
   - It is per unit with the seller's cost `c` (all of a seller's units share it), applied to
     the output price only.
   - `logM` and `_adapt` are unchanged.
8. **`n_ticks_range` mechanics.**
   - It is a `SimConfig` field, so it is in the hash.
   - Validation: both ends are minute multiples, `lo ≤ hi`, and schedules need
     `at_tick < lo`.
   - The realized value is logged as `n_ticks` in `run_start`, and `RunData.n_ticks` reads it.
     The readers named in §4 (`calibrate`, `upper_bound`, engine end-warning and done check)
     use the realized value.
   - It is set in base or study configs and is not a sweep factor, because a two-number list
     would read as a continuous range.
9. **LLM small market.**
   - LLM agents take no preset.
   - About 120 ticks × 3 LLM agents × activity ≈ 100–150 calls, so a few minutes on Qwen 3B.

## 11. Left to the builder
- Network architecture and BC optimizer details (SB3 default MLP and Adam are fine).
- The exact file split inside `hmarket/train/` and `hmarket/analysis/`.
- Whether the study runner shares code with `sweeps.run` (it should reuse `run_configs` and
  `write_index`).
- Reasonable small `--steps` defaults for smoke tests.
