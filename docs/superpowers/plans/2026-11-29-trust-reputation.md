# Trust and Reputation Studies Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the buyer trust models, seller attack mixes, trust metrics and study configs needed
to answer Q1–Q4 of the spec. Run the lever studies locally, and leave the LLM and PPO studies
ready to run on Oscar.

**Architecture:**
- **Config:** per-id population maps (`kind_ids`, `preset_ids`, `personas`) and a `tran_cohen`
  buyer kind plug into the existing population and factory.
- **Engine:** logs one `agent_final` event per agent at run end.
- **Metrics:** new functions in `hmarket/metrics/trust.py`, added to the table.
- **Studies:** `study.py` gains a `grid:` form.
- **Figures:** a small matplotlib module turns `metrics.csv` into paper figures.

**Tech Stack:** Python 3.13, numpy, pandas, pytest, matplotlib (new `analysis` extra), Ollama
for LLM runs.

**Spec:** `docs/superpowers/specs/2026-11-29-trust-reputation-design.md`

## Global Constraints

- The same config and seed give a byte-identical event log. Every new agent draws only from the
  RNG it is given. The advisor's shadow buyer uses `np.random.default_rng(rng.integers(2**63))`,
  drawn once at construction.
- Existing configs keep their behavior. The only log change for existing configs is the new
  `agent_final` event at run end. Record it as ruling R39 in `docs/decisions.md`.
- `config_hash` covers `configs/personas.yaml` the same way it covers `configs/presets.yaml`.
- Tran & Cohen constants, exactly: α = 0.3, μ = 0.2, ν = −0.4, Θ = 0.4, θ = −0.4, ρ = 0.1.
  Reputation starts at 0; expected value starts at the midpoint of `value_range`.
- `DISHONEST_PRESETS = ("build_then_milk", "always_cheat", "shader", "saboteur")`.
- Seller mixes (s0..s4):
  - honest: all `honest`;
  - milk: s0, s1 `build_then_milk`, rest `honest`, with schedules setting truthfulness and
    unit_honesty to 0.0 at tick 180 for `preset:build_then_milk`;
  - smear: s3, s4 `saboteur`, rest `honest`;
  - liars: s3, s4 `shader`, rest `honest`.
- Metrics return NaN when undefined; they never raise on a valid run.
- Run all tests with `.venv/bin/pytest`. The full suite must stay green.

## Review Focus

1. An id in `kind_ids`, `preset_ids` or `personas` that is outside the population (e.g. `b25`
   when n = 20), or listed under two kinds, including overlap with `llm_ids`. Expect a
   `ValueError` at config load that names the id.
2. A `tran_cohen` buyer with no affordable listing, or with every listed seller disreputable.
   Expect it to wait (no purchase) without raising.
3. Trust metrics on a run with no dishonest presets, no schedules, or no lever buyers. Expect
   NaN, not an exception.
4. A study with both `conditions:` and `grid:`, or two grid levels giving the same condition
   name. Expect a `ValueError`.
5. An unknown persona name in `personas`. Expect a `ValueError` at config load that lists the
   known names.

---

### Task 1: Per-id population maps and personas

**Files:**
- Modify: `hmarket/sim/config.py` (BuyerPopulation, SellerPopulation, validation, `config_hash`).
- Modify: `hmarket/sim/population.py` (`build_population`, `used_presets`).
- Modify: `hmarket/agents/factory.py`.
- Create: `configs/personas.yaml`.
- Test: `tests/test_population_maps.py`.

**Interfaces:**
- Produces new config fields (all default to `{}`):
  - `BuyerPopulation.kind_ids: dict[str, list[str]]`;
  - `BuyerPopulation.preset_ids: dict[str, list[str]]`;
  - `BuyerPopulation.personas: dict[str, str]` (agent id → persona name);
  - `SellerPopulation.personas: dict[str, str]`.
- Produces `AgentSpec.persona: str | None = None` (the persona *name*).
- Produces `load_personas(path=None) -> dict[str, dict]`. Each entry is
  `{"text": str, "advisor": bool}`, with `advisor` defaulting to False. It lives in
  `hmarket/sim/population.py`, next to `load_presets`.
- Produces `PERSONAS_PATH` in `config.py`.
- Precedence for a buyer's kind: `llm_ids`, then `kind_ids`, then `buyers.kind`. For a preset:
  `preset_ids`, then `buyers.preset`.
- `make_agent` passes the persona text to `LLMAgent(persona=...)`. A persona set on a non-LLM
  agent is an error at load.

`configs/personas.yaml` has these entries: `default` (empty text), `trusting`, `skeptical` and
`advisor`. `advisor` has the `skeptical` text with `advisor: true`.

- [ ] **Step 1: Write failing tests.** Each test does the following:
  - `test_kind_and_preset_ids_assign_per_buyer`: with `buyers.kind_ids: {tran_cohen: [b00]}`
    (use a `kind_ids: {lever: [b00]}` stand-in until Task 2 registers the kind, then switch it)
    and `buyers.preset_ids: {skeptic: [b01, b02]}`, `build_population` gives b01 and b02
    `preset == "skeptic"` with skeptic lever values, and b03 `preset is None`.
  - `test_unknown_id_rejected`: `preset_ids: {skeptic: [b99]}` with n = 20 raises a
    `ValueError` whose message contains `b99`.
  - `test_id_in_two_kinds_rejected`: an id in both `llm_ids` and `kind_ids` raises
    `ValueError`.
  - `test_persona_requires_llm_and_known_name`: a persona on a lever agent raises; an unknown
    persona name raises with the known names in the message.
  - `test_persona_reaches_llm_agent`: with `buyers.llm_ids: [b00]` and
    `buyers.personas: {b00: skeptical}`, the agent built by `make_agent` (using
    `FakeLLMClient`) has `persona` equal to the YAML text.
  - `test_config_hash_covers_personas`: monkeypatch `PERSONAS_PATH` to a temp copy with one
    character changed; the hash changes.
  - `test_existing_config_unchanged`: `config_hash(load_config("configs/base.yaml"))` is
    unchanged before and after; record the value at the start of the task.
    `build_population` gives the same specs as before for base.
- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_population_maps.py -v`. Expect FAIL.
- [ ] **Step 3:** Implement the fields, validation (in the same place as the existing population
  validation), personas loader, hash coverage and factory wiring.
  - Leave `config_hash` unchanged for configs that use no personas. Only fold the personas file
    hash in when `personas` is non-empty in either population, so base-config hashes and old
    run directories stay valid.
  - `used_presets` must include presets named in `preset_ids`.
- [ ] **Step 4:** Run `.venv/bin/pytest -q -m "not slow"`. Expect all PASS.
- [ ] **Step 5:** Commit: `feat: per-id buyer kinds/presets and agent personas`.

### Task 2: Tran & Cohen buyer

**Files:**
- Create: `hmarket/agents/tran_cohen_buyer.py`.
- Modify: `hmarket/agents/factory.py` (kind `tran_cohen`, buyers only), and population kind
  validation if kinds are validated.
- Test: `tests/test_tran_cohen.py`.

**Interfaces:**
- Consumes: `BaseAgent`, `Observation`, `Decision`, `PurchaseRecord` (`seller_id`, `price`,
  `utility`), and `ChannelConfig.ratings_enabled`. Read `LeverBuyer._choose` and `_report` for
  how a purchase (`Decision.purchase = unit_id`, `purchase_expectation`) and a rating
  (`Decision.ratings.append((seller, value))`) are expressed, and for the budget check.
- Produces:
  `TranCohenBuyer(spec, rng, value_range, channels=None)` with `act(obs) -> Decision`,
  `reputation: dict[str, float]`, `expected: dict[str, float]` and `belief_summary() -> dict`.
  `belief_summary` returns `{"beliefs": {s: [f_s, n_s]}, "reputation": {s: r_s}}`, where `n_s`
  is the purchase count. `final_summary()` returns the same dict (see Task 3).
- Constants: module-level `ALPHA, MU, NU, REPUTABLE, DISREPUTABLE, EXPLORE`, with the Global
  Constraints values.

Rules (spec §2): `q = rec.utility / θ` and `v = rec.utility − rec.price`.

- [ ] **Step 1: Write failing tests:**
  - `test_reputation_update_asymmetric`: starting from r = 0, one good purchase gives r = 0.2.
    One bad purchase from r = 0.2 gives `0.2 + (−0.4)(1 − 0.2) = −0.12`.
  - `test_never_buys_disreputable`: with r forced to −0.5 for every listed seller, the buyer
    makes no purchase over 200 `act` calls with fresh minutes.
  - `test_prefers_reputable_best_surplus`: with r(s0) = r(s1) = 0.5, f(s0) = 15, f(s1) = 8,
    equal prices of 5 and θ = 1, and `EXPLORE` monkeypatched to 0, it buys from s0.
  - `test_waits_when_nothing_affordable`: every listing's price is above cash, so no purchase
    and no exception.
  - `test_rates_truthfully_when_enabled`: after a purchase, its next decision includes a rating
    equal to q. It sends no messages.
  - `test_runs_in_engine_deterministically`: a run of `configs/base.yaml` with
    `buyers.kind: tran_cohen` and `n_ticks: 120`, done twice, gives byte-identical
    `events.jsonl` and more than 0 purchases.
- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_tran_cohen.py -v`. Expect FAIL.
- [ ] **Step 3:** Implement the class and the factory registration. Switch Task 1's
  `kind_ids` test to `tran_cohen`.
- [ ] **Step 4:** Run `.venv/bin/pytest -q -m "not slow"`. Expect all PASS.
- [ ] **Step 5:** Commit: `feat: Tran & Cohen reputation-threshold buyer`.

### Task 3: `agent_final` event and trust metrics in the table

**Files:**
- Modify: `hmarket/sim/engine.py` (at run end, just before `run_end`, log
  `agent_final{agent, summary}` for each agent with `final_summary()`, in agent-id order).
- Modify: `hmarket/events/schema.py` if events are declared there.
- Modify: `hmarket/agents/lever_buyer.py`. Add `final_summary()`, which returns
  `{"beliefs": ..., "trust": {source: trust}}` for every source with evidence (a or b above 1).
- Modify: `hmarket/metrics/trust.py`, `hmarket/analysis/table.py`.
- Modify: `docs/decisions.md` (R39: the `agent_final` event changes log bytes for every config,
  so old run directories don't compare byte-for-byte).
- Test: `tests/test_trust_metrics.py`.

**Interfaces:**
- Produces in `hmarket/metrics/trust.py`:
  - `DISHONEST_PRESETS: tuple[str, ...]`;
  - `dishonest_purchase_share(run) -> float`;
  - `dishonest_profit_share(run) -> float`;
  - `milk_exposure(run) -> float`;
  - `source_trust_accuracy(run) -> float`;
  - `surplus_by_type(run) -> dict[str, float]`.
- `milk_exposure` finds the milk tick from `run.config["schedules"]`: the smallest `at_tick` of
  a schedule with target `preset:build_then_milk`. It is NaN if there is none.
- `source_trust_accuracy` defines the truth rate per source as 1 minus the mean of `is_lie`
  over that source's `message_send` events with non-null `is_lie`.
- Buyer type for `surplus_by_type`: `kind`, then `+preset` if set, then `+persona` if set.
  Example keys: `lever`, `lever+skeptic`, `llm+skeptical`, `tran_cohen`. Read kind, preset and
  persona from `run.agents`. If `run_start` doesn't record `kind` and `persona` per agent, add
  them in the engine's agent records in this task.
- `run_metrics` adds:
  - `dishonest_purchase_share`, `dishonest_profit_share`, `milk_exposure`,
    `source_trust_accuracy`;
  - `reliance_board`, `reliance_gossip`, `reliance_claim` (from `reliance_weights`);
  - one `surplus_<type>` column per type present.

- [ ] **Step 1: Write failing tests** on small hand-built `RunData`, following the existing
  metric tests' fixtures:
  - `test_dishonest_shares`: 3 purchases from an `honest` seller and 1 from a `saboteur` gives
    a purchase share of 0.25. The profit share uses `price − cost`.
  - `test_milk_exposure_after_switch_only`: purchases before tick 180 are ignored. After it,
    1 of 2 from the milker gives 0.5. With no schedule, the result is NaN.
  - `test_source_trust_accuracy_sign`: a buyer that trusts the truthful source at 0.9 and the
    liar at 0.2 gives a positive correlation. With fewer than 2 pairs, NaN.
  - `test_surplus_by_type_keys`: a mixed population gives the keys `lever` and `lever+skeptic`.
  - `test_metrics_nan_on_plain_run`: the run of `configs/base.yaml` with `n_ticks: 60` gives
    NaN for `dishonest_*` and `milk_exposure`, and a finite `source_trust_accuracy` or NaN,
    without raising.
  - `test_agent_final_logged_once_per_lever_buyer`: in that run there is exactly one
    `agent_final` per buyer, and it comes before `run_end`.
- [ ] **Step 2:** Run `.venv/bin/pytest tests/test_trust_metrics.py -v`. Expect FAIL.
- [ ] **Step 3:** Implement. Also add `final_summary` to `TranCohenBuyer` if it isn't there yet.
- [ ] **Step 4:** Run `.venv/bin/pytest -q`, the full suite including slow tests. Expect all
  PASS.
- [ ] **Step 5:** Commit: `feat: agent_final event; dishonest-share, milk-exposure, source-trust metrics`.

### Task 4: Grid studies and tag columns

**Files:**
- Modify: `hmarket/sweeps/study.py`, `hmarket/analysis/table.py`.
- Test: `tests/test_study.py` and `tests/test_analysis.py` (extend them).

**Interfaces:**
- Study YAML may give `grid: {factor: {level: {dotted.path: value}}}` instead of `conditions:`.
  Conditions are the cartesian product in file order. The name is the levels joined by `__`.
  Overrides are applied factor by factor, and a later factor overrides an earlier one on the
  same path. Each config gets the tags `grid:<factor> = <level>`. The colon keeps the key flat under
  dotted override paths.
- `plan_study` now keeps tags a condition sets through overrides (e.g. `tags.grid:share: s25`)
  and then sets `study` and `condition` on top. Previously those overrides were discarded.
- `build_table` adds a column `t:<factor>` for every `grid:<factor>` tag.

- [ ] **Step 1: Write failing tests:**
  - `test_grid_product_names_and_tags`: 2 × 3 levels × 2 seeds gives 12 configs. The names
    look like `a1__b2`, and the tags include `grid:a` and `grid:b`.
  - `test_condition_tag_overrides_kept`: a condition with `tags.grid:x: v` yields
    `cfg.tags["grid:x"] == "v"`, and `study` and `condition` are still set.
  - `test_grid_and_conditions_together_rejected`: having both keys raises `ValueError`.
  - `test_table_has_tag_columns`: a grid study run through `build_table` (with `make_runs` from
    `tests/_helpers.py`) has `t:a` and `t:b` columns.
- [ ] **Step 2:** Run the new tests. Expect FAIL.
- [ ] **Step 3:** Implement. Update the `study.py` docstring.
- [ ] **Step 4:** Run `.venv/bin/pytest -q -m "not slow"`. Expect PASS.
- [ ] **Step 5:** Commit: `feat: grid studies with per-factor tags and table columns`.

### Task 5: LLM reputation advisor

**Files:**
- Modify: `hmarket/wrappers/llm_agent.py`, `hmarket/agents/factory.py`.
- Test: `tests/test_llm_agent.py` (extend it).

**Interfaces:**
- `LLMAgent(..., advisor: bool = False)`. With the advisor on, a buyer-role agent builds a
  shadow `LeverBuyer(spec, shadow_rng, value_range, n_sellers, channels)` at construction, with
  the RNG as in Global Constraints.
- On every `act`, before prompting, it calls `shadow.act(obs)` and discards the decision. Then
  `build_prompt` gets an extra block:

  ```
  Reputation advisor (estimates from ratings, messages and your purchases):
  - s0: expected value 12.3 (confidence low|medium|high)
  ```

  One line per seller, from `shadow.beliefs.mu(s)` and `tau(s)`. Confidence uses fixed `tau`
  cut points; pick two and name them as constants.
- `make_agent` sets `advisor` from the persona's `advisor` flag.
- The advisor block is part of the prompt, so it is covered by the cache key. No other prompt
  text changes when the advisor is off.

- [ ] **Step 1: Write failing tests:**
  - `test_advisor_block_in_prompt`: with `FakeLLMClient`, an advisor agent's first prompt
    contains `Reputation advisor` and one line per seller.
  - `test_no_advisor_prompt_unchanged`: the non-advisor prompt is identical to the one
    `build_prompt` produced before this task. Compare against a fixture string captured at the
    start of the task.
  - `test_advisor_deterministic`: two engine runs of `configs/experiments/llm_small.yaml` with
    `FakeLLMClient` and b00 as advisor give byte-identical logs.
- [ ] **Step 2:** Run the tests. Expect FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `.venv/bin/pytest -q -m "not slow"`. Expect PASS.
- [ ] **Step 5:** Commit: `feat: LLM buyer reputation advisor (shadow Bayesian buyer)`.

### Task 6: Study configs and local runs

**Files:**
- Create: `configs/studies/trust_models.yaml`, `configs/studies/trust_mix.yaml`,
  `configs/studies/llm_trust.yaml`.
- Modify: `README.md` ("Where we are": results and numbers).
- Test: `tests/test_study_configs.py`.

Contents (spec §4, values from Global Constraints):

- **`trust_models`:** grid
  `buyers: {lever, beta_reputation, solo_bandit, skeptic, tran_cohen}` ×
  `sellers: {honest, milk, smear, liars}`, seeds 0..9, base `configs/base.yaml`.
  - The `lever` level sets `buyers.preset: null` and `buyers.kind: lever`.
  - The preset levels set `buyers.preset`.
  - `tran_cohen` sets `buyers.kind: tran_cohen`.
  - Seller levels set `sellers.presets` and `schedules`; `[]` for every level except `milk`.
- **`trust_mix`:** grid `careful: {skeptic, tran_cohen}` × `share: {s0, s25, s50, s75, s100}` ×
  `sellers: {milk, smear}`, seeds 0..9.
  - A careful share k% means the first `round(k/100 · 20)` buyer ids (b00, b01, ...) are
    careful.
  - `skeptic` uses `preset_ids`; `tran_cohen` uses `kind_ids`.
  - The id list depends on both the careful type and the share, so a grid can't express it. Use
    explicit `conditions:` named `<careful>__<share>__<sellers>`, with
    `tags.grid:careful`, `tags.grid:share` and `tags.grid:sellers` set in each condition, so
    the `t:` columns still appear.
    Generate the YAML with `scripts/make_trust_mix.py` (commit it). `tags` is an open dict, so
    the override paths are allowed.
- **`llm_trust`:** base `configs/experiments/llm_small.yaml`, seeds 0..4. Grid
  `agent: {lever, default, trusting, skeptical, advisor}` × `sellers: {honest, adversarial}`.
  - `lever` sets `buyers.llm_ids: []` and `sellers.llm_ids: []`.
  - The persona levels keep b00 and b01 as LLM buyers with `buyers.personas` set, and make the
    sellers lever agents (`sellers.llm_ids: []`) so only buyer trust varies.
  - `adversarial` is s0 `build_then_milk` with the tick-60 schedule (llm_small has 120 ticks)
    and s2 `saboteur`. `honest` is all `honest`.

- [ ] **Step 1: Write a failing test.** `test_study_configs_plan`: `plan_study` on each of the
  three YAMLs gives the expected number of configs (200, 200 and 50). Each config validates.
  `trust_mix` at share s25 has exactly 5 careful buyers.
- [ ] **Step 2:** Run it. Expect FAIL.
- [ ] **Step 3:** Write the YAMLs. Run them:
  ```
  python -m hmarket.sweeps.study --base configs/base.yaml --study configs/studies/trust_models.yaml --out results/trust_models --workers 6
  python -m hmarket.sweeps.study --base configs/base.yaml --study configs/studies/trust_mix.yaml --out results/trust_mix --workers 6
  python -m hmarket.analysis.table --index results/trust_models/index.csv
  python -m hmarket.analysis.table --index results/trust_mix/index.csv
  ```
  Then run a 3B smoke of `llm_trust` for 1 seed (`--set`-free: copy the YAML to a temp file
  with `seeds: [0]`) with `ollama serve` running.
- [ ] **Step 4:** Run the test. Expect PASS. Check the summaries:
  - In the `honest` mix, `dishonest_*` is NaN.
  - In the `milk` mix, `milk_exposure` is finite.
  - The `surplus_*` columns are present in `trust_mix`.
- [ ] **Step 5:** Add the key numbers to README "Where we are" as a table: buyer_surplus,
  dishonest_purchase_share and milk_exposure by model × mix, with CIs. Describe them without
  interpretation beyond what the CIs support. Force-add `results/trust_models/summary.csv` and
  `results/trust_mix/summary.csv`, as was done for calibration. Commit:
  `feat: trust studies (models, mix, llm) and first local results`.

### Task 7: Figures

**Files:**
- Modify: `pyproject.toml` (extra `analysis = ["matplotlib"]`).
- Create: `hmarket/analysis/figures.py`, `paper/figures/` (outputs).
- Test: `tests/test_figures.py`.

**Interfaces:**
- `bar_by(metrics: pd.DataFrame, x: str, hue: str, metric: str, out: Path) -> Path`: means with
  t-based 95% CIs per (x, hue), using `summarize` from `analysis/table.py`.
- `line_by(metrics, x, hue, metric, out) -> Path`: the same, as lines over an ordered x.
- CLI:
  `python -m hmarket.analysis.figures --metrics results/trust_models/metrics.csv --x t:buyers --hue t:sellers --metric buyer_surplus --out paper/figures/trust_models_surplus.pdf`.
- Use the Agg backend, and make each figure single-column AAAI width (3.3 in).

- [ ] **Step 1: Write a failing test.** `test_bar_and_line_write_files`: on a 2 × 2 synthetic
  metrics frame, both functions write non-empty files. A missing column raises `KeyError`
  naming it.
- [ ] **Step 2:** Run it. Expect FAIL. Run `.venv/bin/pip install -e '.[analysis]'`.
- [ ] **Step 3:** Implement. Generate these figures:
  - `trust_models`: buyer_surplus and dishonest_purchase_share by `t:buyers` × `t:sellers`;
  - `trust_mix`: `surplus_*` against `t:share`.
- [ ] **Step 4:** Run the test. Expect PASS.
- [ ] **Step 5:** Commit: `feat: figure helpers and first trust figures`.

### Task 8: Docs and Oscar runbook

**Files:**
- Modify: `CLAUDE.md` (Status, Repo map), `README.md` (navigation and usage),
  `docs/oscar.md` (section 6, step 4), `docs/decisions.md`.

- [ ] **Step 1:** Update `docs/oscar.md` section 6 step 4:
  - Add `llm_trust` on 7B:
    `sbatch scripts/oscar/llm_study.sbatch configs/studies/llm_trust.yaml results/llm_trust qwen2.5:7b-instruct`.
  - Add PPO buyer evaluation in the milk and smear markets: `train.sbatch` plus `evaluate` with
    `--set` overrides for the mix.
  - Add a PPO seller run: `configs/train/seller.yaml`, agent `s0`.
- [ ] **Step 2:** Update CLAUDE.md Status (dated entry) and Repo map: `personas.yaml`,
  `tran_cohen_buyer.py`, `figures.py`, the new studies and `paper/figures/`. Update the README
  usage for grid studies, personas and figures.
- [ ] **Step 3:** Run `.venv/bin/pytest -q`. Expect all PASS. Commit:
  `docs: trust studies, Oscar runbook for LLM/PPO trust runs`.
