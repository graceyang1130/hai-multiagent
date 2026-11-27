# Experiment Readiness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the default market informative, then add run-length randomization, compressed
logs, recalibration, a study runner with configs, an analysis table, and SB3-based
BC/PPO/evaluation for learned agents.

**Architecture:**
- Small changes to the existing engine, seller, config and IO (Tasks 1–3), then recalibration
  plus an acceptance test (Task 4).
- New packages: `hmarket/analysis/` (table) and `hmarket/train/` (action table, single-agent
  env, BC, PPO, policy agent, evaluation), plus `hmarket/sweeps/study.py`.
- Training code depends on an optional `[train]` extra (torch, stable-baselines3). The core
  install doesn't need it.

**Tech Stack:** Python 3.13 (.venv), numpy, pandas, gymnasium 1.4, pettingzoo 1.27, torch +
stable-baselines3 (new optional extra), pytest.

**Spec:** `docs/superpowers/specs/2026-11-27-experiment-readiness-design.md` (approved). It
builds on `docs/superpowers/specs/2026-11-25-market-simulator-design.md`. Build rulings so far
are in `docs/decisions.md` (R1–R30).

## Global Constraints

- **Determinism.** The same config + seed gives a byte-identical event log, plain or gzipped.
  When `n_ticks_range` is null, the run-length draw changes nothing about existing streams.
- **Information.** Agents never see the clock, the run length, labels, benchmarks or other
  agents' unit values. Learned agents see only what `encode_observation` gives.
- **Robustness.** Bad or non-finite actions are clipped or treated as "none" and never crash a
  run (R9/R25/R27 still hold).
- **Dependencies.** No new core dependencies. `torch` and `stable-baselines3` live only in the
  `train` extra. Tests that need them use `pytest.importorskip("stable_baselines3")`.
- **Foundational docs.** Never delete, move or rewrite `CLAUDE.md`, the two PDFs or `lit/`.
  CLAUDE.md is edited only to keep Status, Repo map and decisions current.
- **Test meaning.** Any existing test assertion that changes because the defaults changed is
  recorded as a ruling in `docs/decisions.md` (R31 onward): old expectation → new, and why.
- **Values the spec pins:**
  - Facetious prob/scale, seller `gossip_rate` and `sabotage_rate` default to Beta(1, 9).
  - stock 6 and restock 4.
  - `money_risk_aversion` 0.0.
  - LLM model `qwen2.5:3b-instruct`.
  - Training configs set `n_ticks_range: [300, 420]`.
  - Bins:
    - buyer `gossip_value` 11 (linspace lo..hi);
    - buyer `rate` 12 (none + 11);
    - seller `price_mult` {0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0};
    - seller `claim_inflation` {0..8}.
  - Acceptance criterion: sell-through < 0.95; buyer surplus on > off; s0+s1 trade share
    on > off (5 seeds).
  - Calibration band [0.8, 1.25].
- **Commits.** End commit messages with `Co-Authored-By: <the model that wrote them>` (R5).
  Work on branch `grace` and never push.

## Review Focus

1. **`n_ticks_range` with `end_warning_minutes` or schedules.** Validation must use the lower
   bound, so a warning or schedule can never fall outside a short draw. Test in Task 2.
2. **A run directory with both `events.jsonl` and `events.jsonl.gz`.** Readers must raise
   rather than pick one silently, and a missing log gives a clear FileNotFoundError. Test in
   Task 3.
3. **A saved model used with a config whose observation size or action table differs.**
   `PolicyAgent` must raise ValueError at construction, not mis-act. Test in Task 10.
4. **`SingleAgentEnv` when the controlled agent never wakes before the run ends.** There must
   be no infinite loop and no lost reward: reset retries with a new seed, at most 10 times,
   then raises. Test in Task 7.
5. **The analysis table on runs with no messages, no ratings, or LLM usage files.** Metrics
   come out NaN, never an exception. Test in Task 6.

---

### Task 1: Market defaults (cost floor, message caps, lever defaults, supply, money, model)

**Files:**
- Modify: `hmarket/agents/lever_seller.py`
- Modify: `hmarket/sim/config.py`
- Modify: `configs/base.yaml`
- Modify: `docs/llm-setup.md`
- Modify: any test whose expectation depended on the old defaults
- Test: `tests/test_lever_seller.py`, `tests/test_config.py`

**Interfaces:**
- Produces:
  - `config.DEFAULT_SELLER_LEVERS: dict[str, LeverDist]`, with keys `facetious_prob`,
    `facetious_scale`, `gossip_rate` and `sabotage_rate`, each `LeverDist("beta", 1.0, 9.0)`.
  - `SellerPopulation.levers` default is a deep copy of it.
  - `EconomyConfig`: `stock=6`, `restock_per_minute=4`, `money_risk_aversion=0.0`.
  - `LLMConfig.model = "qwen2.5:3b-instruct"`.

- [ ] **Step 1: Write the failing tests** in `tests/test_lever_seller.py`:
  - `test_price_never_below_cost_without_facetious`: a seller with `facetious_prob=0`,
    `log_m = math.log(0.25)` and a unit with value 1 at cost 5 → `_price(1.0, r_hat, 5.0) >= 5.0`.
  - `test_facetious_move_may_go_below_cost`: with `facetious_prob=1`, `facetious_up_bias=0`
    and `facetious_scale=1`, over 50 draws at least one price < cost. Facetious moves are
    allowed below cost.
  - `test_at_most_one_ad_per_minute`: a seller with `gossip_rate=1`, woken 12 times within
    one minute (only the first obs has `new_minute=True`) → exactly one `MsgKind.ad` across
    the 12 decisions. On the next `new_minute=True` obs it can send again.
  - `test_at_most_one_rival_claim_per_minute`: the same with `sabotage_rate=1` and rival
    claims.
  - `test_counter_gossip_counts_toward_caps`: after an ad this minute, a "defend" reply is not
    sent in the same minute.

  In `tests/test_config.py`:
  - `test_new_defaults`:
    - `SimConfig().economy.stock == 6`;
    - `restock_per_minute == 4`;
    - `money_risk_aversion == 0.0`;
    - `SimConfig().sellers.levers["sabotage_rate"] == LeverDist("beta", 1.0, 9.0)`, and the
      same for the other three keys;
    - `SimConfig().llm.model == "qwen2.5:3b-instruct"`.
  - `test_yaml_lever_override_keeps_other_defaults`: a YAML setting only
    `sellers.levers.sabotage_rate` (fixed 0.5) keeps the Beta(1, 9) `facetious_prob` default.
  - `test_default_lever_dicts_not_shared`: mutating one `SimConfig().sellers.levers` doesn't
    change another's.

- [ ] **Step 2: Run them to verify they fail**

  Run: `.venv/bin/pytest tests/test_lever_seller.py tests/test_config.py -q`
  Expected: the new tests FAIL.

- [ ] **Step 3: Implement**
  - `_price`: `p = max(c, p * math.exp(self.log_m))` before the facetious move. The final
    clamp stays.
  - Caps:
    - per-minute flags `self._ad_sent` and `self._rival_sent`, reset when `obs.new_minute` is
      True (at the start of `act`, before planning);
    - check the cap **before** the Bernoulli draw, so a capped plan makes no draw and logs no
      probability;
    - "ad" and "defend" share the ad cap, and "rival_claim" and "retaliate" share the rival cap;
    - listing claims stay uncapped.
  - Config defaults as listed in Interfaces. Update `configs/base.yaml` to mirror them
    (`sellers.levers` lists the four Beta(1, 9) entries). Update its header comment: the
    defaults changed 2026-11-27, and calibration is pending (Task 4).
  - `docs/llm-setup.md`: the 3B model is the installed laptop default, and 7B is on Oscar.

- [ ] **Step 4: Run the full suite and fix fallout**

  Run: `.venv/bin/pytest -q`
  - Fix each test broken by the new defaults by updating its expectation, or by pinning the
    old values in that test's own config when the test is about something else.
  - Record each changed expectation in `docs/decisions.md` as R31, R32, … (old → new, why).
  - Expected: all pass (live LLM skipped).

- [ ] **Step 5: Commit** — `feat: cost floor, per-minute ad/sabotage caps, informative market defaults`

---

### Task 2: Run-length randomization

**Files:**
- Modify: `hmarket/sim/config.py`, `hmarket/sim/engine.py`, `hmarket/metrics/load.py`
- Modify: `hmarket/benchmarks/upper_bound.py`, `hmarket/sweeps/calibrate.py`,
  `hmarket/sweeps/run.py`
- Test: `tests/test_config.py`, `tests/test_engine_core.py`, `tests/test_metrics.py`

**Interfaces:**
- Produces:
  - `SimConfig.n_ticks_range: tuple[int, int] | None = None` (YAML list, hashed with the
    config).
  - `config.run_length(cfg: SimConfig) -> int`:
    - returns `cfg.n_ticks` when the range is None;
    - otherwise `minutes * ticks_per_minute`, with minutes drawn uniformly over integers in
      `[lo//tpm, hi//tpm]` by
      `np.random.default_rng(np.random.SeedSequence([cfg.seed, RUN_LENGTH_KEY]))`, where
      `RUN_LENGTH_KEY = 7919`.
  - `Engine.n_ticks: int` (realized, set in `reset`).
  - `run_start` gains `n_ticks`.
  - `RunData.n_ticks -> int`: from `run_start`'s `n_ticks`, falling back to `config["n_ticks"]`.

- [ ] **Step 1: Write the failing tests:**
  - `test_run_length_none_is_n_ticks`.
  - `test_run_length_deterministic_and_in_range`:
    - 50 seeds with range [300, 420] give values in the range and multiples of 12;
    - the same seed gives the same value;
    - more than one distinct value across the seeds.
  - `test_range_validation`. Each raises ValueError:
    - lo not a multiple of tpm;
    - lo > hi;
    - lo ≤ 0;
    - a schedule `at_tick` ≥ lo;
    - `end_warning_minutes` ≥ lo minutes.
  - `test_engine_uses_realized_length`:
    - a config with range [24, 48] and tpm 12 runs exactly `run_length(cfg)` ticks;
    - `run_start["n_ticks"]` equals it;
    - the end warning fires at `n_ticks − warning·tpm`.
  - `test_null_range_log_unchanged`: with the range null, the event log of a short run equals
    the log produced with the field absent. Compare against a log written before the change
    (generate it in the test from a config dict without the key), or assert that
    `run_length` doesn't touch the engine's streams.
  - `test_rundata_n_ticks` (metrics).
  - `test_sweep_rejects_n_ticks_range_factor` (sweeps).

- [ ] **Step 2: Run them to verify they fail**

  Run: `.venv/bin/pytest tests/test_config.py tests/test_engine_core.py tests/test_metrics.py tests/test_sweeps.py -q`

- [ ] **Step 3: Implement**
  - Validation in `SimConfig.__post_init__`: schedules and the end warning are checked
    against `lo` when the range is set.
  - The engine uses `self.n_ticks` for the end warning and the done check.
  - `upper_bound.from_run` and `calibrate.run_stats` use `run.n_ticks`.
  - `plan_sweep` raises `ValueError("n_ticks_range cannot be a sweep factor; set it in the base config")`.

- [ ] **Step 4: Run the full suite** — `.venv/bin/pytest -q`, all pass.

- [ ] **Step 5: Commit** — `feat: optional per-run random run length (n_ticks_range)`

---

### Task 3: Compressed event logs

**Files:**
- Modify: `hmarket/events/writer.py`, `hmarket/run.py`, `hmarket/metrics/load.py`
- Modify: `hmarket/data/dataset.py`, `hmarket/sweeps/run.py`, `hmarket/sweeps/calibrate.py`
- Test: `tests/test_events.py`, `tests/test_validation.py`, `tests/test_sweeps.py`

**Interfaces:**
- Produces:
  - `EventWriter(path)`: gzip when `path` ends in `.gz`, via
    `gzip.GzipFile(filename="", mode="wb", fileobj=..., mtime=0)` with UTF-8 text and `\n`.
  - `read_events(path)` reads either format.
  - `events_path(run_dir) -> Path` (in `writer.py`):
    - returns `events.jsonl.gz` or `events.jsonl`;
    - raises `FileNotFoundError` if neither exists;
    - raises `ValueError` if both do.
  - `run_simulation(..., compress: bool = False)`.
  - `hmarket.run` CLI `--gzip`.
  - `run_configs(cfgs, out, workers=1, overwrite=False, compress=True)`.
  - Sweeps CLI `--no-gzip`.
  - `calibrate` runs compressed.
  - `load_run` and `load_transitions` use `events_path`.

- [ ] **Step 1: Write the failing tests:**
  - `test_gzip_byte_identical`: the same config and seed twice with `compress=True` give
    identical `.gz` bytes.
  - `test_gzip_roundtrip_matches_plain`: `load_run` on compressed and plain runs of the same
    config gives equal event lists.
  - `test_events_path_errors`: both files present → ValueError; neither → FileNotFoundError.
  - `test_sweep_writes_gz_by_default`.
  - `test_dataset_reads_gz`.

- [ ] **Step 2: Run them to verify they fail.**

- [ ] **Step 3: Implement.** Update the `hmarket/run.py` module docstring to list
  `events.jsonl[.gz]`.

- [ ] **Step 4: Run the full suite** — all pass.

- [ ] **Step 5: Commit** — `feat: gzip event logs (deterministic), default for sweeps`

---

### Task 4: Recalibration and the acceptance test

**Files:**
- Modify: `hmarket/sweeps/calibrate.py` (add `--overwrite`)
- Modify: `tests/test_validation.py`
- Modify: `configs/base.yaml` and `hmarket/sim/config.py`, only if calibration changes
  `cost_ratio`
- Modify: `results/calibration/summary.json` (force-add)
- Modify: `CLAUDE.md` (the Status calibration line)

**Interfaces:**
- Consumes: Tasks 1–3, `run.n_ticks`, and compressed sweeps.

- [ ] **Step 1: Write the slow acceptance test**
  `tests/test_validation.py::test_default_market_reputation_matters` (`@pytest.mark.slow`).
  - **Runs:** seeds 0–4, at defaults ("on") and with `channels.ratings_enabled`,
    `gossip_enabled` and `complaints_enabled` false ("off").
  - **Metrics per run:**
    - sell-through = purchases / units in `restock` events;
    - buyer surplus = Σ over purchases of θ_buyer·value − price;
    - top share = purchases from s0 or s1 / all purchases.
  - **Assertions:**
    - mean sell-through(on) < 0.95;
    - mean buyer surplus(on) > mean buyer surplus(off);
    - mean top share(on) > mean top share(off).

- [ ] **Step 2: Run it**

  Run: `.venv/bin/pytest tests/test_validation.py::test_default_market_reputation_matters -q`
  Expected: PASS. **If it fails, do not retune any default.** Stop and report the three
  measured means (status BLOCKED) so the team can decide (spec §10.6).

- [ ] **Step 3: Add `--overwrite` to `calibrate`** and a test that a rerun into the same
  `--out` works with it.

- [ ] **Step 4: Rerun calibration**
  - Delete the stale `results/calibration/runs/`. These are generated pre-fix-wave outputs
    and git-ignored; keep `summary.json` until it's overwritten.
  - Run: `.venv/bin/python -m hmarket.sweeps.calibrate --out results/calibration --overwrite --workers 6`.
  - Pick the cost ratio:
    - If the point (cost_ratio 0.5, markup 0.5) has a ratio in [0.8, 1.25], the defaults stay.
    - Otherwise choose, at markup 0.5, the cost_ratio whose ratio is closest to 1 in log
      ratio, and set it in `EconomyConfig` and `base.yaml`. The markup default distribution
      stays Beta(2, 2).
  - Record the choice in `docs/decisions.md`.

- [ ] **Step 5: Update** the `configs/base.yaml` header comment and the CLAUDE.md Status
  calibration line with the new ratio, sell-through and buyer end cash. Then run
  `git add -f results/calibration/summary.json`.

- [ ] **Step 6: Run the full suite including slow** — `.venv/bin/pytest -q`, all pass.

- [ ] **Step 7: Commit** — `feat: recalibrate on informative defaults; reputation acceptance test`

---

### Task 5: Study runner and study configs

**Files:**
- Create: `hmarket/sweeps/study.py`
- Create: `configs/studies/ablation.yaml`, `configs/studies/llm_small.yaml`
- Create: `configs/experiments/llm_small.yaml`
- Create: `configs/sweeps/diffusion.yaml`, `configs/sweeps/facetious.yaml`,
  `configs/sweeps/adversarial.yaml`
- Create: `configs/train/buyer.yaml`, `configs/train/seller.yaml`
- Test: `tests/test_study.py`, and a live test in `tests/test_llm_agent.py` (marked `llm`)

**Interfaces:**
- Consumes: `run_configs`, `write_index` (`hmarket/sweeps/run.py`), `_set_dotted`,
  `dump_config`, `config_from_dict`, `load_config`.
- Produces:
  - `plan_study(base: SimConfig, study: dict) -> list[SimConfig]`:
    - the study dict has `name: str`, `seeds: list[int]` and `conditions: {name: {dotted.path: value}}`;
    - output order is conditions in file order × seeds;
    - each config gets `tags = {**base.tags, "study": name, "condition": cname}`.
  - `main(argv) -> Path`:
    - `--base PATH --study PATH --out DIR [--workers N] [--overwrite] [--no-gzip]`;
    - writes `study.yaml` (a copy) and `index.csv` (via `write_index`, so `condition` is a
      column);
    - returns the index path.

- [ ] **Step 1: Write the failing tests** in `tests/test_study.py`:
  - `test_plan_study_conditions_and_tags`: 2 conditions × 3 seeds give 6 configs, each with
    the right overrides, seeds and tags.
  - `test_plan_study_unknown_path_errors`: an override path that doesn't exist in the config
    raises ValueError from `config_from_dict`.
  - `test_study_runs_and_indexes` (slow-free): base `n_ticks=24`, 2 conditions × 2 seeds.
    `index.csv` has 4 rows and a `condition` column, and the logs are gzipped.
  - `test_shipped_configs_plan`:
    - every YAML in `configs/studies/` plans with its documented base (`configs/base.yaml`,
      or `configs/experiments/llm_small.yaml` for the LLM study);
    - every YAML in `configs/sweeps/` plans with `plan_sweep`;
    - `configs/train/*.yaml` and `configs/experiments/*.yaml` load with `load_config`;
    - all without error.

- [ ] **Step 2: Run them to verify they fail.**

- [ ] **Step 3: Implement the runner and write the configs**
  - **`ablation.yaml`** (seeds 0–9). Six conditions, `r1_no_comm` … `r6_adaptation`, exactly
    as spec §10.5:
    - rungs 1–5 set `sellers.levers.responsiveness` and `sellers.levers.rumor_reaction` to
      `{dist: fixed, value: 0}`;
    - rungs 1–4 set `sellers.levers.sabotage_rate` fixed 0;
    - rungs 1–3 set `buyers.levers.truthfulness` and `sellers.levers.truthfulness` fixed 1;
    - the channel flags are per rung as listed:
      - r1 all five flags false;
      - r2 ratings on;
      - r3 + gossip and complaints;
      - r4 + seller_claims, with truthfulness Beta(2, 5) for both populations;
      - r5 + rival_claims, with sabotage_rate Beta(5, 2);
      - r6 + responsiveness and rumor_reaction at their default Beta(2, 2) draws (omit the
        fixed overrides).
  - **`diffusion.yaml`** (LHS, 20 points × 3 seeds):
    - `network.type` ∈ [complete, ring, watts_strogatz, barabasi_albert, sbm];
    - `buyers.levers.gossip_rate` [0, 1], `forward_rate` [0, 1], `truthfulness` [0, 1];
    - heldout `network.type: sbm`.

    Check that `sbm` and `ring` build with the default `network.params`. If they don't,
    include per-type params through a categorical factor on `network.params` and record the
    choice in the YAML comment.
  - **`facetious.yaml`** (20 × 3): seller `facetious_prob`, `facetious_scale`,
    `facetious_up_bias` and `unit_honesty`, each [0, 1].
  - **`adversarial.yaml`** (20 × 3):
    - seller `sabotage_rate` [0, 1] and `truthfulness` [0, 1];
    - buyer `rumor_susceptibility` [0, 1], `open_mindedness` [0, 1] and `echo_dedup` [0, 1].

    Plan call: buyers have one population preset, so "share of skeptic buyers" is expressed
    by sweeping the skeptic levers instead. Say so in a YAML comment.
  - **`experiments/llm_small.yaml`:**
    - `n_ticks: 120`;
    - `buyers.n: 8` with `llm_ids: [b00, b01]`;
    - `sellers.n: 3` with `presets: [null, null, null]`, the first three default
      `value_dists`, and `llm_ids: [s0]`.
  - **`studies/llm_small.yaml`:** seeds [0, 1], conditions `lever` (`buyers.llm_ids: []`,
    `sellers.llm_ids: []`) and `llm` (no overrides).
  - **`train/buyer.yaml`, `train/seller.yaml`:** the defaults plus `n_ticks_range: [300, 420]`.
    The comment says which agent ids are typical (`b00` / `s0`).
  - **Live test** `test_llm_small_market_live` (`@pytest.mark.llm`, skipped unless
    `HMARKET_LLM_LIVE=1`): `configs/experiments/llm_small.yaml` with `n_ticks: 12` runs to
    completion and writes `llm_usage.json` with prompt tokens > 0.

- [ ] **Step 4: Run** `.venv/bin/pytest tests/test_study.py -q`, then the full suite. All pass.

- [ ] **Step 5: Commit** — `feat: study runner, ablation/focus/LLM/training configs`

---

### Task 6: Analysis table

**Files:**
- Create: `hmarket/analysis/__init__.py`, `hmarket/analysis/table.py`
- Test: `tests/test_analysis.py`

**Interfaces:**
- Consumes:
  - `load_run`, `RunData.n_ticks`;
  - `metrics.market.realized_surplus`, `price_value_corr`;
  - `metrics.deception.lie_rates`, `fabrication_rate`, `sabotage_rate`;
  - `metrics.trust.reputation_accuracy`, `belief_calibration`;
  - `metrics.diffusion.rumor_stats`.
- Produces:
  - `run_metrics(run_dir: Path) -> dict[str, float]`. Keys, exactly:
    - `realized_surplus`, `buyer_surplus`, `seller_profit_mean`;
    - `profit_<preset>` for each named seller preset present;
    - `price_value_corr`, `sell_through`;
    - `lie_rate` (pooled share of `is_lie` True among labeled messages);
    - `fabrication_rate`, `sabotage_rate`;
    - `reputation_accuracy`, `belief_calibration`;
    - `rumor_reach_mean`, `rumor_t50_mean`, `rumor_depth_mean` (means of `rumor_stats`'
      reach, t50 and depth columns; read their exact names in `hmarket/metrics/diffusion.py`);
    - `seller_msg_share` (share of `message_send` events to buyers whose sender is a seller);
    - `n_ticks`, `n_purchases`;
    - `llm_prompt_tokens`, `llm_completion_tokens` (from `llm_usage.json` when present,
      else NaN).

    Each metric is computed independently, and any exception or undefined value gives NaN.
  - `build_table(index_csv: Path) -> pd.DataFrame`: the index columns plus `run_metrics` per
    row (`run_dir` resolved relative to the index's folder).
  - `summarize(df: pd.DataFrame, by: list[str]) -> pd.DataFrame`:
    - per group, for each numeric metric: `<m>_mean`, `<m>_ci_lo`, `<m>_ci_hi`
      (mean ± 1.96·sd/√n; NaN when n < 2), plus `n`;
    - `by` defaults to `["condition"]` when that column exists, else `["point"]`.
  - `main(argv) -> Path`: `python -m hmarket.analysis.table --index PATH [--out DIR]`. It
    writes `metrics.csv` and `summary.csv` (default: next to the index) and returns the
    metrics path.

- [ ] **Step 1: Write the failing tests:**
  - `test_run_metrics_keys_on_real_run`: a 24-tick run gives all fixed keys, with finite
    `realized_surplus` and `n_ticks == 24`.
  - `test_run_metrics_no_messages`: all channels and seller claims off → the message metrics
    are NaN and nothing raises.
  - `test_llm_tokens_from_usage_file`: write a fake `llm_usage.json` into a run directory →
    token columns are filled.
  - `test_build_table_and_summary`: a 2-condition × 2-seed study gives `metrics.csv` with 4
    rows and `summary.csv` with 2 rows, where `n == 2` and `ci_lo ≤ mean ≤ ci_hi`.

- [ ] **Step 2: Run them to verify they fail.**

- [ ] **Step 3: Implement.**

- [ ] **Step 4: Run the full suite** — all pass.

- [ ] **Step 5: Commit** — `feat: per-run metrics table and condition summaries`

---

### Task 7: Train extra, action table and single-agent env

**Files:**
- Modify: `pyproject.toml` (add the `train` extra)
- Create: `hmarket/train/__init__.py`, `hmarket/train/actions.py`, `hmarket/train/env.py`
- Test: `tests/test_train_env.py`

**Interfaces:**
- Consumes: `MarketParallelEnv(cfg, controlled=[agent], max_listings, max_inbox)`, its
  `observation_space(a)` / `action_space(a)` / `reset(seed)` / `step(actions)`, and
  `infos[a]["awake"]`.
- Produces:
  - **`ActionTable(role: str, cfg: SimConfig, max_listings: int = 32)`**, with:
    - `.nvec: np.ndarray` (int64):
      - buyer `[max_listings+1, max_listings+1, 11, 12]`;
      - seller `[9]*stock + [9]*stock + [n_sellers+1]`.
    - `.to_env(md) -> dict` (the Dict action `MarketParallelEnv` accepts):
      - buyer: `choice`, `gossip`, `gossip_value = bins[i]`, and `rate` (bin 0 → −1.0,
        else bins[i−1]);
      - seller: `price_mult` (per slot), `claim_inflation` (per slot) and `sabotage`.
    - `.from_env(action: dict) -> np.ndarray`: nearest bin per field (rate < 0 → 0).
      `from_env(to_env(x)) == x` for every valid x.
  - Bins as module constants:
    - `PRICE_MULT_BINS = (0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0)`;
    - `INFLATION_BINS = tuple(range(9))`;
    - buyer value bins `np.linspace(lo, hi, 11)` from `cfg.economy.value_range`.
  - **`SingleAgentEnv(cfg: SimConfig, agent: str, max_listings: int = 32, max_inbox: int = 16)`**,
    a `gymnasium.Env`:
    - `observation_space` = the parallel env's for `agent`;
    - `action_space = MultiDiscrete(table.nvec)`;
    - `reset(seed=None, options=None) -> (obs, info)`:
      - the episode seed is `seed` if given, else `self.np_random.integers(0, 2**31 − 1)`;
      - it advances through ticks where the agent is asleep;
      - if the run ends before the first wake, it retries with the next drawn seed, at most
        10 times, then raises RuntimeError.
    - `step(action) -> (obs, reward, terminated, False, info)`:
      - it decodes with `table.to_env` and steps the parallel env;
      - it keeps stepping, with an empty action dict, while the agent is asleep and the run
        isn't over, adding rewards together;
      - `info` has `episode_seed` and `ticks_advanced`.
    - `.table` and `.cfg` attributes.
  - **Episode reward:** the sum of the rewards `step` returns over an episode equals the
    engine's `run_end` total for the agent (spec §10.1).
    - Reward earned before the first wake, during `reset`, is held and added to the first
      step's reward.
    - Reward earned after the last wake is added to the terminal step's reward.

- [ ] **Step 1: Add the extra and install it**
  - `train = ["torch", "stable-baselines3"]`.
  - Run: `.venv/bin/pip install -e '.[dev,train]'`, then pin the installed versions in
    `pyproject.toml` (`==`).
  - Check `df -h ~` first. If less than 2 GB is free, stop and report (BLOCKED).

- [ ] **Step 2: Write the failing tests** in `tests/test_train_env.py`:
  - `test_action_table_nvec`: buyer and seller at defaults (seller `[9]*6 + [9]*6 + [6]`).
  - `test_action_roundtrip`: 200 random MultiDiscrete samples give `from_env(to_env(x)) == x`,
    for both roles.
  - `test_to_env_in_bounds`: every `to_env` output is contained in the parallel env's
    `action_space(a)`.
  - `test_episode_reward_equals_engine_total`:
    - a buyer and a seller with `n_ticks=48` and random actions;
    - the summed step rewards equal the run_end total within 1e-9.
    - Build the parallel env with a `writer` to read run_end, or compare with the engine's
      `_totals`.
  - `test_never_awake_retries_then_raises`:
    - a controlled buyer whose `activity` is fixed at 0 via `buyers.levers` →
      `reset()` raises RuntimeError after 10 tries;
    - one at 0.05 with n_ticks 12 eventually resets.
  - `test_sb3_check_env`: `importorskip("stable_baselines3")`, then
    `check_env(SingleAgentEnv(...))` passes for both roles.

- [ ] **Step 3: Run them to verify they fail. Implement. Run the full suite.** All pass.

- [ ] **Step 4: Commit** — `feat: train extra, MultiDiscrete action table, single-agent env`

---

### Task 8: Behavior cloning

**Files:**
- Create: `hmarket/train/bc.py`
- Test: `tests/test_train_bc.py`

**Interfaces:**
- Consumes:
  - `load_transitions(run_dirs, roles={role})`, `split(df)` and `to_arrays(df)`
    (`hmarket/data/dataset.py`; read how `to_arrays` returns `action`);
  - `ActionTable.from_env` and `SingleAgentEnv` (Task 7).
- Produces:
  - **`train_bc(run_dirs, role, cfg, out, epochs=20, batch_size=256, lr=1e-3, seed=0, val_frac=0.2) -> dict`.**
    - Data:
      - uses only non-held-out rows (`split`);
      - `val_frac` of the run ids (seeded) form the validation set;
      - all rows must have `obs_dim` equal to the training env's, else ValueError naming both
        sizes.
    - The policy is `PPO("MlpPolicy", SingleAgentEnv(cfg, "b00" if buyer else "s0"), seed=seed)`.
    - Training minimizes `−policy.evaluate_actions(obs, actions)[1].mean()` with Adam.
    - It saves `out/model.zip` (`model.save`) and `out/train.json` with keys `role`, `n_train`,
      `n_val`, `epochs`, `train_loss` (list), `val_loss` (list), `val_acc`, `seed`, `obs_dim`
      and `nvec`.
    - `val_acc` is the exact-match accuracy of the deterministic action on head 0 (buyer
      `choice`), or the mean over the `price_mult` heads (seller).
    - It returns that dict.
  - **CLI.**
    ```
    python -m hmarket.train.bc --runs PATH... --role buyer|seller --config PATH --out DIR
        [--epochs N] [--seed S]
    ```
    `--runs` takes `index.csv` paths (run_dir relative to the index) or run directories.

- [ ] **Step 1: Write the failing tests** (`importorskip("stable_baselines3")`):
  - `test_bc_trains_and_saves`:
    - a sweep of 4 runs with `n_ticks=48` → `train_bc(..., epochs=2)` for both roles;
    - `model.zip` loads with `PPO.load`;
    - `train.json` has the keys;
    - `train_loss[-1] <= train_loss[0]`.
  - `test_bc_excludes_heldout`: runs tagged `heldout: "true"` contribute no rows (`n_train + n_val`
    equals the non-held-out row count).
  - `test_bc_obs_dim_mismatch_raises`: data from `stock=3` runs with a `stock=6` config →
    ValueError.

- [ ] **Step 2: Run them to verify they fail. Implement. Run the full suite.**

- [ ] **Step 3: Commit** — `feat: behavior cloning from lever-agent logs into an SB3 policy`

---

### Task 9: PPO training

**Files:**
- Create: `hmarket/train/ppo.py`
- Test: `tests/test_train_ppo.py`

**Interfaces:**
- Consumes: `SingleAgentEnv`, and a BC `model.zip` (Task 8).
- Produces:
  - **`train_ppo(cfg, agent, steps, out, seed=0, init=None, n_steps=2048, batch_size=64) -> dict`.**
    - The model is `PPO("MlpPolicy", Monitor(SingleAgentEnv(cfg, agent)), seed=seed, n_steps=n_steps, batch_size=batch_size, verbose=0)`.
    - With `init`, it loads the BC policy weights. Mismatched spaces raise ValueError.
    - It then runs `learn(total_timesteps=steps)`.
    - It saves `out/model.zip`, `out/config.yaml` (`dump_config`) and `out/train.json` with
      keys `agent`, `role`, `steps`, `seed`, `wall_time_s`, `episode_rewards` (from Monitor),
      `obs_dim`, `nvec` and `init`.
  - **CLI.**
    ```
    python -m hmarket.train.ppo --config PATH --agent ID --steps N --out DIR [--init PATH]
        [--seed S] [--n-steps N] [--batch-size N]
    ```

- [ ] **Step 1: Write the failing tests** (importorskip):
  - `test_ppo_trains_and_saves`: buyer, `n_ticks=48`, steps 64, n_steps 32, batch 16 → files
    exist and `train.json` has the keys.
  - `test_ppo_init_from_bc`: a BC model from Task 8's helper → `train_ppo(init=...)`, where the
    first policy parameters equal BC's before learning (check through a `steps=0` path, or
    compare the state dicts right after load).
  - `test_ppo_init_mismatch_raises`: a seller BC model used for a buyer → ValueError.

- [ ] **Step 2: Run them to verify they fail. Implement. Run the full suite.**

- [ ] **Step 3: Commit** — `feat: PPO training for one learned agent (optional BC init)`

---

### Task 10: Policy agent and paired evaluation

**Files:**
- Modify: `hmarket/sim/engine.py`, `hmarket/run.py` (`agent_overrides`)
- Create: `hmarket/train/policy_agent.py`, `hmarket/train/evaluate.py`
- Test: `tests/test_train_eval.py`, `tests/test_engine_core.py`

**Interfaces:**
- Consumes: `encode_observation`, `decode_action`, `obs_dim` (`hmarket/wrappers/rl_env.py`),
  `ActionTable`, `run_metrics` (Task 6) and `RunData.n_ticks`.
- Produces:
  - **`Engine(..., agent_overrides: dict[str, AgentFactory] | None = None)`.**
    - Ids in it are built with their factory, given the unchanged spec and that agent's usual
      RNG child.
    - Everyone else uses the default (or given) factory.
    - Unknown ids raise ValueError.
    - `run_simulation(..., agent_overrides=None)` passes it through.
  - **`PolicyAgent(spec, rng, model, cfg, max_listings=32, max_inbox=16, deterministic=True)`**
    (subclass of `BaseAgent`).
    - It builds `ActionTable(spec.role, cfg, max_listings)`.
    - It raises ValueError if `model.observation_space.shape[0] != obs_dim(max_listings, max_inbox, cfg.economy.stock)`
      or `model.action_space.nvec` differs from `table.nvec`.
    - `act(obs)`:
      1. encode the observation (same arguments as `MarketParallelEnv._observations`, with
         awake=True);
      2. call `model.predict`;
      3. `table.to_env`;
      4. `decode_action(..., spec=spec, cfg=cfg)`;
      5. rate each purchase at most once (same rule as the env).
  - **`load_policy(path) -> PPO`.**
  - **`evaluate(model_path, agent, cfg, seeds, out, compress=True) -> pd.DataFrame`.**
    - Per seed, it runs the config twice with that seed:
      - into `out/lever` with defaults;
      - into `out/policy` with `agent_overrides={agent: <PolicyAgent factory>}`.
    - It writes `out/eval.csv` with one row per seed and these columns:
      - `seed`, `n_ticks`;
      - `reward_lever`, `reward_policy` (the agent's `summary.json` totals), `reward_diff`;
      - `reward_per_min_lever`, `reward_per_min_policy`;
      - `realized_surplus_lever`, `realized_surplus_policy`;
      - `buyer_surplus_lever`, `buyer_surplus_policy`;
      - `price_value_corr_lever`, `price_value_corr_policy`.
    - It writes `out/eval_summary.json` with `n`, `mean_diff` and `ci95` (bootstrap over
      seeds, 2000 resamples, `np.random.default_rng(0)`).
    - It returns the DataFrame.
  - **CLI.**
    ```
    python -m hmarket.train.evaluate --model PATH --agent ID --config PATH --seeds SPEC
        --out DIR [--set k=v ...]
    ```
    - `SPEC` is `a..b` (inclusive) or a comma list.
    - `--set` applies dotted overrides, which is how held-out conditions are evaluated.
      This replaces the spec's `--heldout` flag with a more general option (plan call).

- [ ] **Step 1: Write the failing tests:**
  - `test_agent_overrides_same_population`:
    - a run with `agent_overrides={"b00": <factory returning the default lever agent>}` gives
      a byte-identical log to a run without overrides;
    - an unknown id → ValueError.
  - `test_policy_agent_runs_in_simulation` (importorskip): a tiny PPO model (64 steps) as
    `b00` in a 48-tick run completes, with `b00` purchases or waits logged and no
    `invalid_decision` events from b00 (or only clipped ones, if the engine logs those).
  - `test_policy_agent_mismatch_raises`: a model trained at `stock=6` used with a `stock=3`
    config → ValueError.
  - `test_evaluate_writes_outputs`: 2 seeds → `eval.csv` has 2 rows and the columns above,
    `eval_summary.json` has its keys, and both conditions in a seed share `n_ticks`.

- [ ] **Step 2: Run them to verify they fail. Implement. Run the full suite.**

- [ ] **Step 3: Commit** — `feat: policy agent via agent_overrides; paired lever-vs-learned evaluation`

---

### Task 11: Docs and end-to-end smoke

**Files:**
- Modify: `README.md`, `CLAUDE.md` (Status, Repo map, the decisions checklist),
  `docs/decisions.md`, `docs/llm-setup.md`

- [ ] **Step 1: End-to-end smoke** (record the commands and outcomes for the docs). All
  outputs go under `results/smoke/`, which is git-ignored:
  1. `python -m hmarket.sweeps.study --base configs/base.yaml --study configs/studies/ablation.yaml --out results/smoke/ablation --workers 6`.
     Override the seeds to [0, 1] through a temporary copy of the study file in
     `results/smoke/`.
  2. `python -m hmarket.analysis.table --index results/smoke/ablation/index.csv`.
     Report the `buyer_surplus` mean by rung.
  3. BC on the ablation runs (buyer), then `hmarket.train.ppo --init` for 20 000 steps on
     `configs/train/buyer.yaml --agent b00`, then `hmarket.train.evaluate` on seeds `100..104`.
     Report `mean_diff` and the CI.
  4. `HMARKET_LLM_LIVE=1 .venv/bin/pytest -m llm -q` (Ollama running with
     `qwen2.5:3b-instruct`).

- [ ] **Step 2: Update the docs**
  - **README:**
    - "Where we are";
    - usage sections for studies, analysis, training (BC/PPO/evaluate) and gzip;
    - the Plan items now done.
  - **CLAUDE.md:**
    - check off the settled decisions in "Decisions needed before experiments" (supply/demand,
      message rates, money, run length, Qwen) with one-line outcomes;
    - add the new folders to the Repo map;
    - update Status with the smoke numbers.
  - **`docs/decisions.md`:** any remaining rulings.

- [ ] **Step 3: Run the full suite** — `.venv/bin/pytest -q`, all pass.

- [ ] **Step 4: Commit** — `docs: experiment-readiness status, usage, decisions`
