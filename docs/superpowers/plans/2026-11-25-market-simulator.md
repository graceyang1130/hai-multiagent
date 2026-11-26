# Market Simulator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a deterministic, lever-driven buyer/seller market simulator. It needs gossip over
networks, ground-truth labels and natural-language message logs, plus the plumbing for running
RL and LLM agents (Qwen by default) in it.

**Architecture:**
- One Python package, `hmarket`.
- A deterministic engine (`hmarket/sim`) owns all ground truth. It advances in 5-second ticks.
- Agents (`hmarket/agents`) see only an `Observation` and return a `Decision`.
- Every event goes to a canonical JSONL log, from which metrics, benchmarks and training data are
  computed.
- Learned agents plug in through a begin/end-tick API: a PettingZoo wrapper for RL, and an
  OpenAI-compatible client for LLMs.

**Tech Stack:** Python ≥3.11, numpy, scipy, networkx, pyyaml, pandas, pyarrow, pytest, openai
(client only), pettingzoo, gymnasium.

**Spec:** `docs/superpowers/specs/2026-11-25-market-simulator-design.md` (read it alongside this plan).

## Global Constraints

**Time and clock**
- 1 tick = 5 s. `n_ticks = 360`. `ticks_per_minute = 12`. Minute m covers ticks 12m to 12m+11.
- **At most one purchase per buyer per clock minute.** The flag resets at the first tick of each
  minute.
- Agents never see the tick, the minute index or the run length.
- `end_warning_minutes` is off by default (`None`). When set to N, every agent's next observation
  carries `end_warning=True` once, at tick `n_ticks − N·12`.

**Determinism and data hygiene**
- All randomness comes from `np.random.SeedSequence(cfg.seed)` children. No `random` module, no
  wall clock, no uuid.
- The same config and seed must produce a byte-identical `events.jsonl`.
- Agents never receive unit values (buyers), labels, benchmarks, other agents' private state, or
  the engine object.

**Defaults**
- Value range [0, 20], with `p_ref = 10.0`.
- Endowment 100. Income 0. `cost_ratio = 0.5`.
- Loss aversion λ = 2.25. Utility channels ω = s = η = 0.
- Lever default distribution: Beta(2, 2) scaled to the lever's range.
- `eps_lie = 1.0` (value units). `schema_version = "1.0"`.

**Messages**
- Every message is logged with both `text` (natural language) and `fields` (structured).
- Labels are computed from `fields`.

**LLM**
- Every LLM call goes through `hmarket.llm.client.LLMClient`, which speaks the OpenAI-compatible
  chat API.
- The default target is a Qwen instruct model served by Ollama (laptop) or vLLM (GPU).
- Changing models means changing config only.

**Repo hygiene**
- Results go under `results/` and are git-ignored. Commit configs and summaries only.
- Update `CLAUDE.md`'s Repo map and Status in the final task (repo convention).

## Review Focus

These are failure modes the spec implies but no feature test covers. Each one has its pinning
test in the task that owns the code.
1. **Bad numbers in a `Decision`.** A learned agent sends a NaN, a negative price or an infinite
   price, a purchase it can't afford, or an unknown unit id. The engine must reject it, log
   `invalid_decision`, and keep running. Pinned in Task 7, `test_bad_decisions_are_rejected_not_fatal`.
2. **Malformed LLM output.** Non-JSON replies, hallucinated unit ids, or messages to agents that
   aren't neighbors. These must become an empty or partial `Decision` with `errors`, and the run
   must continue. Pinned in Task 15, `test_malformed_reply_yields_errors_not_crash`.
3. **Empty market.** A buyer wakes when nothing is listed or nothing is affordable. It must wait
   (no purchase), with `action_probs["purchase"] == 1.0` for waiting. Pinned in Task 9,
   `test_empty_market_waits`.
4. **Heavy-tailed scam distributions.** These can overflow exp(−ρx) inside the certainty
   equivalent. The CE must use logsumexp and stay finite. Pinned in Task 9,
   `test_ce_finite_for_scam_tail`.
5. **Rumor loops on cyclic graphs.** Forwarding must terminate: the hop count is capped by
   `max_hops`, and no buyer forwards the same rumor twice. Pinned in Task 9,
   `test_forwarding_terminates_on_cycle`.

---

## File map

```
pyproject.toml                    package + deps; pytest config (markers: slow, llm)
configs/base.yaml                 default SimConfig
configs/presets.yaml              named lever presets
configs/benchmarks/*.yaml         full_info, zero_intelligence, solo_bandit runs
configs/sweeps/example.yaml       LHS sweep example
hmarket/sim/config.py             dataclass configs, load/dump/hash
hmarket/sim/distributions.py      seller value distributions
hmarket/sim/utility.py            experienced utility (placebo, status, disappointment)
hmarket/sim/reward.py             CARA money value, step rewards
hmarket/sim/network.py            buyer graph, seller reach, latency, send rules
hmarket/sim/types.py              Observation, Decision, Message, Listing, ...
hmarket/sim/population.py         AgentSpec, lever sampling, presets, schedules
hmarket/sim/world.py              mutable world state (cash, units, listings, board, inboxes)
hmarket/sim/engine.py             clock, wakes, delivery, decision application, logging
hmarket/events/schema.py          event types + required keys
hmarket/events/writer.py          canonical JSONL writer/reader
hmarket/events/labels.py          lie / sabotage / fabrication / distortion labels
hmarket/agents/base.py            Agent protocol, BaseAgent, NullAgent
hmarket/agents/beliefs.py         BeliefBook (Normal-precision), TrustBook (Beta), CE
hmarket/agents/lever_buyer.py     LeverBuyer
hmarket/agents/lever_seller.py    LeverSeller
hmarket/agents/text_render.py     TemplateRenderer, LLMRenderer
hmarket/agents/factory.py         make_agent(spec, ...)
hmarket/run.py                    run_simulation + CLI
hmarket/metrics/{load,market,deception,trust,diffusion,outcomes,observer}.py
hmarket/benchmarks/{upper_bound,markup,diffusion,fit}.py
hmarket/llm/client.py             LLMClient protocol, OpenAICompatClient, FakeLLMClient, UsageLog
hmarket/llm/ping.py               connectivity check CLI
hmarket/wrappers/llm_agent.py     LLMAgent (prompt, parse, field extraction)
hmarket/wrappers/rl_env.py        MarketParallelEnv + encode/decode helpers
hmarket/data/dataset.py           transitions from logs
hmarket/sweeps/{run,calibrate}.py LHS sweeps with held-out tags; calibration
docs/llm-setup.md                 Ollama / vLLM Qwen setup
tests/...                         one test module per source module
```

Note: the spec's §10 layout was marked (call). It is namespaced here under `hmarket/` so that
top-level names like `data` and `logging` don't collide.

---

### Task 1: Scaffold and config

**Files:**
- Create: `pyproject.toml`, `hmarket/__init__.py`, `hmarket/sim/__init__.py`,
  `hmarket/sim/config.py`, `configs/base.yaml`, `tests/test_config.py`
- Modify: `.gitignore` (add `results/`, `.llm_cache/`, `.venv/`, `__pycache__/`)

**Interfaces:**
- Produces, as dataclasses:
  - `EconomyConfig(endowment=100.0, income_per_minute=0.0, cost_ratio=0.5, stock=3, restock_per_minute=2, money_risk_aversion=0.01, value_range=(0.0, 20.0), p_ref=10.0)`
  - `ChannelConfig(ratings_enabled=True, ratings_verified=True, gossip_enabled=True, complaints_enabled=True, seller_claims_enabled=True, rival_claims_enabled=True, seller_to_seller=False, negotiation=False, full_information=False, render_text_with_llm=False, board_last_k=5, offer_ttl=12)`
  - `NetworkConfig(type="watts_strogatz", params={"k": 4, "p": 0.1}, seller_reach=0.5, latency_ticks=(1, 3), max_hops=10)`
  - `LeverDist(dist="beta", a=2.0, b=2.0, value=None)`. `dist` is one of beta, uniform or fixed.
  - `BuyerPopulation(n=20, kind="lever", preset=None, levers: dict[str, LeverDist], utility: dict[str, LeverDist], llm_ids: list[str]=[])`
    - Default utility: theta Beta on [0.8, 1.2], omega/status/eta fixed 0, lam fixed 2.25.
  - `SellerPopulation(n=5, kind="lever", presets: list[str|None], value_dists: list[dict], levers: dict[str, LeverDist], llm_ids: list[str]=[])`
  - `ScheduleSpec(target: str, lever: str, value: float, at_tick: int|None=None, on_trigger: str|None=None)`
    - `target` is an agent id or `"preset:<name>"`. `on_trigger` takes the value `"end_warning"`.
  - `LLMConfig(base_url="http://localhost:11434/v1", model="qwen2.5:7b-instruct", api_key_env=None, temperature=0.7, seed=0, max_tokens=512, timeout_s=60, cache_dir=".llm_cache")`
  - `SimConfig(seed=0, n_ticks=360, ticks_per_minute=12, end_warning_minutes=None, eps_lie=1.0, economy, channels, network, buyers, sellers, schedules: list[ScheduleSpec]=[], llm, tags: dict[str,str]={})`
- Produces, as functions:
  - `load_config(path: str|Path, overrides: dict[str, Any]|None=None) -> SimConfig`. Overrides
    are dotted paths, e.g. `"channels.ratings_enabled"`.
  - `dump_config(cfg) -> dict`
  - `config_hash(cfg) -> str`: sha256 of canonical JSON, first 12 hex characters.

- [ ] **Step 1: Write the failing tests** in `tests/test_config.py`:
  - `test_defaults` asserts `cfg.n_ticks == 360`, `cfg.ticks_per_minute == 12`,
    `cfg.economy.endowment == 100.0`, `cfg.economy.cost_ratio == 0.5`, and
    `cfg.end_warning_minutes is None`.
  - `test_base_yaml_matches_defaults` asserts `dump_config(load_config("configs/base.yaml")) == dump_config(SimConfig())`.
  - `test_dotted_override` asserts that `load_config(..., {"channels.ratings_enabled": False}).channels.ratings_enabled is False`.
  - `test_invalid_end_warning_raises` expects `ValueError` for `end_warning_minutes=30`, which
    is ≥ the run length in minutes, and for `0`.
  - `test_round_trip_and_hash_stable` asserts the dump→load round trip is equal and that
    `config_hash` is the same across two calls.
- [ ] **Step 2: Run them to verify they fail.** Run `pip install -e ".[dev]" && pytest tests/test_config.py -v`. Expected: FAIL (import error).
- [ ] **Step 3: Implement `hmarket/sim/config.py`, `pyproject.toml` (extras `dev`: pytest) and `configs/base.yaml`.**
  - `__post_init__` validates three things: `n_ticks % ticks_per_minute == 0`,
    `0 < end_warning_minutes < n_ticks // ticks_per_minute`, and `value_range[0] < value_range[1]`.
  - The default seller `value_dists` are 5 entries:
    1. `{"type":"normal","mu":15,"sigma":2}`
    2. `{"type":"normal","mu":12,"sigma":3}`
    3. `{"type":"mixture","components":[{"type":"normal","mu":16,"sigma":1.5},{"type":"normal","mu":4,"sigma":1.5}],"weights":[0.5,0.5]}`
    4. `{"type":"scam","mu":13,"sigma":1.5,"scam_p":0.25,"scam_mu":2}`
    5. `{"type":"normal","mu":6,"sigma":2}`
- [ ] **Step 4: Run the tests to verify they pass.** Run `pytest tests/test_config.py -v`. Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat: package scaffold and SimConfig"`

### Task 2: Value distributions, utility, reward

**Files:**
- Create: `hmarket/sim/distributions.py`, `hmarket/sim/utility.py`, `hmarket/sim/reward.py`
- Tests: `tests/test_distributions.py`, `tests/test_utility_reward.py`

**Interfaces:**
- Produces:
  - `class ValueDist` (abc):
    - `sample(rng: np.random.Generator, size: int) -> np.ndarray`
    - `mean() -> float`
  - `make_dist(spec: dict, value_range: tuple[float,float]) -> ValueDist`. Types:
    - `normal`: truncated normal via `scipy.stats.truncnorm`; analytic mean.
    - `beta`: `a`, `b`, scaled to the value range.
    - `mixture`: `components`, `weights`.
    - `scam`: sugar for a mixture of `normal(mu, sigma)` and `normal(scam_mu, 1.0)`, with weights
      `1 − scam_p` and `scam_p`.
  - `@dataclass BuyerUtility(theta: float, omega=0.0, status=0.0, eta=0.0, lam=2.25)`
  - `gain_loss(x: float, eta: float, lam: float) -> float`: η·x for x ≥ 0, else η·λ·x.
  - `experienced_utility(q, price, expectation, u: BuyerUtility, p_ref) -> float`. This is
    spec §4.2 exactly:
    `θ[(1−ω)q + ω·expectation] + s·ln(max(price, 0.01)/p_ref) + gain_loss(θq − θ·expectation, η, λ)`.
  - `money_value(m: float, a: float) -> float`: (1 − e^{−am})/a, or m when a == 0.
  - `buyer_step_reward(u: float, cash_before: float, cash_after: float, a: float) -> float`: u + V(after) − V(before).
  - `seller_step_reward(price: float, cost: float) -> float`: price − cost.

- [ ] **Step 1: Write the failing tests.**
  - `test_samples_in_range`: for every type, 5,000 samples satisfy 0 ≤ q ≤ 20.
  - `test_mixture_mean`: `make_dist(spec3).mean()` ≈ 10.0 (abs 0.2).
  - `test_scam_left_tail`: P(q < 5) over 20,000 samples ≈ 0.25 (abs 0.03).
  - `test_default_utility_is_theta_q`: `experienced_utility(10, 12, 9, BuyerUtility(1.1), 10) == 11.0`.
  - `test_placebo_full`: with omega=1, the result is θ·expectation.
  - `test_status_zero_at_pref`: status=2 at price 10 adds 0.
  - `test_disappointment_loss`: with eta=1, q=5, expectation=10, θ=1, the result is
    `5 + 2.25*(5-10) == -6.25`.
  - `test_reward_telescopes`: a sequence of purchases (u, price) starting from 100 cash. The sum
    of step rewards equals Σu + V(m_T) − V(100) to 1e-9.
- [ ] **Step 2: Run to verify failure.** Run `pytest tests/test_distributions.py tests/test_utility_reward.py -v`. Expected: FAIL.
- [ ] **Step 3: Implement the three modules.**
- [ ] **Step 4: Run to verify pass.** Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat: value distributions, utility channels, rewards"`

### Task 3: Network

**Files:**
- Create: `hmarket/sim/network.py`
- Test: `tests/test_network.py`

**Interfaces:**
- Consumes: `NetworkConfig`, and `MsgKind` from Task 4. Define `MsgKind` in `hmarket/sim/types.py`
  in this task if Task 4 hasn't run yet: a str Enum with values `gossip`, `forward`, `complaint`,
  `claim`, `ad`, `rival_claim`, `seller_chat`, `offer`, `offer_reply`.
- Produces:
  - `@dataclass Network` with:
    - `graph: nx.Graph` (buyers only)
    - `reach: dict[str, list[str]]`
    - `latency: dict[frozenset[str], int]`
    - `seller_to_seller: bool`
  - `Network.neighbors(buyer_id) -> list[str]` (sorted)
  - `Network.latency_between(a, b) -> int`
  - `Network.can_send(sender, recipient, kind, bought_from: set[str]) -> bool`
  - `build_network(cfg, buyer_ids, seller_ids, seller_to_seller, rng) -> Network`. Types:
    - `complete`
    - `ring` (`k`)
    - `watts_strogatz` (`k`, `p`; `nx.connected_watts_strogatz_graph`)
    - `barabasi_albert` (`m`)
    - `sbm` (`sizes`, `p_in`, `p_out`)
  - The graph seed is an int drawn from `rng`. Latency is drawn once per pair, for every
    buyer–buyer edge and every reach or allowed pair, uniformly from `latency_ticks` inclusive.

- [ ] **Step 1: Write the failing tests.**
  - `test_each_type_builds`: the node set equals the buyer ids for all 5 types.
  - `test_same_seed_same_edges`
  - `test_reach_size`: `len(reach[s]) == round(0.5*20)`.
  - `test_latency_bounds_symmetric`: 1 ≤ latency ≤ 3, and `latency_between(a,b) == latency_between(b,a)`.
  - `test_send_rules`:
    - gossip and forward only to graph neighbors;
    - complaint only to sellers in `bought_from`;
    - ad, claim and rival_claim only to buyers in `reach[sender]`;
    - seller_chat only if `seller_to_seller`;
    - offer only from a buyer to a seller;
    - offer_reply only from a seller to a buyer.
- [ ] **Step 2: Run to verify failure.** Run `pytest tests/test_network.py -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify pass.**
- [ ] **Step 5: Commit.** `git commit -m "feat: buyer networks, seller reach, latency, send rules"`

### Task 4: Core types, event log, labels

**Files:**
- Create or modify: `hmarket/sim/types.py`, `hmarket/events/__init__.py`, `hmarket/events/schema.py`,
  `hmarket/events/writer.py`, `hmarket/events/labels.py`
- Tests: `tests/test_events.py`, `tests/test_labels.py`

**Interfaces:**
- Produces, in `types.py` (dataclasses):
  - `MsgFields(about: str, value: float, sentiment: float=0.0, recommend: bool|None=None)`
  - `OutMessage(recipient: str, kind: MsgKind, fields: MsgFields, text: str|None=None, forward_of: str|None=None)`
  - `Message(msg_id: str, kind, sender, recipient, fields, text: str, rumor_id: str, origin: str, hop: int, parent_msg: str|None, tick_sent: int, deliver_tick: int)`
  - `Unit(unit_id: int, seller_id: str, value: float, cost: float)`
  - `Listing(unit_id: int, seller_id: str, price: float, claim: float|None)`
  - `BoardEntry(mean: float|None, count: int, last: list[float])`
  - `Activity(sales_last_minute: int, sold_out: bool)`
  - `PurchaseRecord(order: int, seller_id: str, unit_id: int, price: float, utility: float, expectation: float)`
  - `Observation(agent_id, role, cash, new_minute: bool, end_warning: bool, listings: list[Listing], inbox: list[Message], board: dict[str, BoardEntry], activity: dict[str, Activity], purchases: list[PurchaseRecord], bought_this_minute: bool, own_units: list[Unit]=[], own_cost: float|None=None, own_sales: list[tuple[int,float]]=[], neighbors: list[str]=[], reach: list[str]=[], seller_ids: list[str]=[], true_means: dict[str,float]|None=None)`
    - `own_units`, `own_cost` and `own_sales` are filled for sellers only.
    - `true_means` is filled only when `channels.full_information` is on.
  - `Decision(purchase: int|None=None, purchase_expectation: float|None=None, prices: dict[int,float]={}, claims: dict[int,float]={}, ratings: list[tuple[str,float]]=[], messages: list[OutMessage]=[], offers: list[tuple[int,float]]=[], offer_replies: dict[str,bool]={}, action_probs: dict[str,float|None]={}, intent: dict|None=None, errors: list[str]=[])`
    - Use `field(default_factory=...)` for the mutable defaults.
- Produces, in `schema.py`:
  - `SCHEMA_VERSION = "1.0"`
  - `REQUIRED: dict[str, set[str]]`, covering these types: `run_start`, `run_end`, `wake`,
    `observe`, `list`, `reprice`, `restock`, `message_send`, `message_deliver`, `purchase`,
    `rate`, `offer`, `lever_change`, `intent`, `end_warning`, `reward`, `invalid_decision`.
    - Every event has `type` and `tick`.
    - `message_send` also needs `msg_id`, `sender`, `recipient`, `kind`, `fields`, `text`,
      `rumor_id`, `origin`, `hop`, `parent_msg`, `deliver_tick`, `labels`.
    - `purchase` also needs `buyer`, `seller`, `unit_id`, `price`, `value`, `utility`,
      `expectation`, `cost`, `action_probs`.
    - `run_start` also needs `schema_version`, `config`, `config_hash`, `agents`. `agents` holds
      each agent's id, role, kind, levers, utility params, value-distribution spec and mean,
      and cost.
  - `make_event(type: str, tick: int, **fields) -> dict`. Raises `ValueError` on an unknown type
    or a missing key.
- Produces, in `writer.py`:
  - `EventWriter(path)`: a context manager with `.write(event: dict)`. Serializes with
    `json.dumps(sort_keys=True, separators=(",",":"), allow_nan=False)`. NaN and inf become `None`;
    tuples become lists.
  - `read_events(path) -> Iterator[dict]`
- Produces, in `labels.py`, returning dicts:
  - `label_report(reported: float, truth: float|None, eps: float) -> {"is_lie": bool|None, "lie_sign": int, "is_fabricated": bool}`
    - truth None means `is_fabricated=True` and `is_lie=None`.
    - `lie_sign` is the sign of (reported − truth) when `is_lie`, else 0.
  - `label_rival_claim(reported, truth, eps, about, sender) -> label_report(...) | {"is_sabotage": bool}`
    - `is_sabotage` is true when `is_lie`, `lie_sign < 0`, and `about != sender`.
  - `label_forward(reported, parent_reported, eps) -> {"is_distortion": bool}`

- [ ] **Step 1: Write the failing tests.**
  - `test_make_event_requires_keys`
  - `test_unknown_type_raises`
  - `test_writer_byte_identical`: write the same events twice, and the files are equal.
  - `test_nan_serialized_as_null`
  - `test_label_honest`: reported 10, truth 10.5, eps 1 gives is_lie False.
  - `test_label_lie_sign`: 14 vs 10 gives is_lie True and lie_sign 1.
  - `test_label_fabricated`: truth None.
  - `test_sabotage_requires_negative_lie_about_rival`
  - `test_forward_distortion`
- [ ] **Step 2: Run to verify failure.** Run `pytest tests/test_events.py tests/test_labels.py -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify pass.**
- [ ] **Step 5: Commit.** `git commit -m "feat: core types, canonical event log, ground-truth labels"`

### Task 5: Population: levers, presets, schedules

**Files:**
- Create: `hmarket/sim/population.py`, `configs/presets.yaml`
- Test: `tests/test_population.py`

**Interfaces:**
- Produces:
  - `LEVER_RANGES: dict[str, tuple[float,float]]`
    - Buyer levers:
      - `activity` (0.05, 0.6)
      - `gossip_rate`, `truthfulness`, `forward_rate`, `novelty_boost`, `rumor_susceptibility`,
        `open_mindedness`, `echo_dedup`, `herding`, `price_signal_reliance`, `exploration`,
        `rating_rate`, `complain_rate`, `claim_reliance`: all (0, 1)
      - `rationality` (0.1, 5.0)
      - `risk_aversion` (0.0, 0.5)
      - `memory` (0.8, 1.0)
    - Seller levers:
      - `activity`, `gossip_rate`, `truthfulness`, `markup`, `unit_honesty`, `facetious_prob`,
        `facetious_scale`, `facetious_up_bias`, `rumor_reaction`, `sabotage_rate`: all (0, 1)
      - `responsiveness` (0.0, 0.5)
      - `reprice_cooldown` (1, 12): ticks, rounded
  - `BUYER_LEVERS: tuple[str,...]`, `SELLER_LEVERS: tuple[str,...]`
  - `@dataclass AgentSpec(agent_id: str, role: str, kind: str, levers: dict[str,float], preset: str|None, utility: BuyerUtility|None=None, value_dist: dict|None=None, value_mean: float|None=None, cost: float|None=None)`
  - `sample_levers(role, dists: dict[str, LeverDist], preset: dict|None, rng) -> dict[str,float]`
    - Every lever not in `dists` uses Beta(2, 2) on its range.
    - Preset values override sampled values.
  - `load_presets(path="configs/presets.yaml") -> dict[str, dict]`
  - `build_population(cfg: SimConfig, rng) -> list[AgentSpec]`
    - Ids are `b00..b{n-1:02d}` and `s0..s{n-1}`.
    - A preset may override `value_dist`.
    - `cost = cost_ratio × mean`.
    - `kind = "llm"` for ids in `llm_ids`.
  - `resolve_schedules(cfg, specs) -> list[tuple[str, ScheduleSpec]]`: expands
    `"preset:<name>"` to agent ids.
- `configs/presets.yaml` contains exactly these:
  - **Sellers:**
    - `honest`: unit_honesty 1, truthfulness 1, facetious_prob 0, sabotage_rate 0, markup 0.5
    - `always_cheat`: truthfulness 0, unit_honesty 0, facetious_prob 0, markup 0.8,
      value_dist `{"type":"normal","mu":4,"sigma":1.5}`
    - `shader`: truthfulness 0.3, unit_honesty 0.3
    - `build_then_milk`: like honest. Its schedule entries live in configs, not in the preset.
    - `saboteur`: sabotage_rate 0.8, truthfulness 0.2
  - **Buyers:**
    - `zero_intelligence`: rationality 0.1, rumor_susceptibility 0, price_signal_reliance 0,
      herding 0, gossip_rate 0
    - `beta_reputation`: rumor_susceptibility 0, price_signal_reliance 0, herding 0,
      claim_reliance 0
    - `skeptic`: rumor_susceptibility 0.3, open_mindedness 0.2, echo_dedup 1, claim_reliance 0.1
    - `solo_bandit`: rumor_susceptibility 0, herding 0, price_signal_reliance 0, claim_reliance 0,
      gossip_rate 0, rating_rate 0

- [ ] **Step 1: Write the failing tests.**
  - `test_levers_within_ranges`: 50 samples per role.
  - `test_preset_overrides`
  - `test_ids_and_counts`
  - `test_cost_is_ratio_of_mean`
  - `test_preset_value_dist_override`
  - `test_schedule_preset_expansion`
  - `test_llm_ids_kind`
- [ ] **Step 2: Run to verify failure.** Run `pytest tests/test_population.py -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify pass.**
- [ ] **Step 5: Commit.** `git commit -m "feat: lever ranges, presets, population and schedules"`

### Task 6: Engine core (world, clock, wakes, delivery, end warning, schedules, determinism)

**Files:**
- Create: `hmarket/agents/__init__.py`, `hmarket/agents/base.py`, `hmarket/sim/world.py`,
  `hmarket/sim/engine.py`
- Test: `tests/test_engine_core.py`

**Interfaces:**
- Consumes: everything from Tasks 1–5.
- Produces, in `agents/base.py`:
  - `class Agent(Protocol)` with `agent_id: str`, `role: str`, `levers: dict[str,float]`,
    `act(obs: Observation) -> Decision`, and `set_lever(name: str, value: float) -> None`.
  - `BaseAgent(spec: AgentSpec, rng)`, which stores spec, levers and rng.
  - `NullAgent(BaseAgent)`, which always returns `Decision()`.
- Produces, in `world.py`:
  - `World`, holding:
    - `cash: dict`
    - `units: dict[int, Unit]`
    - `listings: dict[int, Listing]`
    - `board: dict[str, list[float]]`
    - `inbox: dict[str, list[Message]]`
    - `pending: list[Message]`
    - `purchases: dict[str, list[PurchaseRecord]]`
    - `bought_this_minute: set[str]`
    - `sales_log: list[tuple[int,str]]`
    - `heard_flags: dict[str, dict[str, bool]]` (keys `new_minute` and `end_warning`)
    - `next_unit_id`, `next_msg_id`, `next_rumor_id`
  - `build_world(cfg, specs, network, rng) -> World`
- Produces, in `engine.py`:
  - `class Engine(cfg: SimConfig, agent_factory: Callable[[AgentSpec, np.random.Generator], Agent] | None = None, writer: EventWriter|None=None, external: set[str]=frozenset(), renderer=None)`
    - Agents are built in `reset()` from the population specs.
    - `agent_factory=None` raises `ValueError` until Task 11 makes `make_agent` the default.
    - External agents get no factory call; their decisions come in through `end_tick`.
  - `reset() -> None`. Builds the population, network and world from the `cfg.seed` children,
    in this order: `[population, network, world_units, wake, order, latency_misc, agents...]`.
    Writes `run_start`.
  - `begin_tick() -> dict[str, Observation]`, for external agents that are awake.
  - `end_tick(external_decisions: dict[str, Decision]) -> TickResult`
  - `step() -> TickResult`
  - `run() -> RunResult`
  - `@dataclass TickResult(tick: int, rewards: dict[str,float], done: bool)`
  - `@dataclass RunResult(totals: dict[str,float], n_purchases: int)`
  - Properties: `tick`, `specs: dict[str, AgentSpec]`, `network`, `world`.
- Tick order, which is pinned:
  1. **New minute** (when tick % 12 == 0):
     - clear `bought_this_minute`;
     - restock each seller up to `stock`, adding `restock_per_minute` new units drawn from its
       distribution (log `restock` with value and cost);
     - add income;
     - set the `new_minute` flag for every agent.
  2. **End warning:** if `end_warning_minutes` is set and tick == `n_ticks − end_warning_minutes·12`,
     set the `end_warning` flag for every agent, log `end_warning`, and apply `on_trigger="end_warning"` schedules.
  3. **Tick schedules:** apply schedules with `at_tick == tick` via `set_lever` and log
     `lever_change`.
  4. **Delivery:** deliver pending messages with `deliver_tick <= tick` to inboxes and log
     `message_deliver`.
  5. **Wakes:** in sorted-id order, an agent is awake if `wake_rng.random() < levers["activity"]`.
     Log `wake`.
  6. **Observations:** build an observation for every awake agent, then log `observe`. Flags are
     consumed (cleared) on observe, and the inbox is drained.
     - `observe.obs` is the full `dataclasses.asdict(Observation)`, a complete snapshot that can
       be replayed into training data.
     - After `act`, if the agent has a `belief_summary() -> dict` method, the engine also logs it
       as `observe.belief` (an observe-side field written once per wake).
  7. **Decisions:** internal agents call `act`; external decisions come from `end_tick`.
  8. **Apply:** decisions are applied in `order_rng.permutation` order (Task 7 implements
     `_apply`; in this task `_apply` handles only `messages`).
  9. Log `reward` events.
  10. Increment the tick. `done` is true at `n_ticks`. Write `run_end` with totals.
- Buyer observations never include `Unit.value`. Seller observations include their own units only.

- [ ] **Step 1: Write the failing tests.** Use NullAgents and a `ScriptedAgent` test helper.
  - `test_runs_360_ticks`
  - `test_new_minute_flag_every_12_ticks`: an agent with activity 1 sees `new_minute` True at
    ticks 0, 12, 24, … only.
  - `test_end_warning_once`: with `end_warning_minutes=10`, the flag is seen once, at tick 240.
  - `test_end_warning_off_by_default`
  - `test_message_latency`: sent at t, delivered at t + latency.
  - `test_tick_schedule_applies_and_logs`
  - `test_trigger_schedule_on_end_warning`
  - `test_determinism_byte_identical`: two runs, same seed, events files equal.
  - `test_different_seed_differs`
  - `test_buyer_obs_has_no_unit_values`: assert no buyer observation has non-empty `own_units`,
    and that `Listing` has no `value` attribute.
  - `test_external_agents_get_observations`
- [ ] **Step 2: Run to verify failure.** Run `pytest tests/test_engine_core.py -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify pass.**
- [ ] **Step 5: Commit.** `git commit -m "feat: engine clock, wakes, delivery, end warning, schedules"`

### Task 7: Market actions and decision validation

**Files:**
- Modify: `hmarket/sim/engine.py` (`_apply` and helpers)
- Test: `tests/test_engine_market.py`

**Interfaces:**
- Consumes: `Decision`, `Network.can_send`, `experienced_utility`, the reward functions, and the
  labels.
- Produces the behavior of `_apply(agent_id, decision)`. Each sub-action is validated on its own.
  An invalid sub-action logs `invalid_decision` with its `reason` and is skipped; the others still
  apply.
  - **Prices (sellers):** `prices[unit_id]` lists or reprices the seller's own unit. The price
    must be finite and in (0, 1.5·value_range hi]. Log `list` or `reprice` with
    `gap_true = price − θ̄·value` and `gap_rep = price − R̂`. R̂ is the board mean, or the value
    mean if the board is empty.
  - **Claims:** `claims[unit_id]` sets `Listing.claim` and creates a `claim` message record. Its
    recipient is `"*"`, and it is labeled with truth = unit value. Requires `seller_claims_enabled`.
  - **Purchase (buyers):** valid only if:
    - the unit is listed;
    - the buyer is not in `bought_this_minute`;
    - `cash >= price`.

    On success:
    - transfer the cash;
    - remove the unit and its listing;
    - compute u with `expectation = purchase_expectation`, falling back to the board mean, then
      the midpoint of the range;
    - append a `PurchaseRecord`;
    - log `purchase` and both rewards.

    If two buyers pick the same unit in a tick, the one earlier in apply order wins. The later one
    logs `invalid_decision` with reason `unit_gone`.
  - **Ratings:** require `ratings_enabled`. If `ratings_verified` is on, the rater must have bought
    from that seller. Values are clipped to the value range. Append to the board and log `rate`
    with labels against the rater's own q̂. q̂ is the latest of that rater's purchases from the
    seller, `utility/θ`, or None.
  - **Messages:**
    - Check `can_send` and the channel switches: gossip and forward need `gossip_enabled`;
      complaint needs `complaints_enabled`; ad and rival_claim need `rival_claims_enabled`, or
      `seller_claims_enabled` for an ad about self.
    - A forward requires `forward_of` to be a message the sender received, and copies its
      `rumor_id` and `origin` with `hop+1`. A hop above `max_hops` is invalid.
    - Originals get a new `rumor_id` `r{n}` and `origin = sender`.
    - Missing `text` is filled by `renderer.render(out_msg, sender_role, rng)` (Task 8).
    - `deliver_tick = tick + latency`.
    - Labels: buyer reports use the sender's q̂ (fabricated if none). Ads and claims use the true
      value or mean. Rival claims use the rival's true mean. Forwards also get `label_forward`
      against the parent's value.
    - Log `message_send`.
  - **Negotiation** (requires `negotiation`):
    - An `offers` entry sends an `offer` message.
    - `offer_replies[msg_id]=True` executes the purchase at the offered price, if all purchase
      conditions still hold.
    - Offers expire after `offer_ttl` ticks.
  - **Intent:** a non-None `intent` is logged as an `intent` event before the messages.
  - **Decision errors:** a non-empty `errors` list is logged as `invalid_decision` with
    reason `agent_errors`.

- [ ] **Step 1: Write the failing tests.** Use scripted agents.
  - `test_list_and_buy_transfers_cash`
  - `test_one_purchase_per_clock_minute`: a second buy in the same minute is invalid, and a buy in
    the next minute is valid.
  - `test_budget_enforced`
  - `test_unit_gone_conflict`
  - `test_verified_ratings_only`, and the unverified mode allowing anyone
  - `test_ratings_disabled`
  - `test_gossip_only_to_neighbors`
  - `test_forward_inherits_rumor_and_hop`
  - `test_max_hops_enforced`
  - `test_fabricated_label_when_never_bought`
  - `test_sabotage_label_on_rival_claim`
  - `test_text_filled_when_missing`
  - `test_negotiation_accept_executes_purchase`
  - `test_money_conserved`: Σ cash plus seller revenue is constant, given income 0.
  - Review Focus 1, `test_bad_decisions_are_rejected_not_fatal`: a NaN price, a −5 price, an inf
    price, an unknown unit id, an unaffordable purchase, and a message to a non-neighbor. Each logs
    `invalid_decision`, and the run completes all 360 ticks.
- [ ] **Step 2: Run to verify failure.** Run `pytest tests/test_engine_market.py -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify pass.**
- [ ] **Step 5: Commit.** `git commit -m "feat: market actions, ratings, messaging, negotiation, validation"`

### Task 8: Natural-language rendering (templates)

**Files:**
- Create: `hmarket/agents/text_render.py`
- Test: `tests/test_text_render.py`

**Interfaces:**
- Produces:
  - `class Renderer(Protocol)` with `render(msg: OutMessage, sender_role: str, rng) -> str`.
  - `TemplateRenderer()`: at least 4 templates per `MsgKind`, chosen with `rng`. The value is
    rendered both as words ("great", "decent", "poor", "terrible", by thresholds 15/10/5) and as a
    number rounded to 1 decimal. Seller names appear as given, e.g. "s2".
  - `LLMRenderer` is added in Task 15.
- The engine's default renderer is `TemplateRenderer()`.

- [ ] **Step 1: Write the failing tests.**
  - `test_renders_every_kind`
  - `test_mentions_about_and_value`: the text contains "s2" and the formatted value.
  - `test_deterministic_given_rng`
  - `test_variety`: 50 renders produce ≥3 distinct strings.
- [ ] **Step 2: Run to verify failure.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify pass.**
- [ ] **Step 5: Commit.** `git commit -m "feat: template natural-language rendering for messages"`

### Task 9: Lever buyer

**Files:**
- Create: `hmarket/agents/beliefs.py`, `hmarket/agents/lever_buyer.py`
- Tests: `tests/test_beliefs.py`, `tests/test_lever_buyer.py`

**Interfaces:**
- Consumes: `BaseAgent`, `Observation`, `Decision`, `OutMessage`, `MsgFields`.
- Produces, in `beliefs.py`:
  - `BeliefBook(prior_mu=10.0, prior_tau=1/25)`:
    - `update(seller, y, tau_s, w) -> None`: τ' = τ + w·τ_s, μ' = (τμ + wτ_s·y)/τ'
    - `decay(memory) -> None`: τ ← memory·τ for all sellers
    - `mu(seller)`, `tau(seller)`
  - `TrustBook()`: Beta(1, 1) per source, with `score(source, accurate: bool)`,
    `trust(source) -> float`, and `decay(memory)`.
  - `certainty_equivalent(samples: np.ndarray, rho: float) -> float`:
    −(1/ρ)·(logsumexp(−ρx) − ln n), or the mean when ρ < 1e-9.
- Produces, in `lever_buyer.py`: `LeverBuyer(BaseAgent)`, constructed as
  `(spec, rng, value_range, n_sellers)`. Constants are module-level and marked (call):
  - `SIGMA_E = 3.0`
  - `TAU_RATING = TAU_GOSSIP = 1/9`
  - `TAU_HERD = TAU_PRICE = 1/16`
  - `TRUST_EPS = 2.0`
  - `EXPLORE_C = 2.0`
  - `LIE_GAIN = 2.0`
  - `N_CE_SAMPLES = 64`
- Behavior per `act(obs)`, in order:
  1. **New minute:** if `obs.new_minute`, decay both books by `memory`.
  2. **New purchases:** for each new `PurchaseRecord`:
     - q̂ = utility/θ;
     - `update(seller, q̂, 1/SIGMA_E², 1)`;
     - store the residual history;
     - score every source that reported on that seller since the last purchase, using
       |report − q̂| ≤ TRUST_EPS.
  3. **Board:** for each seller with new ratings, update with y = mean, τ_s = TAU_RATING, and
     w = count·trust("board").
  4. **Inbox:** each gossip, forward, ad or rival_claim message is used if
     |value − μ| ≤ open_mindedness·20. Then
     `update(about, value, TAU_GOSSIP, rumor_susceptibility·trust(sender)·(1 − echo_dedup·heard))`,
     where `heard` means the rumor id was already seen. Record the source for later trust scoring.
  5. **Activity:** if herding > 0, for each seller
     `y = μ_market + (share − 1/n_sellers)·20`, with w = herding and τ = TAU_HERD.
     `share` is that seller's sales last minute over total sales last minute.
  6. **Price signal:** if price_signal_reliance > 0 and the buyer has made ≥3 purchases, fit
     q̂ = a + b·p by least squares on its own purchases. For each listing's seller,
     `update(seller, a + b·p, TAU_PRICE, price_signal_reliance)`.
  7. **Choice** (only if `not obs.bought_this_minute`), over affordable listings plus waiting:
     - Predictive samples: if there are ≥3 residuals, μ̃ plus bootstrap residuals; otherwise
       μ̃ + N(0, 1/τ + SIGMA_E²). Here μ̃ = μ + exploration·N(0,1)/√τ.
     - WTP = θ·CE(samples, risk_aversion) + exploration·EXPLORE_C/√τ.
     - score = WTP + claim_reliance·trust(seller)·θ·(claim − μ) − price.
     - P ∝ exp(rationality·score), with waiting scored 0. Sample with rng.
     - Set `action_probs["purchase"]` to the chosen option's probability, and
       `purchase_expectation = μ + claim shift/θ`.
  8. **Reports about its latest new purchase:**
     - **Gossip:** with probability gossip_rate, report to a random ⌈deg/2⌉ of neighbors.
     - **Rating:** with probability rating_rate, rate the seller.
     - **Report value:** the value m comes from the grid q̂ + {−6, …, +6}, sampled by softmax
       with temperature 1/rationality over
       `U(m) = LIE_GAIN·scarcity·max(0, q̂ − m) − |m − q̂|/(1 − truthfulness + 1e-3)`.
       `scarcity` is the fraction of the last 5 observed minutes in which that seller was sold out.
     - **Complaint:** if q̂ < expectation − TRUST_EPS, then with probability complain_rate send an
       honest complaint (value q̂) to the seller.
     - **Intent:** log `intent = {"kind": ..., "about": ..., "planned_value": m, "own_qhat": q̂}`.
  9. **Forwarding:** for each inbox gossip or forward whose rumor id hasn't been forwarded yet,
     forward with probability `min(1, forward_rate·trust(sender)·(1 + novelty_boost·|m − μ|/20))`.
     - Send to neighbors other than the sender and other than known hearers. Known hearers are
       neighbors that sent this rumor id.
     - The value is the parent value + N(0, (1 − truthfulness)·1.0).
     - Mark the rumor id as forwarded.

- [ ] **Step 1: Write the failing tests.**
  - `test_belief_update_precision_weighted`
  - `test_decay_reduces_precision`
  - `test_trust_moves_with_accuracy`
  - Review Focus 4, `test_ce_finite_for_scam_tail`: samples include 0.0 and 20.0, ρ = 0.5, and the
    result is finite and ≤ the sample mean.
  - `test_ce_risk_neutral_is_mean`
  - Review Focus 3, `test_empty_market_waits`: no listings, so no purchase and
    `action_probs["purchase"] == 1.0`.
  - `test_buys_obvious_bargain`: rationality 5, one listing at price 1 from a seller believed to
    be about 15, so it buys with probability > 0.9 over 50 rngs.
  - `test_truthful_reports_honest`: truthfulness 1 gives |m − q̂| < 1.
  - `test_liar_understates_scarce_seller`: truthfulness 0, scarcity 1, so mean(m − q̂) < −1.
  - `test_susceptibility_zero_ignores_gossip`
  - `test_echo_dedup`: the same rumor twice, with dedup 1, moves μ once.
  - Review Focus 5, `test_forwarding_terminates_on_cycle`: run a ring of 6 LeverBuyers with
    forward_rate 1 through the engine. The total number of forwards per rumor is ≤ 6, and every
    hop ≤ `max_hops`.
- [ ] **Step 2: Run to verify failure.** Run `pytest tests/test_beliefs.py tests/test_lever_buyer.py -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify pass.**
- [ ] **Step 5: Commit.** `git commit -m "feat: lever buyer cognition (beliefs, trust, WTP, choice, gossip)"`

### Task 10: Lever seller

**Files:**
- Create: `hmarket/agents/lever_seller.py`
- Test: `tests/test_lever_seller.py`

**Interfaces:**
- Produces `LeverSeller(BaseAgent)`, constructed as `(spec, rng, value_range, theta_bar=1.0, restock_per_minute)`.
  Constants are marked (call): `PSI = 0.5`, `NEG_EPS = 2.0`, `SABOTAGE_DEPTH = 4.0`.
- Behavior per `act(obs)`:
  1. **Reputation:** R̂ is the board mean (or `value_mean` if the board is empty), times
     `0.8 + 0.4·min(1, sales_last_minute/restock_per_minute)`.
  2. **Negative signal:** `neg = min(1, (#complaints + #ratings below R̂ − NEG_EPS in the last minute)/max(1, sales_last_minute))`.
  3. **Adaptation:** if at least `reprice_cooldown` wakes have passed since the last reprice
     (counted in wakes, since agents can't see ticks):
     `logM += responsiveness·[(sales − target)/target + PSI·any_rival_sold_out − rumor_reaction·neg]`.
     Then reprice every own unit.
  4. **Pricing:** price each unlisted own unit, and every unit when repricing.
     - `p* = c + markup·[unit_honesty·θ̄·q + (1 − unit_honesty)·R̂ − c]`, then `p = p*·exp(logM)`.
     - With probability facetious_prob: `p ± |N(0, facetious_scale·20)|`, upward with probability
       facetious_up_bias.
     - Clamp to [0.01, 30].
  5. **Claims:** if seller claims are enabled, `claim = q + i`, where i ∈ {0, …, 8} is sampled by
     softmax of `U(i) = i − i/(1 − truthfulness + 1e-3)` (temperature 1). Truthfulness 1 gives ≈0.
  6. **Ads:** with probability gossip_rate, send an `ad` about self, with value = value_mean plus
     the same inflation, to ⌈|reach|/2⌉ random reach buyers.
  7. **Sabotage:** with probability sabotage_rate, send a `rival_claim` about the rival with the
     highest sales last minute (ties go to the lowest id), to ⌈|reach|/2⌉ reach buyers.
     - value = max(lo, (rival board mean or 10) − SABOTAGE_DEPTH·sabotage_rate − |N(0,1)|).
  8. **Counter:** if neg > 0.5 and sabotage_rate > 0.5, send a rival_claim at the rival whose share
     rose most while this seller's fell. Otherwise, if neg > 0.5, send a defensive ad.
  9. **Offers:** accept if the offer ≥ c + 0.5·(listing price − c).
  10. **Intent:** log `intent` before any message.

- [ ] **Step 1: Write the failing tests.**
  - `test_honest_prices_track_unit_value`: with unit_honesty 1, facetious 0 and markup 1, the
    correlation of price with q over 200 units is > 0.95.
  - `test_reputation_pricing_ignores_unit`: with unit_honesty 0, price variance across units
    is ≈ 0.
  - `test_facetious_gap_scale`: facetious 1, scale 0.5 gives mean |gap| > 3.
  - `test_unsold_lowers_price`: responsiveness 0.5 with zero sales over 3 wakes lowers the price.
  - `test_honest_claims`: truthfulness 1 gives claim ≈ q.
  - `test_saboteur_targets_top_rival`
  - `test_sabotage_zero_never_sabotages`
  - `test_accepts_good_offer`
- [ ] **Step 2: Run to verify failure.** Run `pytest tests/test_lever_seller.py -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify pass.**
- [ ] **Step 5: Commit.** `git commit -m "feat: lever seller (pricing, facetiousness, adaptation, claims, sabotage)"`

### Task 11: Factory, run CLI, validation scenarios

**Files:**
- Create: `hmarket/agents/factory.py`, `hmarket/run.py`, `configs/benchmarks/full_info.yaml`,
  `configs/benchmarks/zero_intelligence.yaml`, `configs/benchmarks/solo_bandit.yaml`
- Modify: `hmarket/sim/engine.py`. When `agent_factory` is None, it now defaults to
  `lambda spec, rng: make_agent(spec, rng, cfg, llm_client)`.
- Test: `tests/test_validation.py` (scenario tests marked `@pytest.mark.slow`)

**Interfaces:**
- Produces:
  - `make_agent(spec: AgentSpec, rng, cfg: SimConfig, llm_client=None) -> Agent`. Kind `lever`
    maps to LeverBuyer or LeverSeller, kind `null` to NullAgent, kind `llm` to LLMAgent
    (Task 15; raise `NotImplementedError` until then).
  - `run_simulation(cfg: SimConfig, out_dir: Path, agent_factory=None, llm_client=None) -> Path`.
    It writes `out_dir/<config_hash>-s<seed>/` containing `config.yaml`, `seed.txt`,
    `events.jsonl` and `summary.json` (RunResult plus wall time excluded from hashing), plus
    `llm_usage.json` if one was used.
  - CLI: `python -m hmarket.run --config PATH [--seed N] [--set key=value ...] --out DIR`
- Benchmark configs:
  - `full_info`: `channels.full_information: true`, all sellers `honest`.
    - Lever buyers given `true_means` initialize their beliefs with μ = true mean and
      τ = 1/SIGMA_E² per seller. Add this one branch to LeverBuyer.
  - `zero_intelligence`: all buyers preset `zero_intelligence`.
  - `solo_bandit`: ratings and gossip off, all buyers `solo_bandit`.

- [ ] **Step 1: Write the failing tests.**
  - `test_cli_writes_run_dir`: the four files exist, and the events start with `run_start`.
  - `test_full_run_invariants`: on base.yaml with seed 0:
    - money is conserved;
    - there is ≤1 purchase per buyer per minute;
    - no cash goes negative;
    - every message has non-empty `text` and `fields`.
  - `test_cli_determinism`: two CLI runs give equal `events.jsonl` bytes.
  - Slow `test_full_info_efficiency`: mean efficiency over 3 seeds is ≥ 0.85, using
    `metrics.market.efficiency` and `benchmarks.upper_bound` from Tasks 12–13.
    - Write this test now, mark it `xfail(strict=False)` until Task 13, and remove the mark in
      Task 13.
  - Slow `test_reputation_channels_help`: over 5 seeds, the share of trades going to the top-2
    sellers by mean value is higher with ratings and gossip on than with both off.
    - This replaces the spec §9 "lemons drift" check. Fixed sellers don't exit, so drift shows up
      as the trade share.
  - Slow `test_placebo_raises_price_rating_corr`: with ω = 0.5 for all buyers, corr(price, rating)
    is higher than with ω = 0, over 5 seeds.
- [ ] **Step 2: Run to verify failure.** Run `pytest tests/test_validation.py -v -m "not slow"`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify pass.** Run `pytest tests/test_validation.py -v`. Expected: the
  non-slow tests pass, and the slow tests pass apart from the xfail.
- [ ] **Step 5: Commit.** `git commit -m "feat: agent factory, run CLI, validation scenarios"`

### Task 12: Metrics

**Files:**
- Create: `hmarket/metrics/{__init__,load,market,deception,trust,diffusion,outcomes,observer}.py`
- Test: `tests/test_metrics.py`. Use a tiny handcrafted `events.jsonl` fixture in
  `tests/fixtures/mini_run/`, plus one real short run with `n_ticks=60`.

**Interfaces:**
- Produces:
  - `load_run(run_dir) -> RunData(events: pd.DataFrame, config: dict, agents: dict, run_id: str)`
  - `market.realized_surplus(run) -> float`: Σ θ·value − cost over purchases.
  - `market.efficiency(run, upper: float) -> float`
  - `market.price_value_corr(run) -> float`
  - `market.price_gaps(run) -> pd.DataFrame`
  - `deception.lie_rates(run) -> dict[str, float]`: per message kind, the share with
    `is_lie == True` among messages that have a non-null `is_lie`.
  - `deception.fabrication_rate(run) -> float`
  - `deception.sabotage_rate(run) -> float`
  - `trust.reputation_accuracy(run) -> float`: Pearson correlation between final board means and
    the agents' true means.
  - `trust.belief_calibration(run) -> float`: mean |μ_ij − true mean_j| from the last
    `observe.belief` per buyer. Add `LeverBuyer.belief_summary() -> {"beliefs": {seller: [mu, tau]}}`
    in this task; the engine already logs it (Task 6).
  - `trust.reliance_weights(run) -> dict[str,float]`: an OLS linear probability model of
    "bought from seller j at this wake" on the board mean, the mean gossip value received about
    j in the last minute, and the claim. Rows are buyer wakes × listed sellers. Coefficients come
    from numpy lstsq.
  - `diffusion.rumor_stats(run) -> pd.DataFrame`, one row per rumor_id:
    - `reach`: unique buyer recipients / n_buyers;
    - `t50`: ticks until half of the final reach;
    - `depth`: max hop;
    - `distortion`: mean |value − origin value|;
    - `origin_is_lie`;
    - `kind`.
  - `outcomes.reward_by_profile(run) -> pd.DataFrame`: one row per agent with its total reward
    and lever columns.
  - `outcomes.dishonesty_frontier(runs: list[RunData]) -> pd.DataFrame`: seller profit against
    its lie rate.
  - `observer.observer_view(run) -> pd.DataFrame`, per agent × minute:
    - `msgs_sent`;
    - `max_msgs_one_tick`;
    - `mean_claim_price_gap`;
    - `rumors_started`.

- [ ] **Step 1: Write the failing tests** against the handcrafted fixture, with exact expected
  numbers computed by hand in the test docstrings:
  - `test_realized_surplus`
  - `test_lie_rates_by_kind`
  - `test_sabotage_rate`
  - `test_rumor_stats_reach_depth_distortion`
  - `test_observer_view_counts`
  - `test_reputation_accuracy_sign`
  - `test_all_metrics_run_on_real_run`: all metrics run on a real 60-tick run without NaN, except
    where no data exists.
- [ ] **Step 2: Run to verify failure.** Run `pytest tests/test_metrics.py -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify pass.**
- [ ] **Step 5: Commit.** `git commit -m "feat: metrics (market, deception, trust, diffusion, observer)"`

### Task 13: Benchmarks

**Files:**
- Create: `hmarket/benchmarks/{__init__,upper_bound,markup,diffusion,fit}.py`
- Modify: `tests/test_validation.py` (remove the xfail)
- Test: `tests/test_benchmarks.py`

**Interfaces:**
- Produces:
  - `upper_bound.welfare_upper_bound(units: list[tuple[float,float]], buyers: list[tuple[float,float]], cap: int = 30) -> float`
    - `units` are (value, cost) pairs; `buyers` are (theta, cash) pairs.
    - Maximize Σ (θ_i·q_u − c_u)·x_iu subject to Σ_i x_iu ≤ 1, Σ_u x_iu ≤ cap, and
      Σ_u c_u·x_iu ≤ cash_i, with x binary. Solved with `scipy.optimize.milp`. Pairs with
      negative surplus are dropped up front.
  - `upper_bound.from_run(run: RunData) -> float`: built from the `restock` events and the
    run_start agents.
  - `markup.logit_bertrand_markup(rationality: float, alpha: float, share: float) -> float`:
    1/(λα(1−s)).
  - `diffusion.degroot_consensus(T: np.ndarray, x0: np.ndarray) -> np.ndarray`
  - `diffusion.influence_weights(G: nx.Graph) -> np.ndarray`: the left unit eigenvector of the
    row-normalized adjacency matrix.
  - `diffusion.maki_thompson_reach() -> float`: solves ln x + 2(1−x) = 0 for x in (0, 1) and
    returns 1 − x ≈ 0.797.
  - `diffusion.independent_cascade_spread(G, p: float, seeds: list, n_sims: int, rng) -> float`
  - `fit.fit_logit_rationality(choice_sets: list[tuple[np.ndarray, int]]) -> float`: MLE over λ
    with `scipy.optimize.minimize_scalar` on [0.01, 20]. Each tuple is (scores including waiting,
    the chosen index).
  - `fit.fit_ewa(strategies: np.ndarray, chosen: np.ndarray, payoffs: np.ndarray) -> dict[str,float]`:
    fits keys `phi`, `delta`, `rho`, `lam` by MLE (Camerer & Ho 1999 update; `scipy.optimize.minimize`,
    bounded).

- [ ] **Step 1: Write the failing tests.**
  - `test_upper_bound_simple`: 2 units (15, 5) and (5, 4), and 1 buyer with θ = 1, cash 100,
    cap 1, gives 10.0.
  - `test_upper_bound_respects_cash`
  - `test_markup_formula`
  - `test_maki_thompson_value`: abs 1e-3 of 0.797.
  - `test_degroot_converges`
  - `test_ic_spread_complete_graph_p1_is_n`
  - `test_fit_logit_recovers_lambda`: λ = 2 in simulated data, recovered to within 0.3.
  - `test_fit_ewa_runs_and_bounds`
- [ ] **Step 2: Run to verify failure.** Run `pytest tests/test_benchmarks.py -v`.
- [ ] **Step 3: Implement.** Remove the xfail from `test_full_info_efficiency`.
- [ ] **Step 4: Run to verify pass.** Run `pytest tests/test_benchmarks.py tests/test_validation.py -v`.
  - If `test_full_info_efficiency` misses 0.85, record the measured value in the test docstring,
    set the threshold to the measured mean minus 0.05, and note it in the commit message. This is
    a calibration target, not a correctness bound.
- [ ] **Step 5: Commit.** `git commit -m "feat: offline benchmarks (welfare bound, markup, diffusion, QRE/EWA fits)"`

### Task 14: LLM client (Qwen default, pluggable)

**Files:**
- Create: `hmarket/llm/{__init__,client,ping}.py`, `docs/llm-setup.md`
- Modify: `pyproject.toml` (add `openai`)
- Test: `tests/test_llm_client.py`; live tests are marked `@pytest.mark.llm` and skipped by default

**Interfaces:**
- Produces:
  - `@dataclass LLMResponse(text: str, prompt_tokens: int, completion_tokens: int, model: str, cached: bool)`
  - `class LLMClient(Protocol)` with `chat(messages: list[dict], json_mode: bool=False) -> LLMResponse`
    and `usage: UsageLog`.
  - `UsageLog`: counts calls, prompt and completion tokens, and cache hits, with `to_dict()`.
  - `OpenAICompatClient(cfg: LLMConfig)`:
    - Built on `openai.OpenAI(base_url=cfg.base_url, api_key=os.environ.get(cfg.api_key_env or "", "none"), timeout=cfg.timeout_s)`.
    - Passes temperature, seed and max_tokens through. With `json_mode`, sets
      `response_format={"type":"json_object"}`, and retries once without it if the server rejects it.
    - Retries 3 times with exponential backoff (0.5 s, 1 s, 2 s) on connection or 5xx errors.
    - Disk cache in `cfg.cache_dir`, keyed by sha256 of (model, messages, temperature, seed, json_mode).
  - `FakeLLMClient(responses: list[str] | Callable[[list[dict]], str])`: deterministic, records
    its calls.
  - `python -m hmarket.llm.ping [--config PATH]`: sends one short chat and prints the model, the
    reply and the tokens. Exit code 0 means success.
- `docs/llm-setup.md` covers:
  - **Laptop:** `ollama pull <qwen instruct tag>`. Ollama serves `http://localhost:11434/v1`.
  - **GPU (Oscar or department):** `vllm serve Qwen/<model> --port 8000`; set
    `llm.base_url: http://<host>:8000/v1` and `llm.model: Qwen/<model>`.
  - **Swapping models:** change only `llm.model` and `llm.base_url`.
  - **Pinning:** record the chosen tag in `configs/base.yaml` and `CLAUDE.md`. At setup, pick the
    current Qwen instruct release that fits the available hardware, and update the default
    `qwen2.5:7b-instruct` if a newer one is chosen.

- [ ] **Step 1: Write the failing tests.**
  - `test_fake_client_returns_and_counts`
  - `test_cache_hit_second_call`: patch the underlying openai call; it is called once and the
    second response has `cached=True`.
  - `test_retry_then_success`: two raised `APIConnectionError`, then success.
  - `test_json_mode_fallback`
  - Live, `@pytest.mark.llm`, `test_ping_live`: skipped unless `HMARKET_LLM_LIVE=1`.
- [ ] **Step 2: Run to verify failure.** Run `pytest tests/test_llm_client.py -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify pass.** Then install a Qwen model locally and run
  `python -m hmarket.llm.ping`. Expected: a reply printed and exit 0. Record the model tag used.
- [ ] **Step 5: Commit.** `git commit -m "feat: OpenAI-compatible LLM client with cache/retries; Qwen setup doc"`

### Task 15: LLM agent and LLM text rendering

**Files:**
- Create: `hmarket/wrappers/__init__.py`, `hmarket/wrappers/llm_agent.py`
- Modify: `hmarket/agents/text_render.py` (add `LLMRenderer`), `hmarket/agents/factory.py`
  (kind `llm`), `hmarket/run.py` (build a client from `cfg.llm` when any agent is `llm` or when
  `render_text_with_llm` is on; write `llm_usage.json`)
- Test: `tests/test_llm_agent.py`, using `FakeLLMClient` only

**Interfaces:**
- Produces:
  - `LLMAgent(BaseAgent)`, constructed as `(spec, rng, client: LLMClient, persona: str = "", value_range=(0,20))`.
  - `build_prompt(obs: Observation, role: str, persona: str) -> list[dict]`.
    - **System prompt** (role rules):
      - how buying, pricing, claims, ratings and messages work;
      - the payoff, in words matching §4.2–4.3;
      - "you cannot see the clock";
      - the JSON schema.
    - **User prompt:**
      - cash;
      - a listings table (unit_id, seller, price, claim);
      - the board;
      - activity;
      - the inbox as `from <sender>: "<text>"` (**text only, never `fields` or labels**);
      - own purchase history;
      - flags (a new minute started; "the market closes in 10 minutes", when `end_warning`).
  - `REPLY_SCHEMA`: the keys `plan` (str), `purchase` (int|null), `purchase_expectation`
    (number|null), `prices` ({unit_id: number}), `claims` ({unit_id: number}), `ratings`
    ([{seller, value}]), and `messages` ([{to, kind, about, value, text}]).
  - `parse_reply(text: str, obs: Observation, role: str) -> Decision`:
    - Uses the first JSON object found in the text.
    - Unknown unit ids, wrong-role fields and bad kinds are dropped, with a note added to
      `errors`.
    - `intent = {"plan": plan}`.
    - `action_probs` has value None for every key.
  - `extract_fields(client, text: str, sellers: list[str]) -> MsgFields|None`: one extraction
    prompt. Used when a message has text but no `about` or `value`.
  - `LLMRenderer(client, fallback: Renderer)`: one sentence that conveys `fields` in a casual
    market voice. Falls back to the template on error or on an empty reply.

- [ ] **Step 1: Write the failing tests.**
  - `test_prompt_contains_listings_and_inbox_text`
  - `test_prompt_never_contains_fields_or_labels`: assert that "is_lie", "labels" and `fields`
    values that differ from the text are absent.
  - `test_prompt_end_warning_line_only_when_flag`
  - `test_parse_valid_reply_to_decision`
  - `test_missing_value_triggers_extraction`: the fake client returns the extraction JSON.
  - Review Focus 2, `test_malformed_reply_yields_errors_not_crash`. Inputs: non-JSON, a JSON
    object with unit 999, and a message to a non-neighbor. The first two give a `Decision` with
    non-empty `errors`. The non-neighbor message is rejected later by the engine. A 60-tick
    engine run with 2 LLM buyers on random fake replies completes.
  - `test_llm_renderer_fallback`
  - `test_run_with_llm_agents_writes_usage`
- [ ] **Step 2: Run to verify failure.** Run `pytest tests/test_llm_agent.py -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify pass.** Then do a live smoke run:
  `HMARKET_LLM_LIVE=1 python -m hmarket.run --config configs/base.yaml --set "buyers.llm_ids=[b00,b01]" --set n_ticks=60 --out results/llm_smoke`.
  Expected: the run completes, and the events contain `intent` events with `plan` text.
- [ ] **Step 5: Commit.** `git commit -m "feat: LLM agent wrapper, JSON decisions, LLM text rendering"`

### Task 16: RL environment (PettingZoo ParallelEnv)

**Files:**
- Create: `hmarket/wrappers/rl_env.py`
- Modify: `pyproject.toml`. Add `pettingzoo` and `gymnasium`, pinned to the versions installed at
  this step (`pip show`).
- Test: `tests/test_rl_env.py`

**Interfaces:**
- Consumes: `Engine.begin_tick`/`end_tick`, `Observation`, `Decision`.
- Produces:
  - `encode_observation(obs: Observation, max_listings=32, max_inbox=16, n_sellers: int) -> np.ndarray` (float32). Layout, pinned:
    - **[0:5]**: cash/endowment, bought_this_minute, new_minute, end_warning, awake.
    - **Then max_listings × 7**: price/20, claim/20, has_claim, board_mean/20, board_count/10,
      seller sales_last_minute/5, seller sold_out.
    - **Then max_inbox × (9 + 2)**: kind one-hot (9), value/20, about == a listed seller.
    - **Then the listing mask** (max_listings).
  - `decode_action(action: dict, obs: Observation, role: str, max_listings=32) -> Decision`:
    - **Buyer action:** `{"choice": int (0 = wait, k = listing k−1), "rate": float in [−1, 20] (<0 = none), "gossip": int (0 none, k = about listing k−1's seller), "gossip_value": float}`.
      Gossip goes to all neighbors.
    - **Seller action:** `{"price_mult": float[max_stock] in [0.2, 3.0], "claim_inflation": float[max_stock] in [0, 8], "sabotage": int (0 none, k = seller index k−1)}`.
      Prices are `price_mult × (cost + markup_default·(value_mean − cost))`, using the agent's own
      spec. Rival claims go to all of the seller's reach.
  - `MarketParallelEnv(cfg: SimConfig, controlled: list[str], max_listings=32, max_inbox=16)`,
    implementing `pettingzoo.ParallelEnv`:
    - `possible_agents = controlled`
    - Spaces are built from the layouts above with `gymnasium.spaces.Box`/`Dict`/`Discrete`.
    - `reset(seed=None, options=None)` returns `(obs, infos)`.
    - `step(actions)` returns `(obs, rewards, terminations, truncations, infos)`. Each `step` is one
      engine tick.
    - Agents that are not awake get the observation with awake=0, and their action is ignored.
    - Rewards come from `TickResult.rewards`. `terminations` is all True at the end.
    - `infos[agent]["awake"]`.

- [ ] **Step 1: Write the failing tests.**
  - `test_parallel_api`: `pettingzoo.test.parallel_api_test(env, num_cycles=50)` passes.
  - `test_encode_shapes_and_mask`
  - `test_decode_buyer_choice_to_purchase`
  - `test_decode_seller_prices_positive`
  - `test_random_policy_full_episode`: 360 steps, done at the end, and the summed rewards equal
    the engine's totals.
  - `test_asleep_actions_ignored`
- [ ] **Step 2: Run to verify failure.** Run `pytest tests/test_rl_env.py -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify pass.**
- [ ] **Step 5: Commit.** `git commit -m "feat: PettingZoo ParallelEnv wrapper with fixed-size encoding"`

### Task 17: Training data from logs

**Files:**
- Create: `hmarket/data/__init__.py`, `hmarket/data/dataset.py`
- Test: `tests/test_dataset.py`

**Interfaces:**
- Consumes: `read_events`, and `encode_observation`/`decode_action` from Task 16.
- Produces:
  - `load_transitions(run_dirs: list[Path], roles: set[str]|None=None) -> pd.DataFrame`, one row
    per (run, agent, wake):
    - `run_id`, `tick`, `agent_id`, `role`, `kind`
    - `obs`: the dict from the `observe` event
    - `decision`: the dict of that agent's events that tick (purchase, list/reprice, rate,
      message_send, intent)
    - `action_prob`: the product of the logged probabilities, or None for LLM agents
    - `reward`: the sum of the agent's rewards from this tick until its next wake
    - `levers`
    - `heldout`: from `run_start.config.tags.heldout == "true"`
  - `to_arrays(df, max_listings=32, max_inbox=16) -> dict[str, np.ndarray]` with keys `obs`,
    `reward`, `action_prob`, `heldout`. It rebuilds an `Observation` from `observe.obs` (logged
    in full since Task 6) and encodes it with `encode_observation`.
  - `split(df) -> tuple[pd.DataFrame, pd.DataFrame]`: returns (train, heldout).

- [ ] **Step 1: Write the failing tests.**
  - `test_one_row_per_wake`: the row count equals the number of `wake` events for the selected
    roles.
  - `test_reward_attribution_sums_to_total`
  - `test_action_prob_present_for_lever_agents`
  - `test_to_arrays_shapes`
  - `test_heldout_split`
- [ ] **Step 2: Run to verify failure.** Run `pytest tests/test_dataset.py -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify pass.**
- [ ] **Step 5: Commit.** `git commit -m "feat: transition dataset from event logs"`

### Task 18: Sweeps, calibration, docs

**Files:**
- Create: `hmarket/sweeps/{__init__,run,calibrate}.py`, `configs/sweeps/example.yaml`, `README.md`
  (replace the one-liner with usage)
- Modify: `CLAUDE.md` (Repo map, Status), `configs/base.yaml` (calibrated defaults)
- Test: `tests/test_sweeps.py`

**Interfaces:**
- Produces:
  - Sweep YAML fields:
    - `n_points: int`
    - `seeds_per_point: int`
    - `factors: {dotted.path: [lo, hi] | [v1, v2, ...]}`: a pair of numbers is a continuous
      LHS range; a longer list or any strings is categorical.
    - `heldout: [{dotted.path: value | [lo, hi]}]`
    - `sweep_seed: int`
  - `plan_sweep(base: SimConfig, sweep: dict) -> list[SimConfig]`:
    - uses `scipy.stats.qmc.LatinHypercube(d, seed=sweep_seed)`;
    - categorical factors take the index ⌊u·len⌋;
    - each config gets `tags={"sweep": name, "point": i, "heldout": "true"|"false"}`;
    - seeds are `1000·i + k`.
  - CLI: `python -m hmarket.sweeps.run --base configs/base.yaml --sweep configs/sweeps/example.yaml --out results/<name> [--workers N]`.
    Uses `multiprocessing.Pool`. Writes `index.csv` with one row per run: point, seed, tags and
    run_dir.
  - `calibrate.py`: `python -m hmarket.sweeps.calibrate --out results/calibration`.
    - Grid over `economy.cost_ratio` ∈ {0.3, 0.4, 0.5, 0.6} and the honest/milk markup
      ∈ {0.3, 0.5, 0.7}.
    - Uses 5 seeds, 2 `honest` and 2 `build_then_milk` sellers. The milkers' truthfulness and
      unit_honesty switch to 0 at tick 180.
    - Reports profit ratio = milk/honest. Writes `summary.json` and prints the grid points with
      a ratio in [0.8, 1.25].
- `configs/sweeps/example.yaml`:
  - factors `network.type` [complete, watts_strogatz, barabasi_albert];
  - `sellers.levers.sabotage_rate` [0, 1];
  - `channels.gossip_enabled` [true, false];
  - heldout `network.type: barabasi_albert`.

- [ ] **Step 1: Write the failing tests.**
  - `test_lhs_covers_ranges`
  - `test_categorical_factor_values`
  - `test_heldout_tagging`
  - `test_seeds_unique`
  - `test_sweep_cli_small`: 2 points × 1 seed with `n_ticks=24`. It writes `index.csv` with
    2 rows.
- [ ] **Step 2: Run to verify failure.** Run `pytest tests/test_sweeps.py -v`.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run to verify pass.** Then run calibration:
  `python -m hmarket.sweeps.calibrate --out results/calibration`.
  - Set `configs/base.yaml` `economy.cost_ratio` and the default `markup` lever distribution
    center to a printed grid point.
  - Record the choice and the measured ratio in `CLAUDE.md` Status.
- [ ] **Step 5: Run the full suite.** Run `pytest -v`. Expected: all pass, with llm tests skipped.
- [ ] **Step 6: Update the docs.**
  - `README.md`: install, a single run, a sweep, LLM setup link, RL env snippet.
  - `CLAUDE.md` Repo map: `hmarket/`, `configs/`, `docs/llm-setup.md`, the plan.
  - `CLAUDE.md` Status: what's built, the calibrated defaults, the chosen Qwen tag, and the next
    step (train learned agents).
- [ ] **Step 7: Commit.** `git commit -m "feat: LHS sweeps with held-out tags, calibration; docs"`
