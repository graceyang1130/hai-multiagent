# hai-multiagent

CSCI 1952A (Brown, Fall 2026) final project: Alex Tran, Grace Yang, Eric Wu.

**Question:** how do self-interested agents behave in a repeated buyer/seller market? How do
incentives, strategic communication (gossip, deception, sabotage) and reputation shape trust
and outcomes? Goals and sources are in [`CLAUDE.md`](CLAUDE.md) and the proposal PDF.

`hmarket` is our testbed: a deterministic market simulator. Behavior comes from tunable
**levers**, every message and trade goes into a labeled event log, and the same engine can run
rule-based, RL or LLM agents.

## Where we are (2026-11-26)

**Built, reviewed and tested** (298 tests pass, 1 live-LLM test skipped). All work lives on
branch `grace`. The latest commits are local only and haven't been pushed.

- **Engine:**
  - 30-minute runs in 5-second ticks (360);
  - at most one purchase per buyer per clock minute;
  - agents are never told the time, and an optional end warning can be turned on;
  - deterministic: the same config and seed produce a byte-identical log.
- **Lever agents:** boundedly rational buyers and sellers driven by about 30 continuous levers.
- **Communication:**
  - ratings board, gossip over a network, complaints, seller ads and rival (sabotage) claims;
  - every message has natural-language `text` plus structured `fields`.
- **Ground-truth labels:** lies, fabrications, sabotage and distortion, plus rumor provenance.
  Agents never see them.
- **Metrics and benchmarks:**
  - metrics: efficiency, deception, trust/reputation accuracy and rumor diffusion;
  - benchmarks: the welfare upper bound (MILP), Maki–Thompson/DeGroot/cascade diffusion, and
    logit-Bertrand markup;
  - fits: QRE/EWA.
- **Learned-agent plumbing:**
  - a PettingZoo env for RL;
  - an LLM agent wrapper with a pluggable OpenAI-compatible client (default Qwen via Ollama);
  - a dataset loader that turns logs into (obs, action, action_prob, reward) for training.
- **Sweeps:**
  - Latin-hypercube sweeps with held-out conditions;
  - a calibration grid that sets the defaults so honest and deceptive sellers earn comparable
    profits (ratio 1.09).

**Not done yet:**
- no study experiments have been run;
- no learned agent has been trained;
- no Qwen model is installed;
- five design decisions are open (see [Plan](#plan-to-dec-11)).

## How a run works

- **Setup:**
  - 5 sellers, each with its own value distribution: high, mid, bimodal, scam (25% duds) and low.
  - 20 buyers with tastes θ, connected on a Watts–Strogatz graph.
- **Sellers:**
  - Each seller knows its distribution *and* the value of each unit it lists. It sets prices
    from that knowledge plus its levers:
    - markup;
    - unit honesty (does price track the unit's real value?);
    - facetious pricing (random departures from what buyers expect);
    - reacting to sales and rumors.
  - It can also advertise, exaggerate or sabotage rivals.
- **Buyers:**
  - Buyers start with no knowledge of seller quality. Each keeps a belief per seller, fused from:
    - its own purchases;
    - ratings and gossip, weighted by a learned trust score per source (Beta reputation).
  - Each minute a buyer buys from one seller or waits.
  - It chooses by noisy (logit) comparison of expected value against price, plus exploration
    and herding.
- **Rewards:**
  - Buyers earn utility from what they buy (θ·quality, with optional placebo, status and
    disappointment terms) plus the money they keep.
  - Sellers earn profit.
- **Messages:**
  - Messages spread over the network with latency.
  - Lying has a cost, and levers set how often agents gossip, forward, lie or sabotage.
- **Logs:**
  - Everything is logged to `events.jsonl` with labels.
  - Metrics and the training dataset are computed from the log afterwards.

The full design (with the literature behind each choice) is in
[`docs/superpowers/specs/2026-11-25-market-simulator-design.md`](docs/superpowers/specs/2026-11-25-market-simulator-design.md).

## Finding your way around

| If you want to… | Look at |
|---|---|
| Understand the goals and conventions | `CLAUDE.md` (read first), proposal PDF, syllabus PDF |
| See why the simulator works this way | the design spec (above), `docs/lit-notes.md`, `lit/` |
| See decisions made during the build | `docs/decisions.md` (R1–R30 and parked issues) |
| Change market parameters | `configs/base.yaml` (defaults), `hmarket/sim/config.py` (schema) |
| Use or add agent personalities | `configs/presets.yaml` (honest, build_then_milk, saboteur, shader, skeptic, …) |
| See what each lever does and its range | `hmarket/sim/population.py`, spec §5.3 |
| Change how time, wakes and delivery work | `hmarket/sim/engine.py`, `hmarket/sim/world.py` |
| Change buyer or seller reasoning | `hmarket/agents/lever_buyer.py`, `lever_seller.py`, `beliefs.py` |
| Change message wording | `hmarket/agents/text_render.py` |
| Change network shapes | `hmarket/sim/network.py` (complete, ring, watts_strogatz, barabasi_albert, sbm) |
| Read or extend labels | `hmarket/events/labels.py`, `schema.py` |
| Compute results from a run | `hmarket/metrics/` (`load_run`, then market/deception/trust/diffusion/outcomes) |
| Compare against theory | `hmarket/benchmarks/`, `configs/benchmarks/` |
| Plug in an RL policy | `hmarket/wrappers/rl_env.py` |
| Plug in an LLM | `hmarket/wrappers/llm_agent.py`, `hmarket/llm/`, `docs/llm-setup.md` |
| Build training data | `hmarket/data/dataset.py` |
| Run many configs | `hmarket/sweeps/run.py`, `configs/sweeps/example.yaml` |
| Check the tests | `tests/` (`-m slow` validation scenarios, `-m llm` live LLM) |

## Usage

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/pytest                 # full suite; live LLM tests are skipped
.venv/bin/pytest -m "not slow"   # skip the slow validation scenarios
```

### A single run

```bash
python -m hmarket.run --config configs/base.yaml --seed 0 --out results/demo \
    --set channels.gossip_enabled=false n_ticks=120
```

- **`--set`:** takes dotted config paths, with values parsed as YAML.
- **Output:** `results/demo/<config_hash>-s<seed>/`, containing:
  - `config.yaml`;
  - `presets_resolved.yaml`;
  - `seed.txt`;
  - `events.jsonl`;
  - `summary.json`.
- **Hash:** it also covers `configs/presets.yaml`.
- **Re-runs:** an existing run directory is an error unless you pass `--overwrite`.
- **Analysis:** load the run with `hmarket.metrics.load_run(run_dir)`.

### A sweep

```bash
python -m hmarket.sweeps.run --base configs/base.yaml --sweep configs/sweeps/example.yaml \
    --out results/example --workers 4
```

- **Sweep YAML keys:** `n_points`, `seeds_per_point`, `sweep_seed`, `factors` and `heldout`.
- **`factors`:** `path: [lo, hi]` is a continuous range. A longer list, or one of strings or
  booleans, is categorical.
- **`heldout`:** runs that match are tagged `heldout: "true"` and are excluded from training by
  `hmarket.data.dataset.split`.
- **Seeds:** point `i`, seed `k` uses seed `1000*i + k`.
- **Index:** `index.csv` lists every run.

To recalibrate the defaults, run this. Use a fresh `--out`, because there's no `--overwrite` yet.

```bash
python -m hmarket.sweeps.calibrate --out results/calibration2 --workers 4
```

### LLM agents

- **Setup:** see [`docs/llm-setup.md`](docs/llm-setup.md) (Ollama on a laptop, vLLM on Oscar,
  and `python -m hmarket.llm.ping`).
- **Enable:** set `buyers.kind: llm` / `sellers.kind: llm`, or list ids in `buyers.llm_ids` /
  `sellers.llm_ids`.
- **Change model:** set `llm.model` and `llm.base_url`.

### RL environment

```python
from hmarket.sim.config import load_config
from hmarket.wrappers.rl_env import MarketParallelEnv

env = MarketParallelEnv(load_config("configs/base.yaml"), controlled=["b00", "s0"])
obs, infos = env.reset(seed=0)
while env.agents:
    actions = {a: env.action_space(a).sample() for a in env.agents}
    obs, rewards, terminations, truncations, infos = env.step(actions)
```

- **Uncontrolled agents** are default lever agents.
- **Training data:** `hmarket.data.dataset.load_transitions(run_dirs)` gives one row per (run,
  agent, wake). `to_arrays(df)` encodes `obs`, `reward`, `heldout`, the env `action` and
  `action_prob`.
- **`action_prob`** is the probability of the agent's own logged stochastic draws, not of the
  encoded action. LLM agents log none (NaN).

## Direction

Our three focus areas, from the team's brainstorm, and the experiments the testbed is built for:

1. **Information diffusion and network structure.**
   - How fast and how far true and false rumors spread on complete, small-world, scale-free
     and community graphs.
   - Whether reputation stays accurate when gossip is distorted.
   - Compare against Maki–Thompson, DeGroot and cascade predictions.
2. **Facetious activity still leaves signals.**
   - When sellers price facetiously or exaggerate, can buyers or an observer still detect it?
     Signals include price–value gaps, claim inflation, timing and message features, and the
     labels let us score detection.
3. **Adversarial communication.**
   - Sabotage and fabricated reports:
     - how much they pay off;
     - how trust weighting resists them;
     - where the profit-versus-dishonesty frontier sits.

At the agent stage, we swap separately trained agents (RL policies or prompted Qwen agents) into
the same market. We then compare them with lever agents and with each other across settings. The
training data comes from lever-agent sweeps with held-out conditions, so we can test
generalization.

## Plan to Dec 11

The dates are a proposal for the team to adjust. The presentation is on Dec 8 or 10, and the
4-page AAAI paper is due **Fri Dec 11**.

1. **Settle the open decisions (by ~Nov 29).** Each one changes experiment results, so we settle
   them before running sweeps. Details are in `CLAUDE.md` under "Decisions needed before
   experiments".
   - *Supply/demand:* defaults sell 96–98% of stock, so reputation barely shifts trade share.
     Options: give buyers more cash or income, or have sellers stock less.
   - *Seller message flood:* about 87% of a buyer's inbox is seller ads and sabotage claims.
     Options: lower the default rates or cap them.
   - *Money valuation:* buyers choose as if money is linear, but rewards use CARA. Pick one rule
     and use it for both.
   - *Run length:* the run length is fixed at 360 ticks, so learned agents could learn when the
     run ends. Decide whether to randomize it.
   - *Qwen:* install a model and pin its tag.
2. **Re-verify (~Nov 30).**
   - Rerun calibration and the validation suite on the new defaults.
3. **Baseline and ablations with lever agents (Milestone 4, ~Dec 1–3).**
   - Start with no communication.
   - Add channels one at a time: own history, then ratings and gossip, then misleading
     reports, sabotage and seller adaptation.
   - Then run the focus-area sweeps (network type × gossip/sabotage levers).
4. **Learned agents (Milestone 3, ~Dec 1–5, in parallel).**
   - LLM agents (Qwen) on a small population.
   - RL or imitation agents trained on the sweep dataset, evaluated on held-out conditions.
   - Choose compute (laptop, CS cluster or Oscar).
5. **Analysis, figures and talk (~Dec 5–8).** Then the paper (~Dec 9–11).

Known caveats to report or fix:
- full-information efficiency is 0.743 against the MILP bound, so also report
  `efficiency_vs_full_info`;
- the placebo validation test has a thin margin;
- minor parked issues are listed in `docs/decisions.md`.
