# hai-multiagent

Trust, reputation and communication in agent-to-agent simulated marketplaces. `hmarket` is a
lever-driven buyer/seller market simulator (gossip, deception, sabotage, network diffusion) with
a canonical event log, metrics, offline benchmarks, LHS sweeps, and wrappers for RL and LLM
agents. Design: `docs/superpowers/specs/2026-11-25-market-simulator-design.md`.

## Install

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest                 # full suite; live LLM tests are skipped
.venv/bin/pytest -m "not slow"   # skip the slow validation scenarios
```

## A single run

```bash
python -m hmarket.run --config configs/base.yaml --seed 0 --out results/demo \
    --set channels.gossip_enabled=false n_ticks=120
```

`--set` takes dotted config paths (values parsed as YAML). The run directory
`results/demo/<config_hash>-s<seed>/` holds `config.yaml`, `presets_resolved.yaml` (the presets
used), `seed.txt`, `events.jsonl` (byte-identical for the same config and seed) and `summary.json`.
The hash also covers `configs/presets.yaml`. An existing run directory is an error unless
`--overwrite`. Load it for analysis with
`hmarket.metrics.load_run(run_dir)`; see `hmarket/metrics/` and `hmarket/benchmarks/`.
Benchmark configs live in `configs/benchmarks/`; seller and buyer presets in `configs/presets.yaml`.

## A sweep

```bash
python -m hmarket.sweeps.run --base configs/base.yaml --sweep configs/sweeps/example.yaml \
    --out results/example --workers 4
```

A sweep YAML has `n_points`, `seeds_per_point`, `sweep_seed`, `factors` (`dotted.path: [lo, hi]`
is a continuous Latin-hypercube range; a longer list, or strings/booleans, is categorical) and
`heldout` (conditions; matching runs are tagged `heldout: "true"` and excluded from training by
`hmarket.data.dataset.split`). Point `i`, seed `k` runs with seed `1000*i + k`. `index.csv` lists
point, seed, tags and run directory for every run.

Calibration (honest vs build-then-milk seller profits over cost ratio x markup):

```bash
python -m hmarket.sweeps.calibrate --out results/calibration --workers 4
```

## LLM agents

Setup (Ollama on a laptop, vLLM on a GPU node), model pinning and a connection check:
[`docs/llm-setup.md`](docs/llm-setup.md). Make agents LLM-driven with `buyers.kind: llm` /
`sellers.kind: llm` or by listing ids in `buyers.llm_ids` / `sellers.llm_ids`.

## RL environment

```python
from hmarket.sim.config import load_config
from hmarket.wrappers.rl_env import MarketParallelEnv

env = MarketParallelEnv(load_config("configs/base.yaml"), controlled=["b00", "s0"])
obs, infos = env.reset(seed=0)
while env.agents:
    actions = {a: env.action_space(a).sample() for a in env.agents}
    obs, rewards, terminations, truncations, infos = env.step(actions)
```

`MarketParallelEnv` is a PettingZoo `ParallelEnv`; uncontrolled agents are the default lever
agents. Training data from event logs: `hmarket.data.dataset.load_transitions(run_dirs)` gives
one row per (run, agent, wake); `to_arrays(df)` encodes `obs`, `reward`, `heldout`, the env
`action` re-encoded from the logged decision events (`encode_action`, the inverse of the env's
action decoding) and `action_prob`. `action_prob` is the probability the agent's own policy gave
to the stochastic draws it logged that wake: for lever buyers only the purchase-or-wait choice,
for lever sellers the product of their logged draws (see `hmarket/agents/lever_seller.py`); it is
not the probability of the encoded `action`. LLM agents log none (NaN).
