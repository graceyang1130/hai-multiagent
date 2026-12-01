# Running on Oscar (Brown CCV)

The plan: simulations, studies and PPO run on CPU (`batch` partition). Only LLM studies need a
GPU (`gpu` partition, Ollama). Code is copied from a laptop checkout with `rsync`, not cloned,
because the GitHub repo is private. Results go to scratch, and summaries are pulled back.

## 1. Account (once per person)

- **Request:** each teammate submits the
  [Oscar account form](https://brown.co1.qualtrics.com/jfe/form/SV_0GtBE8kWJpmeG4B) and picks
  **Exploratory Account without PI** (free). "With PI" adds a data directory but needs a faculty
  sponsor; we don't need one. The form includes a data-security attestation. CCV doesn't
  publish an approval time.
- **Limits** (from the account form, November 2026):

  | Partition | Cores | Memory | GPUs | Walltime |
  |---|---|---|---|---|
  | `batch` | 64 | 492 GB | none | 48 h |
  | `gpu` | 4 | 192 GB | 2 std (Quadro RTX or lower) | 48 h at full use |

  GPU use draws on a fixed GPU-minute budget, so a job using fewer GPUs can run longer. There
  is also a cap of 1,000 pending or running jobs.

## 2. Connecting

- **Host:** `ssh.ccv.brown.edu` takes your Brown password plus Duo, from any network. SSH keys
  skip Duo only on campus or VPN, through `sshcampus.ccv.brown.edu`.
- **Browser:** [ood.ccv.brown.edu](https://ood.ccv.brown.edu) offers files, a shell and Jupyter.
- **Shared connection:** `~/.ssh/config` needs this entry (replace the username):

```
Host oscar
    HostName ssh.ccv.brown.edu
    User <brown-username>
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h-%p
    ControlPersist 12h
    ServerAliveInterval 15
    ServerAliveCountMax 20
```

Once per working session, run this in your own terminal:

```bash
ssh -fN oscar        # Brown password + Duo; then `ssh oscar ...`, rsync and Claude reuse it
ssh -O check oscar   # is it open?
ssh -O exit oscar    # close it
```

## 3. Setup (once)

```bash
scripts/oscar/sync.sh                                   # laptop -> oscar:~/hai-multiagent
ssh oscar 'bash hai-multiagent/scripts/oscar/setup.sh'  # uv, Python 3.13 venv, results -> scratch
```

- **Re-sync** after every code change. `sync.sh` copies tracked files as they are in the working
  tree.
- **Setup** installs `uv` with `pip --user`, then builds `.venv` with the `dev,train` extras. It
  turns `results/` into a link to `~/scratch/hai-results`. It worked unchanged on 2026-11-30
  (login nodes have Python 3.9; uv downloads 3.13).
- **Storage:**

  | Location | Quota | Notes |
  |---|---|---|
  | Home | 100 GB soft, 125 GB hard (`checkquota`, 2026-11-30) | Snapshots kept; the venv (5.5 GB) lives here |
  | Scratch | 512 GB soft | Files not read in 30 days may be deleted |

  Pull anything worth keeping. Check usage with `checkquota`.

## 4. Jobs

Submit from `~/hai-multiagent` (`ssh oscar 'cd hai-multiagent && sbatch ...'`). Logs go to
`results/slurm/`.

| Script | Partition | What it runs |
|---|---|---|
| `study.sbatch STUDY OUT [BASE]` | batch, 16 cores | `sweeps.study` then `analysis.table` |
| `train.sbatch NAME [CONFIG] [AGENT] [STEPS] [INIT]` | batch, 2 cores, array 0-4 | PPO seed = array index, then evaluate on seeds 100..119 |
| `llm_study.sbatch [STUDY] [OUT] [MODEL] [BASE]` | gpu, 1 GPU | Ollama in-job, `OUT/base.yaml` with `llm.model`, ping, study, table |
| `submit_all.sh` (run with `bash`, not `sbatch`) | n/a | Submits the original real runs (section 6, first table) with dependencies; prints job ids |

Sweeps, calibration and BC have no script of their own; use `--wrap`:

```bash
sbatch -c 16 -t 4:00:00 -o results/slurm/%x-%j.out \
    --wrap 'source scripts/oscar/env.sh && python -m hmarket.sweeps.run --base configs/base.yaml --sweep configs/sweeps/diffusion.yaml --out results/diffusion --workers 16'
```

Typical training pipeline:

```bash
sbatch scripts/oscar/study.sbatch configs/studies/ablation.yaml results/ablation
sbatch -c 4 -t 2:00:00 -o results/slurm/%x-%j.out --wrap 'source scripts/oscar/env.sh && python -m hmarket.train.bc --runs results/ablation/index.csv --role buyer --config configs/train/buyer.yaml --out results/train/bc'
sbatch scripts/oscar/train.sbatch buyer_1m configs/train/buyer.yaml b00 1000000 results/train/bc/model.zip
```

Operational notes:

- **Multi-line commands:** sent as `ssh oscar '...'` from Claude's shell, newlines arrive collapsed
  into spaces (a `W=...` assignment then expanded empty; job 9815692 ran system Python and failed
  with "No module named numpy"). Put multi-line scripts in a file, `scp` it, then run it, or keep
  remote commands on one line joined with `&&` or `;`.
- **Connection drops:** on 2026-11-30 ~19:00 EST the ssh master died and new connections were
  refused ("Connection refused" on port 22). Jobs keep running. Wait and retry, check
  `nc -vz ssh.ccv.brown.edu 22`, use Open OnDemand (https://ood.ccv.brown.edu) for a shell,
  `sshcampus.ccv.brown.edu` on campus or VPN, then support@ccv.brown.edu.
- **Queue wait:** 32-core jobs can queue for hours when the cluster is busy; 8-core jobs started
  within ~15 min. Ask for 8 cores unless the study needs more.

Chain jobs with `--dependency=afterok:<jobid>`. Watch them with `myq` (or `squeue -u $USER`),
and cancel with `scancel <jobid>`.

Bring results back to the laptop with `scripts/oscar/pull.sh [SUBDIR]`. It copies everything
except event logs.

Timing on Oscar (2026-11-30, Xeon Platinum 8268, 1 thread): PPO runs at about 64 steps/s
(2,048 steps in 32 s; the laptop is about 3x faster), so 1M steps is about 4.3 h. The 20-seed
evaluation takes about 4 min. The non-slow test suite takes 2 min on 4 cores.

Queues: `debug` has only two nodes and was blocked for hours on 2026-11-30 (estimated start 18:41
for a 13:45 submit), while small `batch` jobs started within a minute. Use `-p batch` with a
short `-t` for smoke tests (expect 350 passed, then an `eval_summary.json`):

```bash
ssh oscar 'cd hai-multiagent && sbatch -p batch -c 4 -t 0:20:00 -J pytest -o results/slurm/%x-%j.out --wrap "source scripts/oscar/env.sh && pytest -q -m \"not slow\""'
ssh oscar 'cd hai-multiagent && sbatch -p batch -t 0:15:00 --array=0 scripts/oscar/train.sbatch oscar_smoke configs/train/buyer.yaml b00 2048'
```

## 5. LLM jobs

- **Ollama module:** CCV provides `module load ollama` (default `ollama/0.32.14-etiz`, which the
  job script pins), with shared models in `/oscar/data/shared/ollama_models`. Don't pipe
  `module load` (`| tail`): that runs it in a subshell and nothing stays loaded. Lmod is not
  `set -u` safe, so the job script wraps it in `set +u` / `set -u`.
- **Our model:** the shared folder has no `qwen2.5` instruct tags (2026-11-30: `qwen2.5-coder`,
  `qwen2.5vl`, `qwen3`, `qwen3.5`, `qwen3.6`, `qwen3.8`). `qwen2.5:7b-instruct` was pulled into
  `~/scratch/ollama_models`, the job script's default `OLLAMA_MODELS`. Scratch deletes files not
  read in 30 days; re-pull with the batch job below if it disappears. To see what is there
  without a server: `ls ~/scratch/ollama_models/manifests/registry.ollama.ai/library/*`.
- **Ports:** `llm_study.sbatch` starts the server on a free port and points the client at it
  with `HMARKET_LLM_BASE_URL`. That variable only moves the transport, so config hashes and cache
  keys are unchanged.
- **Pulling a model:** compute nodes reach the Ollama registry, so pull from a small CPU job
  (took 2 min for 4.7 GB):

  ```bash
  sbatch -p batch -c 2 --mem=4G -t 1:00:00 -J ollama-pull -o results/slurm/%x-%j.out --wrap \
    'module load ollama; export OLLAMA_MODELS=$HOME/scratch/ollama_models OLLAMA_HOST=127.0.0.1:$((20000 + RANDOM % 20000)); ollama serve >/dev/null 2>&1 & sleep 5; ollama pull qwen2.5:7b-instruct; ollama list; kill %1'
  ```
- **Timeouts:** a rerun of a timed-out LLM study needs `OVERWRITE=1`
  (`sbatch --export=ALL,OVERWRITE=1 scripts/oscar/llm_study.sbatch ...`); finished calls replay
  from `.llm_cache`.

## 6. Runs

First session (2026-11-30): connection, setup, smoke (on `batch`, see section 4) and model pull
all worked; fixes are in `llm_study.sbatch` (model folder, pinned module, `set -u`, 6 h,
`OVERWRITE`) and the new `submit_all.sh`.

**Submitted 2026-11-30 ~14:00 EST** with `submit_all.sh`:

| Job | Id | Depends on | Limit | Output | State (2026-11-30 13:56 EST) |
|---|---|---|---|---|---|
| ablation (6 rungs x 10 seeds) | 9807317 | none | 4 h | `results/ablation` | done, 56 s; pulled |
| BC (buyer, ablation logs) | 9807318 | afterok ablation | 2 h | `results/train/bc` | done, 2.5 min |
| PPO buyer_1m, seeds 0-4 | 9807319_[0-4] | afterok BC | 7 h | `results/train/buyer_1m/seed*` | started 13:54; expect ~18:20 |
| sweep diffusion (20 x 3) | 9807320 | none | 3 h | `results/diffusion` | done, 70 s; pulled |
| sweep facetious (20 x 3) | 9807321 | none | 3 h | `results/facetious` | done, 64 s; pulled |
| sweep adversarial (20 x 3) | 9807322 | none | 3 h | `results/adversarial` | done, 51 s; pulled |
| LLM study llm_small (qwen2.5:7b-instruct) | 9807323 | none | 6 h | `results/llm_small` | done, 24 min, 211 LLM calls; pulled |

CPU studies and sweeps take about a minute on 16 cores, so `study.sbatch`'s 4 h limit is far more
than needed. BC: val_acc 0.874 vs majority baseline 0.876, so the BC init is no better than
always predicting the most common action.

**Submitted 2026-11-30 ~16:40 EST** (32 cores, 64 GB, 2 h each; R39 labels):

| Job | Id | State | Output |
|---|---|---|---|
| ablation_200 (6 x 200) | 9811816 | done, 12 min; pulled | `results/ablation_200` |
| diffusion_200 (200 x 3) | 9811817 | done, 8 min; pulled | `results/diffusion_200` |
| facetious_200 (200 x 3) | 9811818 | done, 7 min; pulled | `results/facetious_200` |
| adversarial_200 (200 x 3) | 9811819 | done; pulled | `results/adversarial_200` |

Later 2026-11-30:

| Job | Id | State | Output |
|---|---|---|---|
| r4_split (200 seeds) | 9815806 | done, 20 min (resubmitted at 8 cores after a 32-core job queued for hours); pulled | `results/r4_split` |
| retable of ablation_200 + diffusion_200 (demand metrics) | 9815807 | done; pulled | `results/ablation_200`, `results/diffusion_200` |
| PPO buyer_1m seeds 2, 3 | 9807319_[2,3] | done (~4 h 20 min each); results not pulled | `results/train/buyer_1m/seed{2,3}` |
| PPO buyer_1m seeds 0, 1, 4 | 9807319_[0,1,4] | still running when the connection dropped | `results/train/buyer_1m/seed{0,1,4}` |
| PPO seller_s3_1m (s3 = scam seller, 25% duds) | 9815693_[0-4] | submitted ~17:50 EST, 10 h limit; expect ~00:15 | `results/train/seller_s3_1m` |
| PPO seller_s0_1m (s0 = high-quality seller) | 9815694_[0-4] | same | `results/train/seller_s0_1m` |

Seller PPO is from scratch (no BC), 1M steps each; it ran at ~140 steps/s on the laptop (buyer
~200), so ~6 h on Oscar. `adversarial_200` (600 runs) showed no sabotage or skepticism effect on
buyer surplus or seller profit.

Login node `login010` twice answered every command with `No user exists for uid 140626494` (CCV
side). Fix: `ssh -O exit oscar; ssh -fN oscar` (user) to get a fresh session.

**Trust runs (not yet run).** The seller PPO runs are already submitted (table above); do not
add another s0 run. Remaining:

```bash
# LLM trust study on 7B (6 h limit; 1 GPU)
sbatch scripts/oscar/llm_study.sbatch configs/studies/llm_trust.yaml results/llm_trust qwen2.5:7b-instruct
# PPO buyer in the milk and smear markets: evaluate a trained model with the mix overridden
# (--set takes dotted key=value pairs, values parsed as YAML; each copies trust_mix's cell:
# fixed markup/facetious/sabotage levers so only the attack differs, milk switch at tick 90)
python -m hmarket.train.evaluate --model results/train/buyer_1m/seed2/ppo/model.zip --agent b00 \
    --config configs/train/buyer.yaml --seeds 100..119 --out results/train/buyer_1m/seed2/eval_milk \
    --set 'sellers.levers.markup={dist: fixed, value: 0.5}' 'sellers.levers.facetious_prob={dist: fixed, value: 0}' \
    'sellers.levers.sabotage_rate={dist: fixed, value: 0}' 'sellers.presets=[build_then_milk, build_then_milk, honest, honest, honest]' \
    'schedules=[{target: "preset:build_then_milk", lever: truthfulness, value: 0.0, at_tick: 90}, {target: "preset:build_then_milk", lever: unit_honesty, value: 0.0, at_tick: 90}]'
python -m hmarket.train.evaluate --model results/train/buyer_1m/seed2/ppo/model.zip --agent b00 \
    --config configs/train/buyer.yaml --seeds 100..119 --out results/train/buyer_1m/seed2/eval_smear \
    --set 'sellers.levers.markup={dist: fixed, value: 0.5}' 'sellers.levers.facetious_prob={dist: fixed, value: 0}' \
    'sellers.levers.sabotage_rate={dist: fixed, value: 0}' 'sellers.presets=[honest, honest, honest, saboteur, saboteur]' 'schedules=[]'
```

Wrap each `evaluate` in `sbatch -p batch -c 2 -t 0:30:00 --wrap 'source scripts/oscar/env.sh && ...'`
(about 4 min per 20-seed evaluation). To train a buyer against a different mix, pass a config copy
to `train.sbatch` (`sbatch scripts/oscar/train.sbatch NAME CONFIG b00 1000000`).

**Next session:**
1. `ssh -fN oscar` (user), then `ssh oscar 'sacct -X -u $USER -S 2026-11-30 -o JobID,JobName,State,Elapsed'`.
2. For each failure: read `results/slurm/<name>-<id>.out`, fix, re-sync, resubmit that job only.
3. `scripts/oscar/pull.sh <subdir>` for each output above, including `train/buyer_1m` (seeds 0-4),
   `train/seller_s3_1m` and `train/seller_s0_1m`, then run the trust runs above. Put the numbers in README "Where we
   are" and update CLAUDE.md Status.
4. To redo everything from scratch: `ssh oscar 'cd hai-multiagent && bash scripts/oscar/submit_all.sh'`.
