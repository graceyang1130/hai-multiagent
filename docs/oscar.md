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
  turns `results/` into a link to `~/scratch/hai-results`.
- **Storage:**

  | Location | Quota | Notes |
  |---|---|---|
  | Home | 20 GB (account form; the docs say 100 GB) | Snapshots kept; the venv lives here |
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

Chain jobs with `--dependency=afterok:<jobid>`. Watch them with `myq` (or `squeue -u $USER`),
and cancel with `scancel <jobid>`.

Bring results back to the laptop with `scripts/oscar/pull.sh [SUBDIR]`. It copies everything
except event logs.

Timing: 20k PPO steps took about 100 s on a laptop. A 2,048-step job plus a 20-seed evaluation
took about 90 s.

## 5. LLM jobs

- **Ollama module:** CCV provides `module load ollama`, with shared models in
  `/oscar/data/shared/ollama_models`.
- **Ports:** `llm_study.sbatch` starts the server on a free port and points the client at it
  with `HMARKET_LLM_BASE_URL`. That variable only moves the transport, so config hashes and cache
  keys are unchanged.
- **Check the model first:** before the first LLM study, check that the shared folder has the
  model:

  ```bash
  ssh oscar 'module load ollama && OLLAMA_MODELS=/oscar/data/shared/ollama_models ollama list'
  ```

  The listing needs a running server. If it errors, run it inside
  `interact -q gpu -g 1 -t 0:30:00` after starting `ollama serve &`.
- **If the model is missing:** pull it into your own folder from a GPU interactive session:

  ```bash
  export OLLAMA_MODELS=~/ollama_models
  ollama serve &
  ollama pull qwen2.5:7b-instruct
  ```

  Then submit with `OLLAMA_MODELS=~/ollama_models sbatch --export=ALL ...`.

## 6. Runbook: first session after the account is approved

Status as of 2026-11-27: the account for `gyyang` is requested (Exploratory without PI) and not
yet approved. Nothing has run on Oscar yet.

0. **Connection:** the user runs `ssh -fN oscar` in their own terminal (password + Duo).
   `ssh -O check oscar` should say `Master running`. If not, ask; don't retry blindly.
1. **Setup:** run `scripts/oscar/sync.sh`, then `ssh oscar 'bash hai-multiagent/scripts/oscar/setup.sh'`.
   - If `pip install --user uv` or uv's Python download fails, fall back to
     `module load miniforge3/25.3.0-3` with a Python 3.13 conda env, then edit `setup.sh`.
   - If home is near its 20 GB quota (`checkquota`), move `.venv` to scratch and symlink it.
2. **Smoke on the debug queues.** Command-line flags override `#SBATCH`.
   ```bash
   ssh oscar 'cd hai-multiagent && sbatch -p debug -c 4 -t 0:20:00 -o results/slurm/%x-%j.out --wrap "source scripts/oscar/env.sh && pytest -q -m \"not slow\""'
   ssh oscar 'cd hai-multiagent && sbatch -p debug -t 0:15:00 --array=0 scripts/oscar/train.sbatch oscar_smoke configs/train/buyer.yaml b00 2048'
   ```
   Expect about 350 passed, then `results/train/oscar_smoke/seed0/eval/eval_summary.json`.
   Note the wall time per 2,048 PPO steps, to size the real runs.
3. **Models:** in `interact -q gpu-debug -g 1 -t 0:20:00`, or the `gpu` queue, run
   `module load ollama`, then `OLLAMA_MODELS=/oscar/data/shared/ollama_models ollama serve &`,
   then `ollama list`. Record whether `qwen2.5:7b-instruct` is there, or the closest Qwen tag, in
   CLAUDE.md (the Qwen line) and `docs/llm-setup.md`. If it's missing, pull it into
   `~/scratch/ollama_models` (section 5).
4. **Real runs.** Chain them with `--dependency=afterok:<id>`.
   1. Ablation study (6 rungs x 10 seeds):
      `sbatch scripts/oscar/study.sbatch configs/studies/ablation.yaml results/ablation`.
   2. BC on the ablation logs (the `--wrap` command in section 4).
   3. PPO, 5 seeds:
      `sbatch scripts/oscar/train.sbatch buyer_1m configs/train/buyer.yaml b00 1000000 results/train/bc/model.zip`.
      Set `-t` from the step-2 timing, plus about 50% headroom.
   4. Focus sweeps, 20 points x 3 seeds each: `diffusion`, `facetious` and `adversarial` via
      `--wrap` (section 4).
   5. LLM study once step 3 is settled:
      `sbatch scripts/oscar/llm_study.sbatch configs/studies/llm_small.yaml results/llm_small qwen2.5:7b-instruct`.
5. **Afterwards:** run `scripts/oscar/pull.sh <subdir>` for each output. Put the numbers in
   README "Where we are" and update CLAUDE.md Status. Fix anything in `scripts/oscar/` that broke
   on the real cluster, and note it here.
