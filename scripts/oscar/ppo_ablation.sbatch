#!/usr/bin/env bash
#SBATCH -J ppo-ablation
#SBATCH -p batch
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 8:00:00
#SBATCH --array=0-29%6
#SBATCH -o results/slurm/%x-%A_%a.out
# Submit from the repo root after creating results/slurm.
set -euo pipefail
source scripts/oscar/env.sh
"${PPO_PYTHON:-python}" -m hmarket.train.ablation --tasks "$SLURM_ARRAY_TASK_ID" "$@"
