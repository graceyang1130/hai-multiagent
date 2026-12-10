#!/usr/bin/env bash
#SBATCH -J ippo-ablation
#SBATCH -p batch
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 18:00:00
#SBATCH --array=0-4
#SBATCH -o results/slurm/%x-%A_%a.out
set -euo pipefail
source scripts/oscar/env.sh
CONDITION=$1
shift
"${PPO_PYTHON:-python}" -m hmarket.train.ippo --condition "$CONDITION" \
    --seed "$SLURM_ARRAY_TASK_ID" "$@"
