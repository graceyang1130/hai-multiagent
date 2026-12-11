#!/usr/bin/env bash
#SBATCH -J shopping-lists
#SBATCH -p batch
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 18:00:00
#SBATCH --array=0-4
#SBATCH -o results/slurm/%x-%A_%a.out
# Submit from the repo root after creating results/slurm.
set -euo pipefail
source scripts/oscar/env.sh
CONDITION=${1:?usage: sbatch scripts/oscar/shopping_lists.sbatch CONDITION --config CONFIG [study flags]}
shift
exec "${PPO_PYTHON:-python}" -m hmarket.shopping.study --condition "$CONDITION" \
    --seed "$SLURM_ARRAY_TASK_ID" "$@"
