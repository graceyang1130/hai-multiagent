#!/usr/bin/env bash
#SBATCH -J ippo-cross-play
#SBATCH -p batch
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 0:45:00
#SBATCH --array=0-4
#SBATCH -o results/slurm/%x-%A_%a.out
set -euo pipefail
source scripts/oscar/env.sh
condition=$1
shift
python -m hmarket.train.cross_play "$condition" --seed "$SLURM_ARRAY_TASK_ID" "$@"
