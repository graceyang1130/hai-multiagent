#!/usr/bin/env bash
#SBATCH -J shopping-llm
#SBATCH -p gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 6:00:00
#SBATCH -o results/slurm/%x-%j.out
# sbatch scripts/oscar/shopping_llm.sbatch [CONFIG] [--condition NAME] [--eval-seeds SPEC] [--out DIR]
set -euo pipefail
source scripts/oscar/env.sh
source scripts/oscar/vllm.sh
CONFIG=${1:-configs/experiments/shopping_llm.yaml}
if (( $# )); then shift; fi
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    set -- --study-task "$SLURM_ARRAY_TASK_ID" "$@"
fi
start_vllm "$CONFIG"
python -m hmarket.shopping.llm_pilot --config "$CONFIG" "$@"
