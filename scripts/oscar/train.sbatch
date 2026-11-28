#!/usr/bin/env bash
#SBATCH -J ppo
#SBATCH -p batch
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 8:00:00
#SBATCH --array=0-4
#SBATCH -o results/slurm/%x-%A_%a.out
# PPO for one learned agent, one array task per training seed, then paired evaluation on
# held-out seeds 100..119. Submit from ~/hai-multiagent:
#   sbatch scripts/oscar/train.sbatch NAME [CONFIG] [AGENT] [STEPS] [INIT]
#   sbatch scripts/oscar/train.sbatch buyer_1m configs/train/buyer.yaml b00 1000000 results/train/bc/model.zip
# Task i writes results/train/NAME/seed<i>/{ppo,eval}. Change seeds with --array (e.g. --array=0-9).
set -euo pipefail
source scripts/oscar/env.sh
NAME=$1; CONFIG=${2:-configs/train/buyer.yaml}; AGENT=${3:-b00}; STEPS=${4:-1000000}; INIT=${5:-}
SEED=${SLURM_ARRAY_TASK_ID:-0}
OUT=results/train/$NAME/seed$SEED
python -m hmarket.train.ppo --config "$CONFIG" --agent "$AGENT" --steps "$STEPS" --seed "$SEED" \
    --out "$OUT/ppo" ${INIT:+--init "$INIT"}
python -m hmarket.train.evaluate --model "$OUT/ppo/model.zip" --agent "$AGENT" --config "$CONFIG" \
    --seeds 100..119 --out "$OUT/eval"
