#!/usr/bin/env bash
#SBATCH -J study
#SBATCH -p batch
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH -o results/slurm/%x-%j.out
# A study (conditions x seeds) on CPU, then the analysis table. Submit from ~/hai-multiagent:
#   sbatch scripts/oscar/study.sbatch STUDY OUT [BASE]
#   sbatch scripts/oscar/study.sbatch configs/studies/ablation.yaml results/ablation
set -euo pipefail
source scripts/oscar/env.sh
STUDY=$1; OUT=$2; BASE=${3:-configs/base.yaml}
python -m hmarket.sweeps.study --base "$BASE" --study "$STUDY" --out "$OUT" \
    --workers "${SLURM_CPUS_PER_TASK:-1}"
python -m hmarket.analysis.table --index "$OUT/index.csv"
