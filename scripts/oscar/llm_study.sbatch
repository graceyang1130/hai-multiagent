#!/usr/bin/env bash
#SBATCH -J llm-study
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 6:00:00
#SBATCH -o results/slurm/%x-%j.out
# An LLM study on one GPU: starts Ollama on a free port in this job, writes OUT/base.yaml (the
# base config with llm.model = MODEL), pings, runs the study, then the analysis table.
# Submit from ~/hai-multiagent:
#   sbatch scripts/oscar/llm_study.sbatch [STUDY] [OUT] [MODEL] [BASE]
# A rerun after a timeout needs OVERWRITE=1 (sbatch --export=ALL,OVERWRITE=1 ...): finished calls
# replay from .llm_cache, so overwriting the partial run directories is cheap.
# Models come from $OLLAMA_MODELS (default: ~/scratch/ollama_models, where qwen2.5:7b-instruct
# was pulled; CCV's shared /oscar/data/shared/ollama_models has no qwen2.5 instruct tags).
set -euo pipefail
source scripts/oscar/env.sh
STUDY=${1:-configs/studies/llm_small.yaml}; OUT=${2:-results/llm_small}
MODEL=${3:-qwen2.5:7b-instruct}; BASE=${4:-configs/experiments/llm_small.yaml}
source scripts/oscar/ollama.sh
start_ollama "$MODEL"
mkdir -p "$OUT"
python - "$BASE" "$MODEL" "$OUT/base.yaml" <<'PY'
import sys, yaml
src, model, dst = sys.argv[1:]
d = yaml.safe_load(open(src)) or {}
d.setdefault("llm", {})["model"] = model
yaml.safe_dump(d, open(dst, "w"), sort_keys=False)
PY
python -m hmarket.llm.ping --config "$OUT/base.yaml"
python -m hmarket.sweeps.study --base "$OUT/base.yaml" --study "$STUDY" --out "$OUT" \
    --workers "${SLURM_CPUS_PER_TASK:-1}" ${OVERWRITE:+--overwrite}
python -m hmarket.analysis.table --index "$OUT/index.csv"
