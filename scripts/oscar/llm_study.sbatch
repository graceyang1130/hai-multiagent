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
set +u; module load ollama/0.32.14-etiz; set -u   # Lmod is not nounset-safe; version pinned
export OLLAMA_MODELS=${OLLAMA_MODELS:-$HOME/scratch/ollama_models}
PORT=$(python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
export OLLAMA_HOST=127.0.0.1:$PORT HMARKET_LLM_BASE_URL=http://127.0.0.1:$PORT/v1
ollama serve > "results/slurm/ollama-$SLURM_JOB_ID.log" 2>&1 &
OLLAMA_PID=$!
trap 'kill $OLLAMA_PID 2>/dev/null || true' EXIT
for _ in $(seq 90); do curl -sf "http://$OLLAMA_HOST/api/tags" >/dev/null && break; sleep 2; done
ollama list | awk 'NR > 1 {print $1}' | grep -qx "$MODEL" \
    || { echo "model $MODEL not found in $OLLAMA_MODELS (see docs/oscar.md)" >&2; exit 1; }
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
