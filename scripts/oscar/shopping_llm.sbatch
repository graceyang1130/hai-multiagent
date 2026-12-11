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
CONFIG=${1:-configs/experiments/shopping_llm.yaml}
if (( $# )); then shift; fi
model_config=$(python - "$CONFIG" <<'PY'
import sys
import yaml
with open(sys.argv[1]) as file:
    config = yaml.safe_load(file)
print(config['llm']['model'], config['model_revision'], config['vllm_version'])
PY
)
read -r model revision version <<< "$model_config"
runtime=${HMARKET_VLLM_ENV:-$HOME/scratch/hmarket-vllm-$version}
installed=$("$runtime/bin/python" -c 'from importlib.metadata import version; print(version("vllm"))')
if [[ "$installed" != "$version" ]]; then
    echo "Expected vLLM $version, found $installed in $runtime" >&2
    exit 1
fi
snapshot=$(HF_HUB_OFFLINE=1 "$runtime/bin/python" - "$model" "$revision" <<'PY'
import json
from pathlib import Path
import sys

from huggingface_hub import snapshot_download

model, revision = sys.argv[1:]
snapshot = Path(snapshot_download(model, revision=revision, local_files_only=True))
index = snapshot / "model.safetensors.index.json"
if not index.is_file():
    sys.exit(f"Missing {index}; restore {model} at revision {revision}")
shards = set(json.loads(index.read_text())["weight_map"].values())
required = shards | {"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}
missing = sorted(name for name in required if not (snapshot / name).is_file())
if missing:
    sys.exit(f"Incomplete {model} snapshot at {revision}: {', '.join(missing)}")
print(snapshot)
PY
)

port=$(python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
export HMARKET_LLM_BASE_URL="http://127.0.0.1:$port/v1"
export HF_HUB_OFFLINE=1
log="results/slurm/vllm-${SLURM_JOB_ID}.log"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
"$runtime/bin/vllm" serve "$snapshot" --served-model-name "$model" \
    --host 127.0.0.1 --port "$port" --language-model-only --max-model-len 4096 \
    --max-num-seqs 1 --enforce-eager --generation-config vllm \
    --default-chat-template-kwargs '{"enable_thinking":false}' > "$log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT
deadline=$((SECONDS + 1200))
until curl -fsS --max-time 2 "$HMARKET_LLM_BASE_URL/models" >/dev/null 2>&1; do
    if ! kill -0 "$pid" 2>/dev/null || (( SECONDS >= deadline )); then
        echo "vLLM failed to start; see $log" >&2
        tail -n 30 "$log" >&2
        exit 1
    fi
    sleep 2
done

python - "$model" <<'PY'
import json
import os
import sys

from openai import OpenAI

model = sys.argv[1]
client = OpenAI(base_url=os.environ["HMARKET_LLM_BASE_URL"], api_key="none", timeout=120, max_retries=0)
reply = client.chat.completions.create(
    model=model, messages=[{"role": "user", "content": 'Return JSON with the key "ready" set to true.'}],
    temperature=0, max_tokens=64, response_format={"type": "json_object"},
)
if reply.model != model or json.loads(reply.choices[0].message.content).get("ready") is not True:
    sys.exit("vLLM did not return the expected JSON from the named Qwen model")
print(f"vLLM served a valid JSON completion from {model}")
PY
export HMARKET_VLLM_VERSION="$installed" HMARKET_MODEL_REVISION="$revision"
python -m hmarket.shopping.llm_pilot --config "$CONFIG" "$@"
