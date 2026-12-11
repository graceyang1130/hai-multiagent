# Sourced by LLM job scripts. Start one loopback server and return the requested model's digest.
_ollama_digest() {
    curl -fsS --max-time 5 "http://$OLLAMA_HOST/api/tags" | python -c '
import json, sys
models = json.load(sys.stdin)["models"]
print(next((m["digest"] for m in models if m.get("name") == sys.argv[1]), ""))
' "$1"
}

start_ollama() {
    local model=$1 pull_missing=${2:-0} port digest deadline log
    set +u; module load ollama/0.32.14-etiz; set -u
    export OLLAMA_MODELS=${OLLAMA_MODELS:-$HOME/scratch/ollama_models}
    port=$(python -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
    export OLLAMA_HOST=127.0.0.1:$port HMARKET_LLM_BASE_URL=http://127.0.0.1:$port/v1
    log=results/slurm/ollama-$SLURM_JOB_ID.log
    ollama serve > "$log" 2>&1 &
    OLLAMA_PID=$!
    trap 'kill "$OLLAMA_PID" 2>/dev/null || true' EXIT
    deadline=$((SECONDS + 180))
    until curl -fsS --max-time 2 "http://$OLLAMA_HOST/api/tags" >/dev/null 2>&1; do
        if (( SECONDS >= deadline )) || ! kill -0 "$OLLAMA_PID" 2>/dev/null; then
            echo "Ollama did not start; see $log" >&2
            return 1
        fi
        sleep 2
    done
    digest=$(_ollama_digest "$model")
    if [[ -z "$digest" && "$pull_missing" == 1 ]]; then
        ollama pull "$model"
        digest=$(_ollama_digest "$model")
    fi
    if [[ -z "$digest" ]]; then
        echo "model $model not found in $OLLAMA_MODELS (see docs/oscar.md)" >&2
        return 1
    fi
    export HMARKET_OLLAMA_DIGEST=${digest#sha256:}
}
