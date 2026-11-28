#!/usr/bin/env bash
# One-time setup, run on an Oscar login node after the first sync:
#   ssh oscar 'bash hai-multiagent/scripts/oscar/setup.sh'
# Installs uv, a Python 3.13 venv with the dev and train extras, and points results/ at scratch.
set -euo pipefail
cd ~/hai-multiagent
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || python3 -m pip install --user --quiet uv
export UV_CACHE_DIR="$HOME/scratch/.uv-cache"
[ -x .venv/bin/python ] || uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e '.[dev,train]'
if [ -e results ] && [ ! -L results ]; then
    echo "results/ exists and is not a symlink; move it aside, then rerun" >&2; exit 1
fi
mkdir -p ~/scratch/hai-results/slurm
ln -sfn ~/scratch/hai-results results
.venv/bin/python -c "import hmarket, torch, stable_baselines3 as sb3; print('ok: torch', torch.__version__, 'sb3', sb3.__version__)"
