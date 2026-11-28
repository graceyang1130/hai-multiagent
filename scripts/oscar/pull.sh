#!/usr/bin/env bash
# Oscar -> laptop: copy results (configs, summaries, CSVs, models, slurm logs) without event logs.
#   scripts/oscar/pull.sh [SUBDIR]     e.g. scripts/oscar/pull.sh train/buyer_1m
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
sub="${1:-}"
mkdir -p "results/$sub"
rsync -az --exclude 'events.jsonl*' "oscar:hai-multiagent/results/$sub/" "results/$sub/"
echo "pulled results/$sub"
