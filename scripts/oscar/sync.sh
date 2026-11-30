#!/usr/bin/env bash
# Laptop -> Oscar: copy this checkout's tracked files (working-tree versions) to ~/hai-multiagent.
# Needs the `oscar` ssh host with an open master connection (docs/oscar.md). results/ is skipped:
# on Oscar it is a symlink to scratch. Files deleted locally are not deleted on Oscar.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
git ls-files -z -- ':!results' | rsync -az --from0 --files-from=- ./ oscar:hai-multiagent/
echo "synced $(git rev-parse --short HEAD)$(git diff HEAD --quiet || echo '+dirty') to oscar:hai-multiagent"
