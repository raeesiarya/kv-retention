#!/usr/bin/env bash
# Copy the results from the GPU machine to results/ on this computer. Run it on this computer.
#
#   scripts/pull_results.sh
#   scripts/pull_results.sh --dry-run    # more options go to rsync
#
# The address of the machine is in .env, see .env.example. The same command copies only what is
# new or has changed, also during a run. It never deletes anything.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -f .env ]]; then
  source .env
fi
: "${PULL_HOST:?is missing, copy .env.example to .env and fill it in}"
remote="${PULL_REMOTE_DIR:-kv-retention/results}"
ssh="ssh -p ${PULL_PORT:-22} -o ConnectTimeout=10"
if [[ -n "${PULL_KEY:-}" ]]; then
  ssh+=" -i '$PULL_KEY'"
fi

# One bar for everything, which the rsync of macOS does not have
if [[ "$(rsync --help 2>&1 || true)" == *--info* ]]; then
  progress=(--info=progress2 --no-inc-recursive)
else
  progress=(-v)
fi

mkdir -p results
rsync -az "${progress[@]}" --partial -e "$ssh" "$@" "$PULL_HOST:${remote%/}/" results/
echo "The results are in $PWD/results"
