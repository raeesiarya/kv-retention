#!/usr/bin/env bash
# The runs of the paper: all three models on both benchmarks, with 10 random steps per task.
# 16 steps are measured at the same time, since a GPU with 80 GB has room for them.
#
#   scripts/paper.sh --tasks 5 --name pilot
#   scripts/paper.sh --tasks 50
#   scripts/paper.sh --background --tasks 50
#
# Everything but --background goes to `kv-retention run`, where a later option replaces one
# from here. The same command continues a run that was interrupted.
#
# With --background, as the first argument, the run goes on after the terminal is closed. Its
# output is in results/paper_TIME.log. The output of the single programs is in
# results/NAME/logs, as always.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "${1:-}" == --background ]]; then
  shift
  mkdir -p results
  log="results/paper_$(date +%Y-%m-%d_%H-%M-%S).log"
  # Job control gives the run a process group of its own, which a closed terminal does not stop.
  set -m
  PYTHONUNBUFFERED=1 "$BASH" scripts/paper.sh "$@" </dev/null >"$log" 2>&1 &
  echo "started, process $!"
  echo "follow it:  tail -f $PWD/$log"
  echo "stop it:    kill $!"
  exit
fi

exec uv run --extra gpu kv-retention run --name paper \
  --models gpt-oss-20b Qwen3-30B-A3B-Thinking-2507 Tongyi-DeepResearch-30B-A3B \
  --benchmarks swebench browsecomp \
  --steps-per-task 10 --measure-workers 16 "$@"
