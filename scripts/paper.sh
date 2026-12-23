#!/usr/bin/env bash
# The runs of the paper. Pass the number of tasks, and anything else of `kv-retention run`:
#
#   scripts/paper.sh --tasks 5 --name pilot
#   scripts/paper.sh --tasks 50
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run --extra gpu kv-retention run --name paper \
  --models gpt-oss-20b Qwen3-30B-A3B-Thinking-2507 Tongyi-DeepResearch-30B-A3B \
  --benchmarks swebench browsecomp \
  --steps-per-task 10 "$@"
