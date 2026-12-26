#!/usr/bin/env bash
# The runs of the paper: three models on 25 tasks of both benchmarks, with 10 random steps per
# task. Every model is a run of its own, one after another, and all write to the same
# directory. 16 steps are measured at the same time, since a GPU with 80 GB has room for them.
#
#   scripts/paper.sh
#   scripts/paper.sh --background
#   scripts/paper.sh --models gpt-oss-20b --tasks 5 --name pilot
#
# Everything but --background goes to `kv-retention run`, where a later option replaces one
# from here. With --models it is a single run of these models. The same command continues
# after an interruption: what is done is skipped.
#
# With --background, as the first argument, the run goes on after the terminal is closed. Its
# output is in results/paper_TIME.log. The output of the single programs is in
# results/NAME/logs, as always.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/environment.sh

# scripts/setup.sh adds you to the group of Docker, which a login from before does not have.
if command -v sg >/dev/null && ! id -nG | grep -qw docker && id -nG "$USER" | grep -qw docker; then
  exec sg docker -c "$(printf '%q ' "$BASH" scripts/paper.sh "$@")"
fi

if [[ "${1:-}" == --background ]]; then
  shift
  mkdir -p results
  log="results/paper_$(date +%Y-%m-%d_%H-%M-%S).log"
  # Job control gives the run a process group of its own, which a closed terminal does not stop.
  set -m
  PYTHONUNBUFFERED=1 "$BASH" scripts/paper.sh "$@" </dev/null >"$log" 2>&1 &
  echo "started, process group $!"
  echo "follow it:  tail -f $PWD/$log"
  # The whole group: this script and the run of the model that it is at.
  echo "stop it:    kill -- -$!"
  exit
fi

run() {
  uv run --extra gpu kv-retention run --name paper \
    --benchmarks swebench browsecomp \
    --tasks 25 --steps-per-task 10 --measure-workers 16 "$@"
}

if [[ " $* " == *" --models "* || " $* " == *" --models="* ]]; then
  run "$@"
  exit
fi
for model in gpt-oss-20b Qwen3-30B-A3B-Thinking-2507 Tongyi-DeepResearch-30B-A3B; do
  printf '\n== %s\n' "$model"
  run --models "$model" "$@"
done
