#!/usr/bin/env bash
# Record the trajectories of one benchmark and one model. The model must be running
# (scripts/serve.sh). A run that was interrupted continues where it stopped.
#
#   scripts/record.sh swebench MODEL [options of mini-extra swebench, e.g. --slice 0:5]
#   scripts/record.sh browsecomp Qwen/... --mcp-url http://127.0.0.1:8080/mcp
#   scripts/record.sh browsecomp openai/... --searcher-type bm25 --index-path INDEX
#
# WORKERS sets the number of agents that run at the same time. For BrowseComp-Plus, QUERIES
# is the file with the queries, which can be a part of queries.tsv.
set -euo pipefail

usage="usage: scripts/record.sh swebench|browsecomp MODEL [agent options]"
benchmark=${1:?$usage}
model=${2:?$usage}
shift 2
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
workers=${WORKERS:-8}
bcp=$root/third_party/BrowseComp-Plus
run=$benchmark-$(basename "$model")
out=$root/data/trajectories/$run
agent_out=$root/data/agents/$run
mkdir -p "$out" "$agent_out"

case $benchmark in
  swebench)
    tasks=$root/data/swebench-verified.jsonl
    if [[ ! -s $tasks ]]; then
      uv run --no-project --with datasets python - "$tasks" <<'PY'
import json, sys
from datasets import load_dataset

with open(sys.argv[1], "w", encoding="utf-8") as stream:
    for row in load_dataset("princeton-nlp/SWE-bench_Verified", split="test"):
        task = {"id": row["instance_id"], "text": row["problem_statement"]}
        stream.write(json.dumps(task) + "\n")
PY
    fi ;;
  browsecomp)
    tasks=$(realpath "${QUERIES:-$bcp/topics-qrels/queries.tsv}") ;;
  *) echo "$usage" >&2; exit 1 ;;
esac

uv run python -m kv_retention.trajectories.proxy \
  --model "$model" --tasks "$tasks" --out "$out" &
proxy=$!
trap 'kill $proxy 2>/dev/null || true' EXIT
for _ in $(seq 60); do
  curl -sf http://localhost:8100/v1/models >/dev/null && break
  kill -0 $proxy || exit 1
  sleep 1
done
curl -sf http://localhost:8100/v1/models >/dev/null || { echo "no model server" >&2; exit 1; }

if [[ $benchmark == swebench ]]; then
  uvx --from mini-swe-agent==3.1.0 --with datasets mini-extra swebench \
    --subset verified --split test --workers "$workers" --output "$agent_out" \
    -c swebench.yaml -c configs/swebench.yaml -m "hosted_vllm/$model" "$@"
elif [[ $model == openai/* ]]; then
  (cd "$bcp" && uv run python search_agent/oss_client.py --model "$model" --query "$tasks" \
    --model-url http://localhost:8100/v1 --output-dir "$agent_out" --num-threads "$workers" "$@")
else
  # The Qwen agent runs one query at a time and names its files by the second, so every
  # worker gets a part of the queries and a directory of its own.
  pids=()
  for ((i = 0; i < workers; i++)); do
    part=$agent_out/part-$i
    mkdir -p "$part"
    awk -v n="$workers" -v i="$i" 'NR % n == i' "$tasks" >"$part/queries.tsv"
    (cd "$bcp" && uv run python search_agent/qwen_client.py --model "$model" \
      --query "$part/queries.tsv" --model-server http://localhost:8100/v1 \
      --output-dir "$part" "$@") &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  for ((i = 0; i < workers; i++)); do
    for file in "$agent_out/part-$i"/run_*.json; do
      [[ -e $file ]] && cp "$file" "$agent_out/part-$i-$(basename "$file")"
    done
  done
fi

uv run python -m kv_retention.trajectories.check "$out"
