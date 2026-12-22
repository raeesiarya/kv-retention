#!/usr/bin/env bash
# Serve a model with AKV on port 30000, for kv_retention.measure.akv. Needs a GPU, and Rust
# and a C++20 compiler for the installation, which happens once.
#
#   scripts/serve_akv.sh MODEL [SGLang options]
set -euo pipefail

model=${1:?usage: scripts/serve_akv.sh MODEL [SGLang options]}
shift
root=$(cd "$(dirname "$0")/.." && pwd)
environment=$root/data/akv-environment
if [[ ! -e $environment/installed ]]; then
  uv venv --python 3.12 --allow-existing "$environment"
  VIRTUAL_ENV=$environment uv pip install -e "$root/third_party/AKV"
  touch "$environment/installed"
fi

# The context limit of gpt-oss is used for all models, as in scripts/serve.sh.
exec "$environment/bin/python" -m akv.system.launch_server --model-path "$model" --port 30000 \
  --context-length "${MAX_MODEL_LEN:-131072}" "$@"
