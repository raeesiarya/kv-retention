#!/usr/bin/env bash
# Serve a model with vLLM on port 8000, for scripts/record.sh. Needs a GPU.
#
#   scripts/serve.sh MODEL [vLLM options]
set -euo pipefail

model=${1:?usage: scripts/serve.sh MODEL [vLLM options]}
shift
case $model in
  Qwen/Qwen2.5-*) options=(--tool-call-parser hermes) ;;
  Qwen/Qwen3-*-Thinking-*) options=(--tool-call-parser hermes --reasoning-parser deepseek_r1) ;;
  openai/gpt-oss-*) options=(--tool-call-parser openai --reasoning-parser openai_gptoss) ;;
  *) echo "unknown model: $model" >&2; exit 1 ;;
esac

# The context limit of gpt-oss is used for all models.
exec uvx --from "vllm==${VLLM_VERSION:-0.35.0}" vllm serve "$model" --port 8000 \
  --max-model-len "${MAX_MODEL_LEN:-131072}" --enable-auto-tool-choice "${options[@]}" "$@"
