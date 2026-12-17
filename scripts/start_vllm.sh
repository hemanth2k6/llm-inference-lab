#!/usr/bin/env bash
set -euo pipefail

# Bare-metal launch script for vLLM OpenAI-compatible server (Phase 4).
# Uses the same base model and fixed max-model-len across experiments, with
# prefix caching disabled so prompt prefill stays comparable to HF FP16.

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-1.5B-Instruct}"
DTYPE="${DTYPE:-float16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8001}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"

exec vllm serve "${MODEL_NAME}" \
  --dtype "${DTYPE}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --no-enable-prefix-caching \
  --host "${HOST}" \
  --port "${PORT}"
