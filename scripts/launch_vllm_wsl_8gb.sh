#!/usr/bin/env bash
# Launch single-model Reasoning vLLM tier (Qwen/Qwen3-8B-AWQ, 8K context, FP8 KV cache) on an 8GB VRAM GPU (WSL2)
# matching vLLM-Forge's LocalExecutor environment (`PATH`, `CC`, `CXX`, `VLLM_USE_FLASHINFER_SAMPLER=0`).

set -euo pipefail

export HF_HOME="${HF_HOME:-/mnt/e/vllm-forge/hf_cache}"
export PATH=/opt/vforge/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:$PATH
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONUNBUFFERED=1

VLLM_BIN="${VLLM_BIN:-/opt/vforge/bin/vllm}"
LOG_DIR="/mnt/e/project/logs"
mkdir -p "$HF_HOME" "$LOG_DIR"

echo "Starting Reasoning Tier (Qwen/Qwen3-8B-AWQ -> served as Qwen3-8B-AWQ, 5K ctx, fp8 KV) on port 8001..."
"$VLLM_BIN" serve Qwen/Qwen3-8B-AWQ \
  --served-model-name Qwen3-8B-AWQ \
  --host 0.0.0.0 \
  --port 8001 \
  --quantization awq \
  --dtype float16 \
  --kv-cache-dtype fp8 \
  --attention-backend TRITON_ATTN \
  --max-model-len 5120 \
  --gpu-memory-utilization 0.86 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser qwen3 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --enforce-eager > "$LOG_DIR/vllm_reasoning.log" 2>&1 &

REASONING_PID=$!

echo "Waiting for Reasoning Tier (:8001)..."
for i in $(seq 1 90); do
  if curl -sf http://127.0.0.1:8001/v1/models >/dev/null 2>&1; then
    echo "Reasoning Tier (:8001) is READY."
    break
  fi
  if ! kill -0 "$REASONING_PID" 2>/dev/null; then
    echo "Reasoning Tier exited prematurely! Tail of vllm_reasoning.log:"
    tail -n 30 "$LOG_DIR/vllm_reasoning.log" || true
    exit 1
  fi
  sleep 2
done

trap "kill $REASONING_PID 2>/dev/null || true" EXIT
wait
