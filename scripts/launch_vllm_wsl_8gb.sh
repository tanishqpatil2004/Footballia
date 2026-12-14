#!/usr/bin/env bash
# Launch both Fast and Reasoning vLLM tiers sequentially on an 8GB VRAM GPU (WSL2)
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

echo "Starting Fast Tier (Qwen/Qwen3-0.6B -> served as Qwen3-0.6B) on port 8000..."
"$VLLM_BIN" serve Qwen/Qwen3-0.6B \
  --served-model-name Qwen3-0.6B \
  --host 0.0.0.0 \
  --port 8000 \
  --dtype float16 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.24 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser qwen3 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --enforce-eager > "$LOG_DIR/vllm_fast.log" 2>&1 &

FAST_PID=$!

echo "Waiting for Fast Tier (:8000) before starting Reasoning Tier..."
for i in $(seq 1 90); do
  if curl -sf http://127.0.0.1:8000/v1/models >/dev/null 2>&1; then
    echo "Fast Tier (:8000) is READY."
    break
  fi
  if ! kill -0 "$FAST_PID" 2>/dev/null; then
    echo "Fast Tier exited prematurely! Tail of vllm_fast.log:"
    tail -n 30 "$LOG_DIR/vllm_fast.log" || true
    exit 1
  fi
  sleep 2
done

echo "Starting Reasoning Tier (Qwen/Qwen3-4B-AWQ -> served as Qwen3-4B-AWQ) on port 8001..."
"$VLLM_BIN" serve Qwen/Qwen3-4B-AWQ \
  --served-model-name Qwen3-4B-AWQ \
  --host 0.0.0.0 \
  --port 8001 \
  --quantization awq \
  --dtype float16 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.44 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser qwen3 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --enforce-eager > "$LOG_DIR/vllm_reasoning.log" 2>&1 &

REASONING_PID=$!

trap "kill $FAST_PID $REASONING_PID 2>/dev/null || true" EXIT
wait
