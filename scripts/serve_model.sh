#!/usr/bin/env bash
# Serve the finetuned model with vLLM.
#
# Why vLLM instead of raw HuggingFace inference:
# - 3-5x higher throughput via PagedAttention (dynamic KV cache allocation)
# - OpenAI-compatible /v1/completions endpoint — same client works with GPT-4 too
# - Continuous batching: vLLM fills the GPU with multiple concurrent requests
#   automatically, rather than waiting for a full batch to arrive
#
# Usage:
#   bash scripts/serve_model.sh
#   bash scripts/serve_model.sh --port 8001  (override port)
#
# Prerequisites:
#   pip install vllm
#   CUDA toolkit installed (or use Colab/cloud instance)

set -euo pipefail

MODEL_PATH="${MODEL_PATH:-./finetuned-model}"
PORT="${PORT:-8000}"
GPU_UTIL="${GPU_UTIL:-0.85}"
MAX_LEN="${MAX_LEN:-1024}"

# Allow port override from command line
while [[ $# -gt 0 ]]; do
  case $1 in
    --port) PORT="$2"; shift 2 ;;
    --model) MODEL_PATH="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

if [[ ! -d "$MODEL_PATH" ]]; then
  echo "ERROR: Model not found at $MODEL_PATH"
  echo "Run 'make finetune' or download from Google Drive first."
  exit 1
fi

echo "Starting vLLM server..."
echo "  Model:       $MODEL_PATH"
echo "  Port:        $PORT"
echo "  GPU util:    $GPU_UTIL"
echo "  Max seq len: $MAX_LEN"
echo ""
echo "API will be available at: http://localhost:$PORT/v1"
echo "Health check: curl http://localhost:$PORT/v1/models"
echo ""

python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_PATH" \
  --port "$PORT" \
  --dtype float16 \
  --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --trust-remote-code \
  --disable-log-requests
