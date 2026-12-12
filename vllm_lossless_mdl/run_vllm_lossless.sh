#!/usr/bin/env bash
# Launch an OpenAI-compatible vLLM server with our bit-exact vllm-lossless-mdl plugin!
# Usage:
#   ./run_vllm_lossless.sh [MODEL_PATH_OR_ID] [PORT] [GPU_MEM_UTIL]
set -euo pipefail

MODEL="${1:-meta-llama/Llama-3.1-8B}"
PORT="${2:-8000}"
GPU_MEM_UTIL="${3:-0.85}"
IMAGE="${VLLM_IMAGE:-nvcr.io/nvidia/vllm:26.02-py3}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

mkdir -p "$HOME/.cache/vllm_lossless_mdl"

exec docker run --rm -it --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -p "${PORT}:8000" \
  -v "${REPO_DIR}:/workspace/compression" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v "$HOME/.cache/vllm_lossless_mdl:/root/.cache/vllm_lossless_mdl" \
  -e VLLM_LOSSLESS_MDL_CACHE=/root/.cache/vllm_lossless_mdl \
  "${IMAGE}" bash -c "
    pip install -q --no-build-isolation --no-deps -e /workspace/compression/vllm_lossless_mdl && \
    exec vllm serve '${MODEL}' \
      --dtype bfloat16 \
      --quantization lossless_mdl \
      --gpu-memory-utilization '${GPU_MEM_UTIL}' \
      --port 8000
  "
