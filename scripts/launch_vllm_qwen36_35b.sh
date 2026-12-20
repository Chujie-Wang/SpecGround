#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_DIR="${MODEL_DIR:-Qwen/Qwen3.6-35B-A3B}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8002}"
TP_SIZE="${TP_SIZE:-4}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.88}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

exec "${PYTHON_BIN}" -u -m vllm.entrypoints.openai.api_server \
  --model "${MODEL_DIR}" \
  --served-model-name qwen3.6-35b \
  --host "${HOST}" \
  --port "${PORT}" \
  --tensor-parallel-size "${TP_SIZE}" \
  --dtype bfloat16 \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --mm-processor-cache-gb 0 \
  --disable-custom-all-reduce \
  --no-enable-log-requests
