#!/usr/bin/env bash

# Local EC2 directories for the veRL v0.5/CUDA 12 GRPO workload.
VERL_PROJECT_REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
VERL_STORAGE=${VERL_STORAGE:-"${VERL_PROJECT_REPO}/outputs/grpo-aws"}
VERL_V100_SOURCE="${VERL_STORAGE}/source/verl-v0.5.0"
VERL_V100_ENV="${VERL_STORAGE}/env"
MODEL_PATH=${MODEL_PATH:-"${VERL_STORAGE}/models/Qwen2.5-0.5B-Instruct"}
RUN_KIND=${RUN_KIND:-grpo-aws}

export PATH="${VERL_STORAGE}/bin:${PATH}"
export HF_HOME="${VERL_STORAGE}/cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
export UV_CACHE_DIR="${VERL_STORAGE}/cache/uv"
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false
export VLLM_USE_V1="${VLLM_USE_V1:-0}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"
export VERL_ATTENTION_IMPLEMENTATION="${VERL_ATTENTION_IMPLEMENTATION:-sdpa}"

mkdir -p "${VERL_STORAGE}/logs" "${VERL_STORAGE}/profiles"
