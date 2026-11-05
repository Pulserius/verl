#!/usr/bin/env bash

# Isolated CUDA-12/Volta environment. This does not modify the current CUDA-13 veRL checkout.
VERL_V100_SOURCE=/ocean/projects/cis260267p/hchen58/verl_project/source/verl-v0.5.0-v100
VERL_V100_ENV=/ocean/projects/cis260267p/hchen58/verl_project/env/verl-v0.5-v100
VERL_STORAGE=/ocean/projects/cis260267p/hchen58/verl_project
V100_CONSTRAINTS=/jet/home/hchen58/verl/local/grpo_baseline/constraints-v100.txt

export PATH="${VERL_STORAGE}/tools/uv:${PATH}"
export UV_CACHE_DIR="${VERL_STORAGE}/cache/uv"
export HF_HOME="${VERL_STORAGE}/cache/huggingface"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TORCH_HOME="${VERL_STORAGE}/cache/torch"
export XDG_CACHE_HOME="${VERL_STORAGE}/cache/xdg-v100"
export WANDB_DIR="${VERL_STORAGE}/logs/wandb"
export WANDB_MODE=disabled
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false

# PSC's site environment can define ROCm visibility variables even on an
# NVIDIA allocation. Ray propagates visibility variables to every worker, and
# veRL rejects a worker that has both CUDA and ROCm selectors. This launch is
# NVIDIA-only, so remove the ROCm selectors before Ray starts.
unset HIP_VISIBLE_DEVICES
unset ROCR_VISIBLE_DEVICES

# vLLM 0.8.5 still supports Volta through its V0 engine and XFormers backend.
# The V1 engine and FlashAttention-2 are not used on V100.
export VLLM_USE_V1=0
export VLLM_ATTENTION_BACKEND=XFORMERS
export VERL_ATTENTION_IMPLEMENTATION=sdpa

if [[ -n "${LOCAL:-}" ]]; then
    export TMPDIR="${LOCAL}/verl-v100-${SLURM_JOB_ID:-interactive}/tmp"
    export RAY_TMPDIR="${LOCAL}/verl-v100-${SLURM_JOB_ID:-interactive}/ray"
    mkdir -p "${TMPDIR}" "${RAY_TMPDIR}"
fi

mkdir -p \
    "${VERL_STORAGE}/data" \
    "${VERL_STORAGE}/checkpoints" \
    "${VERL_STORAGE}/logs" \
    "${VERL_STORAGE}/logs/wandb" \
    "${VERL_STORAGE}/profiles"

