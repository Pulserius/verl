#!/usr/bin/env bash

# Shared storage configuration for the course-project veRL runs.
# Source this file from a Slurm job after loading the Python/CUDA modules.

VERL_REPO=/jet/home/hchen58/verl
VERL_STORAGE=/ocean/projects/cis260267p/hchen58/verl_project

export PATH="${VERL_STORAGE}/tools/uv:${PATH}"

# Keep the Python environment and all download/build caches out of $HOME.
export UV_PROJECT_ENVIRONMENT="${VERL_STORAGE}/env/verl-main-vllm-fsdp"
export UV_CACHE_DIR="${VERL_STORAGE}/cache/uv"
export HF_HOME="${VERL_STORAGE}/cache/huggingface"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TORCH_HOME="${VERL_STORAGE}/cache/torch"
export XDG_CACHE_HOME="${VERL_STORAGE}/cache/xdg"
export WANDB_DIR="${VERL_STORAGE}/logs/wandb"

# The smoke run logs only to the console. This also prevents an accidental
# interactive WandB login prompt inside a batch job.
export WANDB_MODE=disabled
export TOKENIZERS_PARALLELISM=false

# Compute-node temporary data should use node-local scratch, not home or Ocean.
if [[ -n "${LOCAL:-}" ]]; then
    export TMPDIR="${LOCAL}/verl-${SLURM_JOB_ID:-interactive}/tmp"
    export RAY_TMPDIR="${LOCAL}/verl-${SLURM_JOB_ID:-interactive}/ray"
    mkdir -p "${TMPDIR}" "${RAY_TMPDIR}"
fi

mkdir -p \
    "${VERL_STORAGE}/data" \
    "${VERL_STORAGE}/checkpoints" \
    "${VERL_STORAGE}/logs" \
    "${VERL_STORAGE}/logs/wandb" \
    "${VERL_STORAGE}/profiles"

