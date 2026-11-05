#!/usr/bin/env bash
#SBATCH --job-name=verl-grpo-prepare
#SBATCH --account=cis260267p
#SBATCH --partition=GPU-shared
#SBATCH --gpus=l40s-48:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=16
#SBATCH --output=/ocean/projects/cis260267p/hchen58/verl_project/logs/%x-%j.out
#SBATCH --error=/ocean/projects/cis260267p/hchen58/verl_project/logs/%x-%j.err

set -euo pipefail
set -x

module load anaconda3/2024.10-1
module load cuda-l40s/13.3.1

source /jet/home/hchen58/verl/local/grpo_baseline/common_env.sh
cd "${VERL_REPO}"

uv --version
python3 --version

# Resolve exactly the versions in the committed lockfile and put the resulting
# environment at $UV_PROJECT_ENVIRONMENT on Ocean project storage.
uv sync --frozen --all-packages --extra vllm --extra fsdp

# Convert GSM8K into veRL's parquet format. The reward metadata written here
# lets veRL score whether a generated final numeric answer is correct.
if [[ ! -f "${VERL_STORAGE}/data/gsm8k/train.parquet" ]]; then
    uv run --frozen --all-packages --extra vllm --extra fsdp \
        python3 examples/data_preprocess/gsm8k.py \
        --local_save_dir "${VERL_STORAGE}/data/gsm8k"
fi

# Download the smoke-test model before obtaining a GPU allocation.
uv run --frozen --all-packages --extra vllm --extra fsdp \
    python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-0.5B-Instruct")'

# Imports that do not require a GPU. CUDA execution is checked in the GPU job.
uv run --frozen --all-packages --extra vllm --extra fsdp \
    python3 -c 'import ray, torch, transformers, verl, vllm; print("torch", torch.__version__, "cuda", torch.version.cuda, "ray", ray.__version__, "vllm", vllm.__version__, "transformers", transformers.__version__)'

