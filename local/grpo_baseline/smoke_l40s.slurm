#!/usr/bin/env bash
#SBATCH --job-name=verl-grpo-smoke-l40s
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
module load "${GPU_MODULE:-cuda-l40s/13.3.1}"

source /jet/home/hchen58/verl/local/grpo_baseline/common_env.sh
cd "${VERL_REPO}"
HARDWARE_TAG=${HARDWARE_TAG:-l40s}

# This allocation has GPU service units but no RM service, so the first smoke
# job also performs the one-time environment/data/model preparation. Everything
# below is cached on Ocean and subsequent jobs skip or reuse it.
uv sync --frozen --all-packages --extra vllm --extra fsdp

if [[ ! -f "${VERL_STORAGE}/data/gsm8k/train.parquet" ]]; then
    uv run --frozen --all-packages --extra vllm --extra fsdp \
        python3 examples/data_preprocess/gsm8k.py \
        --local_save_dir "${VERL_STORAGE}/data/gsm8k"
fi

uv run --frozen --all-packages --extra vllm --extra fsdp \
    python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-0.5B-Instruct")'

nvidia-smi
uv run --frozen --all-packages --extra vllm --extra fsdp \
    python3 -c 'import ray, torch, transformers, verl, vllm; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), "torch", torch.__version__, "cuda", torch.version.cuda, "ray", ray.__version__, "vllm", vllm.__version__, "transformers", transformers.__version__)'

# Sample utilization and memory once per second. This is external to veRL and
# gives us the GPU-utilization trace needed by the project proposal.
GPU_LOG="${VERL_STORAGE}/profiles/smoke-${HARDWARE_TAG}-${SLURM_JOB_ID}-gpu.csv"
nvidia-smi \
    --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
    --format=csv \
    --loop=1 >"${GPU_LOG}" &
MONITOR_PID=$!
trap 'kill "${MONITOR_PID}" 2>/dev/null || true' EXIT

# Two small GRPO steps. For each of 8 prompts, rollout.n=4 generates four
# candidate solutions. Their rule-based GSM8K rewards are compared within each
# group to form the GRPO advantages used by the actor update.
DEVICE=gpu \
MODEL_PATH=Qwen/Qwen2.5-0.5B-Instruct \
TRAIN_FILE="${VERL_STORAGE}/data/gsm8k/train.parquet" \
TEST_FILE="${VERL_STORAGE}/data/gsm8k/test.parquet" \
NGPUS_PER_NODE=1 \
TRAIN_BATCH_SIZE=8 \
PPO_MINI_BATCH_SIZE=8 \
PPO_MICRO_BATCH_SIZE_PER_GPU=4 \
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=4 \
MAX_PROMPT_LENGTH=512 \
MAX_RESPONSE_LENGTH=256 \
ROLLOUT_TP=1 \
ROLLOUT_GPU_MEM_UTIL=0.50 \
ROLLOUT_N=4 \
TOTAL_EPOCHS=1 \
SAVE_FREQ=-1 \
TEST_FREQ=-1 \
PROJECT_NAME=adaptive-rollout-baselines \
EXPERIMENT_NAME="smoke-qwen2.5-0.5b-grpo-${HARDWARE_TAG}" \
bash examples/grpo_trainer/run_qwen3_4b_fsdp.sh \
    trainer.total_training_steps=2 \
    trainer.val_before_train=False \
    trainer.logger='["console"]' \
    trainer.default_local_dir="${VERL_STORAGE}/checkpoints/smoke-${HARDWARE_TAG}-${SLURM_JOB_ID}" \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.rollout.enforce_eager=True

