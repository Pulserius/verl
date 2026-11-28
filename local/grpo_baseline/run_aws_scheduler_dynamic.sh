#!/usr/bin/env bash

set -euo pipefail

if [[ $# != 3 ]]; then
    echo "Usage: bash $0 SEED TOTAL_STEPS GROUP_SIZE" >&2
    exit 2
fi

seed=$1
steps=$2
group_size=$3
if [[ ! "$seed" =~ ^[0-9]+$ || ! "$steps" =~ ^[1-9][0-9]*$ || ! "$group_size" =~ ^[1-9][0-9]*$ ]]; then
    echo "Seed must be nonnegative; total steps and group size must be positive." >&2
    exit 2
fi

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$root/local/grpo_baseline/aws_env.sh"
run_tag="scheduler-dynamic-controlled-g4-high-b8-n3-group${group_size}-seed${seed}-steps${steps}"
log_path="$VERL_STORAGE/logs/$run_tag.log"

echo "Running $run_tag on GPUs 0,1,2,3. Log at $log_path"
set -o noclobber
{
    printf 'DYNAMIC_CONFIG=gpus:4,length_profile:high,seed:%s,steps:%s,group_size:%s,temperature:1.0\n' \
        "$seed" "$steps" "$group_size"
    printf 'CUDA_VISIBLE_DEVICES=0,1,2,3\n'
    CUDA_VISIBLE_DEVICES=0,1,2,3 CUDA_DEVICE_ORDER=PCI_BUS_ID \
    RAY_DEDUP_LOGS=0 PYTHONUNBUFFERED=1 \
    VERL_GRPO_ENV_FILE="$root/local/grpo_baseline/aws_env.sh" \
    N_GPUS=4 TENSOR_PARALLEL_SIZE=1 ACTOR_LR=0 \
    ROLLOUT_POLICY=round_robin BENCHMARK_ROLLOUT_POLICIES=false \
    BENCHMARK_DYNAMIC_QUEUE=true DYNAMIC_QUEUE_GROUP_SIZE="$group_size" \
    ROLLOUT_LENGTH_PROFILE=controlled_high \
    ROLLOUT_SEED="$seed" RUN_TAG="$run_tag" TOTAL_TRAINING_STEPS="$steps" \
    TRAIN_BATCH_SIZE=8 ROLLOUT_N=3 PPO_MINI_BATCH_SIZE=8 PPO_MICRO_BATCH_SIZE=2 \
    MAX_PROMPT_LENGTH=256 MAX_RESPONSE_LENGTH=512 \
    MAX_NUM_BATCHED_TOKENS=4096 MAX_NUM_SEQS=32 \
    ROLLOUT_TEMPERATURE=1.0 ROLLOUT_TOP_P=1.0 ROLLOUT_TOP_K=-1 \
    GPU_MEMORY_UTILIZATION=0.30 \
    VALIDATE_BEFORE=false TEST_FREQ=-1 SAVE_FREQ=-1 DUMP_ROLLOUTS=false \
    bash "$root/local/grpo_baseline/run_v100_grpo.sh"
} > "$log_path" 2>&1
echo "Completed $run_tag"
