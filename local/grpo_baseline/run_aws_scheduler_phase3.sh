#!/usr/bin/env bash

set -euo pipefail

if [[ $# != 4 ]]; then
    echo "Usage: bash $0 2|4 low|medium|high SEED TOTAL_STEPS" >&2
    exit 2
fi

gpu_count=$1
length_profile=$2
seed=$3
steps=$4

case "$gpu_count" in
    2) visible_devices=0,1 ;;
    4) visible_devices=0,1,2,3 ;;
    *) echo "GPU count must be 2 or 4, got: $gpu_count" >&2; exit 2 ;;
esac
case "$length_profile" in
    low|medium|high) ;;
    *) echo "Length profile must be low, medium, or high, got: $length_profile" >&2; exit 2 ;;
esac
if [[ ! "$seed" =~ ^[0-9]+$ || ! "$steps" =~ ^[1-9][0-9]*$ ]]; then
    echo "Seed must be nonnegative and total steps must be positive." >&2
    exit 2
fi

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$root/local/grpo_baseline/aws_env.sh"
run_tag="scheduler-phase3-controlled-g${gpu_count}-${length_profile}-b8-n3-seed${seed}-steps${steps}"
log_path="$VERL_STORAGE/logs/$run_tag.log"

echo "Running $run_tag on GPUs $visible_devices. Log at $log_path"
set -o noclobber
{
    printf 'PHASE3_CONFIG=gpus:%s,length_profile:%s,seed:%s,steps:%s,temperature:1.0\n' \
        "$gpu_count" "$length_profile" "$seed" "$steps"
    printf 'CUDA_VISIBLE_DEVICES=%s\n' "$visible_devices"
    CUDA_VISIBLE_DEVICES="$visible_devices" CUDA_DEVICE_ORDER=PCI_BUS_ID \
    RAY_DEDUP_LOGS=0 PYTHONUNBUFFERED=1 \
    VERL_GRPO_ENV_FILE="$root/local/grpo_baseline/aws_env.sh" \
    N_GPUS="$gpu_count" TENSOR_PARALLEL_SIZE=1 ACTOR_LR=0 \
    ROLLOUT_POLICY=round_robin BENCHMARK_ROLLOUT_POLICIES=true \
    ROLLOUT_LENGTH_PROFILE="controlled_${length_profile}" \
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
