#!/usr/bin/env bash

set -euo pipefail

if [[ $# != 2 || ! "$2" =~ ^[0-9]+$ ]]; then
    echo "Usage: bash $0 static|round_robin|history SEED" >&2
    exit 2
fi
policy=$1
seed=$2
case "$policy" in
    static|round_robin|history) ;;
    *) echo "Unknown rollout policy: $policy" >&2; exit 2 ;;
esac

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "$root/local/grpo_baseline/aws_env.sh"
run_tag="scheduler-b8-n4-${policy}-seed${seed}"
log_path="$VERL_STORAGE/logs/$run_tag.log"
visible_devices=${CUDA_VISIBLE_DEVICES:-0,1}

echo "Running $run_tag on GPUs $visible_devices. Log at $log_path"
set -o noclobber
{
    printf 'CUDA_VISIBLE_DEVICES=%s\n' "$visible_devices"
    CUDA_VISIBLE_DEVICES="$visible_devices" CUDA_DEVICE_ORDER=PCI_BUS_ID RAY_DEDUP_LOGS=0 PYTHONUNBUFFERED=1 \
    VERL_GRPO_ENV_FILE="$root/local/grpo_baseline/aws_env.sh" \
    N_GPUS=2 TENSOR_PARALLEL_SIZE=1 ACTOR_LR=0 \
    ROLLOUT_POLICY="$policy" ROLLOUT_SEED="$seed" RUN_TAG="$run_tag" TOTAL_TRAINING_STEPS=25 \
    TRAIN_BATCH_SIZE=8 ROLLOUT_N=4 PPO_MINI_BATCH_SIZE=8 PPO_MICRO_BATCH_SIZE=2 \
    MAX_PROMPT_LENGTH=256 MAX_RESPONSE_LENGTH=512 MAX_NUM_BATCHED_TOKENS=4096 MAX_NUM_SEQS=32 \
    ROLLOUT_TEMPERATURE=1.0 ROLLOUT_TOP_P=1.0 ROLLOUT_TOP_K=-1 GPU_MEMORY_UTILIZATION=0.30 \
    VALIDATE_BEFORE=false TEST_FREQ=-1 SAVE_FREQ=-1 DUMP_ROLLOUTS=false \
    bash "$root/local/grpo_baseline/run_v100_grpo.sh"
} > "$log_path" 2>&1
echo "Completed $run_tag"
