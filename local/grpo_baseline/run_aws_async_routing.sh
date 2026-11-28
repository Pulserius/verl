#!/usr/bin/env bash

# Fail-closed controlled benchmark for asynchronous request-level routing.
set -euo pipefail

policy="${1:-least_requests}"
seed="${2:-0}"
steps="${3:-2}"

case "${policy}" in
    least_requests|predicted_work) ;;
    *) echo "Policy must be least_requests or predicted_work, got: ${policy}" >&2; exit 2 ;;
esac
if [[ ! "${seed}" =~ ^[0-9]+$ ]]; then
    echo "Seed must be a nonnegative integer, got: ${seed}" >&2
    exit 2
fi
if [[ ! "${steps}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Steps must be a positive integer, got: ${steps}" >&2
    exit 2
fi

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${repo_root}"
source local/grpo_baseline/aws_env.sh

run_tag="async-routing-${policy}-v1-triton-g4-high-b8-n3-seed${seed}-steps${steps}"
log_path="${VERL_STORAGE}/logs/${run_tag}.log"

printf 'ASYNC_ROUTING_CONFIG=policy:%s,gpus:4,batch:8,n:3,seed:%s,steps:%s,profile:controlled_high,agent_workers:1\n' \
    "${policy}" "${seed}" "${steps}"
printf 'ASYNC_ROUTING_LOG=%s\n' "${log_path}"

set +e
CUDA_VISIBLE_DEVICES=0,1,2,3 \
VLLM_USE_V1=1 \
VLLM_ATTENTION_BACKEND=TRITON_ATTN_VLLM_V1 \
VERL_GRPO_ENV_FILE="${repo_root}/local/grpo_baseline/aws_env.sh" \
N_GPUS=4 \
TENSOR_PARALLEL_SIZE=1 \
ROLLOUT_MODE=async \
ASYNC_AGENT_WORKERS=1 \
ASYNC_ROUTING_POLICY="${policy}" \
ASYNC_ROUTING_FEEDBACK_ALPHA=0.2 \
RUN_KIND=grpo-aws-async-routing \
RUN_TAG="${run_tag}" \
TOTAL_TRAINING_STEPS="${steps}" \
TRAIN_BATCH_SIZE=8 \
ROLLOUT_N=3 \
PPO_MINI_BATCH_SIZE=8 \
PPO_MICRO_BATCH_SIZE=2 \
MAX_RESPONSE_LENGTH=512 \
MAX_NUM_BATCHED_TOKENS=1024 \
MAX_NUM_SEQS=24 \
ROLLOUT_LENGTH_PROFILE=controlled_high \
ROLLOUT_SEED="${seed}" \
ACTOR_LR=0 \
VALIDATE_BEFORE=false \
TEST_FREQ=-1 \
SAVE_FREQ=-1 \
DUMP_ROLLOUTS=true \
bash local/grpo_baseline/run_v100_grpo.sh >"${log_path}" 2>&1
status=$?
set -e

printf 'ASYNC_ROUTING_EXIT=%s\n' "${status}"
if (( status != 0 )); then
    printf 'ASYNC_ROUTING_RESULT=NO-GO; inspect %s\n' "${log_path}"
else
    printf 'ASYNC_ROUTING_RESULT=GO\n'
fi
exit "${status}"
