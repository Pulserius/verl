#!/usr/bin/env bash

# Shared GRPO launcher. PSC uses the Slurm wrappers. Other hosts can supply
# their environment setup via VERL_GRPO_ENV_FILE.
set -euo pipefail
set -x

if [[ -n "${VERL_GRPO_ENV_FILE:-}" ]]; then
    source "${VERL_GRPO_ENV_FILE}"
else
    module load anaconda3/2024.10-1
    module load cuda/12.4.0
    source /jet/home/hchen58/verl/local/grpo_baseline/common_v100_env.sh
fi
cd "${VERL_V100_SOURCE}"

# Ray 2.43 can race while flushing task events as actors are destroyed. The
# training result is unaffected, but the worker may print a shutdown SIGSEGV.
# Task-event reporting is not used by these experiments, so disable it before
# Ray starts. veRL metrics and the nvidia-smi trace remain enabled.
export RAY_task_events_report_interval_ms="${RAY_task_events_report_interval_ms:-0}"

if [[ ! -x "${VERL_V100_ENV}/bin/python" ]]; then
    echo "Missing Python environment: ${VERL_V100_ENV}" >&2
    exit 1
fi
if [[ ! -f "${VERL_STORAGE}/data/gsm8k/train.parquet" ]]; then
    echo "Missing prepared GSM8K data under ${VERL_STORAGE}/data/gsm8k" >&2
    exit 1
fi

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-0.5B-Instruct}"
MODEL_TAG="${MODEL_TAG:-${MODEL_PATH##*/}}"
DOWNLOAD_MODEL="${DOWNLOAD_MODEL:-0}"

MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-256}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-512}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
ROLLOUT_N="${ROLLOUT_N:-4}"
PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
PPO_MICRO_BATCH_SIZE="${PPO_MICRO_BATCH_SIZE:-2}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-25}"
ROLLOUT_SEED="${ROLLOUT_SEED:-0}"
ROLLOUT_MODE="${ROLLOUT_MODE:-sync}"
ASYNC_AGENT_WORKERS="${ASYNC_AGENT_WORKERS:-8}"
ASYNC_ROUTING_POLICY="${ASYNC_ROUTING_POLICY:-least_requests}"
ASYNC_ROUTING_FEEDBACK_ALPHA="${ASYNC_ROUTING_FEEDBACK_ALPHA:-0.2}"
ROLLOUT_POLICY="${ROLLOUT_POLICY:-}"
BENCHMARK_ROLLOUT_POLICIES="${BENCHMARK_ROLLOUT_POLICIES:-false}"
BENCHMARK_DYNAMIC_QUEUE="${BENCHMARK_DYNAMIC_QUEUE:-false}"
DYNAMIC_QUEUE_GROUP_SIZE="${DYNAMIC_QUEUE_GROUP_SIZE:-${ROLLOUT_N}}"
ROLLOUT_LENGTH_PROFILE="${ROLLOUT_LENGTH_PROFILE:-natural}"
ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-1.0}"
ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-1.0}"
ROLLOUT_TOP_K="${ROLLOUT_TOP_K:--1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.30}"

ACTOR_LR="${ACTOR_LR:-1e-6}"
KL_LOSS_COEF="${KL_LOSS_COEF:-0.001}"
N_GPUS="${N_GPUS:-1}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"

VALIDATE_BEFORE="${VALIDATE_BEFORE:-false}"
TEST_FREQ="${TEST_FREQ:--1}"
SAVE_FREQ="${SAVE_FREQ:--1}"
VAL_DO_SAMPLE="${VAL_DO_SAMPLE:-false}"
VAL_TEMPERATURE="${VAL_TEMPERATURE:-0}"
VAL_TOP_P="${VAL_TOP_P:-1.0}"
VAL_TOP_K="${VAL_TOP_K:--1}"
DUMP_ROLLOUTS="${DUMP_ROLLOUTS:-false}"

RUN_KIND="${RUN_KIND:-grpo-v100}"
RUN_TAG="${RUN_TAG:-b${TRAIN_BATCH_SIZE}-n${ROLLOUT_N}-cap${MAX_RESPONSE_LENGTH}}"

for value in \
    "${MAX_PROMPT_LENGTH}" \
    "${MAX_RESPONSE_LENGTH}" \
    "${TRAIN_BATCH_SIZE}" \
    "${ROLLOUT_N}" \
    "${PPO_MINI_BATCH_SIZE}" \
    "${PPO_MICRO_BATCH_SIZE}" \
    "${MAX_NUM_BATCHED_TOKENS}" \
    "${MAX_NUM_SEQS}" \
    "${TOTAL_TRAINING_STEPS}" \
    "${ROLLOUT_SEED}" \
    "${ASYNC_AGENT_WORKERS}" \
    "${DYNAMIC_QUEUE_GROUP_SIZE}" \
    "${N_GPUS}" \
    "${TENSOR_PARALLEL_SIZE}"; do
    if [[ ! "${value}" =~ ^[0-9]+$ ]]; then
        echo "Expected a nonnegative integer, got: ${value}" >&2
        exit 2
    fi
done

for value in "${TEST_FREQ}" "${SAVE_FREQ}" "${ROLLOUT_TOP_K}" "${VAL_TOP_K}"; do
    if [[ ! "${value}" =~ ^-?[0-9]+$ ]]; then
        echo "Expected an integer, got: ${value}" >&2
        exit 2
    fi
done

for value in \
    "${ROLLOUT_TEMPERATURE}" \
    "${ROLLOUT_TOP_P}" \
    "${GPU_MEMORY_UTILIZATION}" \
    "${ACTOR_LR}" \
    "${KL_LOSS_COEF}" \
    "${VAL_TEMPERATURE}" \
    "${VAL_TOP_P}" \
    "${ASYNC_ROUTING_FEEDBACK_ALPHA}"; do
    if [[ ! "${value}" =~ ^[0-9]+([.][0-9]*)?([eE][+-]?[0-9]+)?$ ]]; then
        echo "Expected a nonnegative number, got: ${value}" >&2
        exit 2
    fi
done

for value in "${VALIDATE_BEFORE}" "${VAL_DO_SAMPLE}" "${DUMP_ROLLOUTS}"; do
    if [[ "${value}" != true && "${value}" != false ]]; then
        echo "Expected true or false, got: ${value}" >&2
        exit 2
    fi
done

if [[ "${DOWNLOAD_MODEL}" != 0 && "${DOWNLOAD_MODEL}" != 1 ]]; then
    echo "DOWNLOAD_MODEL must be 0 or 1." >&2
    exit 2
fi
for value in "${MODEL_TAG}" "${RUN_KIND}" "${RUN_TAG}"; do
    if [[ ! "${value}" =~ ^[A-Za-z0-9._-]+$ ]]; then
        echo "Run and model tags may contain only letters, digits, dot, underscore, and dash: ${value}" >&2
        exit 2
    fi
done
case "${ROLLOUT_LENGTH_PROFILE}" in
    natural|controlled_low|controlled_medium|controlled_high) ;;
    *) echo "Unknown rollout length profile: ${ROLLOUT_LENGTH_PROFILE}" >&2; exit 2 ;;
esac
case "${ROLLOUT_MODE}" in
    sync|async) ;;
    *) echo "Unknown rollout mode: ${ROLLOUT_MODE}" >&2; exit 2 ;;
esac
case "${ASYNC_ROUTING_POLICY}" in
    least_requests|predicted_work) ;;
    *) echo "Unknown async routing policy: ${ASYNC_ROUTING_POLICY}" >&2; exit 2 ;;
esac

if [[ "${ROLLOUT_MODE}" == async && "${VLLM_USE_V1:-}" != 1 ]]; then
    echo "Async vLLM rollout requires VLLM_USE_V1=1; current value: ${VLLM_USE_V1:-unset}" >&2
    exit 2
fi
if [[ "${ROLLOUT_MODE}" == async ]] && { [[ -n "${ROLLOUT_POLICY}" ]] || [[ "${BENCHMARK_ROLLOUT_POLICIES}" == true ]] || [[ "${BENCHMARK_DYNAMIC_QUEUE}" == true ]]; }; then
    echo "The existing synchronous scheduler hooks cannot be combined with async rollout mode." >&2
    exit 2
fi
if [[ "${ROLLOUT_MODE}" == async && "${ASYNC_ROUTING_POLICY}" == predicted_work && "${ASYNC_AGENT_WORKERS}" != 1 ]]; then
    echo "Predicted-work async routing requires ASYNC_AGENT_WORKERS=1 for globally consistent pressure state." >&2
    exit 2
fi

MAX_MODEL_LEN=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
TOTAL_TRAJECTORIES=$((TRAIN_BATCH_SIZE * ROLLOUT_N))

if (( MAX_PROMPT_LENGTH == 0 || MAX_RESPONSE_LENGTH == 0 || TRAIN_BATCH_SIZE == 0 || ROLLOUT_N == 0 || DYNAMIC_QUEUE_GROUP_SIZE == 0 )); then
    echo "Prompt/response lengths, batch size, rollout count, and dynamic queue group size must be positive." >&2
    exit 2
fi
if (( PPO_MICRO_BATCH_SIZE == 0 || PPO_MINI_BATCH_SIZE % PPO_MICRO_BATCH_SIZE != 0 )); then
    echo "PPO_MINI_BATCH_SIZE must be divisible by PPO_MICRO_BATCH_SIZE." >&2
    exit 2
fi
if (( PPO_MINI_BATCH_SIZE > TRAIN_BATCH_SIZE )); then
    echo "PPO_MINI_BATCH_SIZE (${PPO_MINI_BATCH_SIZE}) must not exceed TRAIN_BATCH_SIZE (${TRAIN_BATCH_SIZE}) in veRL v0.5." >&2
    exit 2
fi
if (( TOTAL_TRAJECTORIES % PPO_MINI_BATCH_SIZE != 0 )); then
    echo "Total trajectories (${TOTAL_TRAJECTORIES}) must be divisible by PPO_MINI_BATCH_SIZE (${PPO_MINI_BATCH_SIZE})." >&2
    exit 2
fi
if (( MAX_NUM_BATCHED_TOKENS < MAX_MODEL_LEN )); then
    echo "MAX_NUM_BATCHED_TOKENS must be at least MAX_MODEL_LEN=${MAX_MODEL_LEN} when chunked prefill is disabled." >&2
    exit 2
fi
if (( N_GPUS == 0 || TENSOR_PARALLEL_SIZE == 0 || N_GPUS % TENSOR_PARALLEL_SIZE != 0 )); then
    echo "N_GPUS must be positive and divisible by TENSOR_PARALLEL_SIZE." >&2
    exit 2
fi

RUN_ID="${RUN_KIND}-${MODEL_TAG}-${RUN_TAG}-${SLURM_JOB_ID:-interactive}"
GPU_LOG="${VERL_STORAGE}/profiles/${RUN_ID}-gpu.csv"
ROLLOUT_DIR="${VERL_STORAGE}/rollouts/${RUN_ID}/train"

if [[ "${DOWNLOAD_MODEL}" == 1 ]]; then
    export MODEL_PATH
    "${VERL_V100_ENV}/bin/python" -c \
        'import os; from huggingface_hub import snapshot_download; snapshot_download(os.environ["MODEL_PATH"])'
fi

echo "RUN_ID=${RUN_ID}"
echo "MODEL_PATH=${MODEL_PATH}"
echo "WORKLOAD=${TRAIN_BATCH_SIZE} prompts x ${ROLLOUT_N} responses = ${TOTAL_TRAJECTORIES} trajectories/step"
echo "CONTEXT=${MAX_PROMPT_LENGTH} prompt + ${MAX_RESPONSE_LENGTH} response = ${MAX_MODEL_LEN} max tokens"
echo "SYSTEM=${N_GPUS} GPUs, tensor_parallel=${TENSOR_PARALLEL_SIZE}, actor_lr=${ACTOR_LR}"
echo "ROLLOUT_MODE=${ROLLOUT_MODE}, async_agent_workers=${ASYNC_AGENT_WORKERS}, vllm_v1=${VLLM_USE_V1:-unset}"
echo "ASYNC_ROUTING=${ASYNC_ROUTING_POLICY}, feedback_alpha=${ASYNC_ROUTING_FEEDBACK_ALPHA}"
echo "ROLLOUT_LENGTH_PROFILE=${ROLLOUT_LENGTH_PROFILE}"
echo "OBSERVABILITY=validate_before=${VALIDATE_BEFORE}, test_freq=${TEST_FREQ}, save_freq=${SAVE_FREQ}, dump_rollouts=${DUMP_ROLLOUTS}"

nvidia-smi
"${VERL_V100_ENV}/bin/python" -c \
    'import ray, torch, transformers, verl, vllm; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), "torch", torch.__version__, "cuda", torch.version.cuda, "ray", ray.__version__, "vllm", vllm.__version__, "transformers", transformers.__version__)'

nvidia-smi \
    --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
    --format=csv \
    --loop=1 >"${GPU_LOG}" &
MONITOR_PID=$!
trap 'kill "${MONITOR_PID}" 2>/dev/null || true' EXIT

TRAIN_CMD=(
    "${VERL_V100_ENV}/bin/python" -m verl.trainer.main_ppo
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    "data.train_files=${VERL_STORAGE}/data/gsm8k/train.parquet"
    "data.val_files=${VERL_STORAGE}/data/gsm8k/test.parquet"
    "data.train_batch_size=${TRAIN_BATCH_SIZE}"
    "data.max_prompt_length=${MAX_PROMPT_LENGTH}"
    "data.max_response_length=${MAX_RESPONSE_LENGTH}"
    data.filter_overlong_prompts=True
    data.truncation=error
    data.shuffle=False
    "actor_rollout_ref.model.path=${MODEL_PATH}"
    actor_rollout_ref.model.use_remove_padding=False
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    "actor_rollout_ref.actor.optim.lr=${ACTOR_LR}"
    "actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}"
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE}"
    actor_rollout_ref.actor.ppo_epochs=1
    actor_rollout_ref.actor.use_dynamic_bsz=False
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.use_kl_loss=True
    "actor_rollout_ref.actor.kl_loss_coef=${KL_LOSS_COEF}"
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
    +actor_rollout_ref.actor.fsdp_config.model_dtype=fp32
    +actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype=fp16
    +actor_rollout_ref.actor.fsdp_config.mixed_precision.reduce_dtype=fp32
    +actor_rollout_ref.actor.fsdp_config.mixed_precision.buffer_dtype=fp32
    actor_rollout_ref.rollout.name=vllm
    "actor_rollout_ref.rollout.mode=${ROLLOUT_MODE}"
    "actor_rollout_ref.rollout.agent.num_workers=${ASYNC_AGENT_WORKERS}"
    actor_rollout_ref.rollout.dtype=float16
    "actor_rollout_ref.rollout.temperature=${ROLLOUT_TEMPERATURE}"
    "actor_rollout_ref.rollout.top_p=${ROLLOUT_TOP_P}"
    "actor_rollout_ref.rollout.top_k=${ROLLOUT_TOP_K}"
    "actor_rollout_ref.rollout.tensor_model_parallel_size=${TENSOR_PARALLEL_SIZE}"
    "actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}"
    actor_rollout_ref.rollout.enforce_eager=True
    actor_rollout_ref.rollout.free_cache_engine=True
    "actor_rollout_ref.rollout.n=${ROLLOUT_N}"
    "actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN}"
    "actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS}"
    "actor_rollout_ref.rollout.max_num_seqs=${MAX_NUM_SEQS}"
    actor_rollout_ref.rollout.enable_chunked_prefill=False
    +actor_rollout_ref.rollout.enable_prefix_caching=False
    "+actor_rollout_ref.rollout.seed=${ROLLOUT_SEED}"
    "+actor_rollout_ref.rollout.length_profile=${ROLLOUT_LENGTH_PROFILE}"
    "actor_rollout_ref.rollout.val_kwargs.do_sample=${VAL_DO_SAMPLE}"
    "actor_rollout_ref.rollout.val_kwargs.temperature=${VAL_TEMPERATURE}"
    "actor_rollout_ref.rollout.val_kwargs.top_p=${VAL_TOP_P}"
    "actor_rollout_ref.rollout.val_kwargs.top_k=${VAL_TOP_K}"
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    +actor_rollout_ref.ref.fsdp_config.model_dtype=fp16
    +actor_rollout_ref.ref.fsdp_config.mixed_precision.param_dtype=fp16
    +actor_rollout_ref.ref.fsdp_config.mixed_precision.reduce_dtype=fp32
    +actor_rollout_ref.ref.fsdp_config.mixed_precision.buffer_dtype=fp32
    trainer.balance_batch=True
    trainer.critic_warmup=0
    'trainer.logger=["console"]'
    trainer.project_name=adaptive-rollout-baselines
    "trainer.experiment_name=${RUN_ID}"
    "trainer.n_gpus_per_node=${N_GPUS}"
    trainer.nnodes=1
    "trainer.val_before_train=${VALIDATE_BEFORE}"
    "trainer.test_freq=${TEST_FREQ}"
    "trainer.save_freq=${SAVE_FREQ}"
    "trainer.total_training_steps=${TOTAL_TRAINING_STEPS}"
    trainer.resume_mode=disable
    "trainer.default_local_dir=${VERL_STORAGE}/checkpoints/${RUN_ID}"
)

if [[ "${ROLLOUT_MODE}" == async ]]; then
    TRAIN_CMD+=(
        data.return_raw_chat=True
        "+actor_rollout_ref.rollout.agent.routing_policy=${ASYNC_ROUTING_POLICY}"
        "+actor_rollout_ref.rollout.agent.routing_feedback_alpha=${ASYNC_ROUTING_FEEDBACK_ALPHA}"
    )
fi

if [[ "${DUMP_ROLLOUTS}" == true ]]; then
    mkdir -p "${ROLLOUT_DIR}"
    TRAIN_CMD+=("trainer.rollout_data_dir=${ROLLOUT_DIR}")
fi

if [[ -n "${ROLLOUT_POLICY}" ]]; then
    case "${ROLLOUT_POLICY}" in
        static|round_robin|history|tail|dynamic) TRAIN_CMD+=("+trainer.rollout_policy=${ROLLOUT_POLICY}") ;;
        *) echo "Unknown rollout policy: ${ROLLOUT_POLICY}" >&2; exit 2 ;;
    esac
fi

case "${BENCHMARK_ROLLOUT_POLICIES}" in
    true) TRAIN_CMD+=("+trainer.benchmark_rollout_policies=true") ;;
    false) ;;
    *) echo "BENCHMARK_ROLLOUT_POLICIES must be true or false" >&2; exit 2 ;;
esac

case "${BENCHMARK_DYNAMIC_QUEUE}" in
    true)
        TRAIN_CMD+=("+trainer.benchmark_dynamic_queue=true")
        TRAIN_CMD+=("+trainer.dynamic_queue_group_size=${DYNAMIC_QUEUE_GROUP_SIZE}")
        ;;
    false)
        if [[ "${ROLLOUT_POLICY}" == dynamic ]]; then
            TRAIN_CMD+=("+trainer.dynamic_queue_group_size=${DYNAMIC_QUEUE_GROUP_SIZE}")
        fi
        ;;
    *) echo "BENCHMARK_DYNAMIC_QUEUE must be true or false" >&2; exit 2 ;;
esac

if [[ "${BENCHMARK_ROLLOUT_POLICIES}" == true && "${BENCHMARK_DYNAMIC_QUEUE}" == true ]]; then
    echo "Static-policy and dynamic-queue comparisons cannot run together." >&2
    exit 2
fi

"${TRAIN_CMD[@]}"
