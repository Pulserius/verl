#!/usr/bin/env bash
#SBATCH --job-name=verl-grpo-learn-v100
#SBATCH --account=cis260267p
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=5
#SBATCH --output=/ocean/projects/cis260267p/hchen58/verl_project/logs/%x-%j.out
#SBATCH --error=/ocean/projects/cis260267p/hchen58/verl_project/logs/%x-%j.err

set -euo pipefail
set -x

module load anaconda3/2024.10-1
module load cuda/12.4.0

source /jet/home/hchen58/verl/local/grpo_baseline/common_v100_env.sh
cd "${VERL_V100_SOURCE}"

# Reuse the environment, package cache, prepared GSM8K data, and model from the
# smoke run. These guards also make the script safe to submit independently.
if [[ ! -x "${VERL_V100_ENV}/bin/python" ]]; then
    uv venv --python "$(command -v python3)" --seed "${VERL_V100_ENV}"
fi

uv pip install \
    --python "${VERL_V100_ENV}/bin/python" \
    --constraint "${V100_CONSTRAINTS}" \
    --editable "${VERL_V100_SOURCE}[vllm]"

if [[ ! -f "${VERL_STORAGE}/data/gsm8k/train.parquet" ]]; then
    "${VERL_V100_ENV}/bin/python" examples/data_preprocess/gsm8k.py \
        --local_dir "${VERL_STORAGE}/data/gsm8k"
fi

"${VERL_V100_ENV}/bin/python" -c \
    'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen2.5-0.5B-Instruct")'

nvidia-smi
"${VERL_V100_ENV}/bin/python" -c \
    'import ray, torch, transformers, verl, vllm; assert torch.cuda.is_available(); assert torch.cuda.get_device_capability(0)[0] == 7; print(torch.cuda.get_device_name(0), "torch", torch.__version__, "cuda", torch.version.cuda, "ray", ray.__version__, "vllm", vllm.__version__, "transformers", transformers.__version__)'

RUN_ID="learning-sanity-v100-${SLURM_JOB_ID:-interactive}"
ROLLOUT_DIR="${VERL_STORAGE}/rollouts/${RUN_ID}"
mkdir -p "${ROLLOUT_DIR}"

GPU_LOG="${VERL_STORAGE}/profiles/${RUN_ID}-gpu.csv"
nvidia-smi \
    --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
    --format=csv \
    --loop=1 >"${GPU_LOG}" &
MONITOR_PID=$!
trap 'kill "${MONITOR_PID}" 2>/dev/null || true' EXIT

# Learning-sanity run:
# - 8 prompts x 4 completions = 32 trajectories per step.
# - 256 response tokens reduce GSM8K answer truncation.
# - Ten steps provide a realistic chance of mixed 0/1 rewards.
# - Training and validation generations are dumped for manual inspection.
# - A positive test/save frequency makes veRL validate and save on the last step.
"${VERL_V100_ENV}/bin/python" -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    data.train_files="${VERL_STORAGE}/data/gsm8k/train.parquet" \
    data.val_files="${VERL_STORAGE}/data/gsm8k/test.parquet" \
    data.train_batch_size=8 \
    data.max_prompt_length=256 \
    data.max_response_length=256 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.shuffle=False \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-0.5B-Instruct \
    actor_rollout_ref.model.use_remove_padding=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=False \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    +actor_rollout_ref.actor.fsdp_config.model_dtype=fp32 \
    +actor_rollout_ref.actor.fsdp_config.mixed_precision.param_dtype=fp16 \
    +actor_rollout_ref.actor.fsdp_config.mixed_precision.reduce_dtype=fp32 \
    +actor_rollout_ref.actor.fsdp_config.mixed_precision.buffer_dtype=fp32 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.dtype=float16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.30 \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.max_model_len=512 \
    actor_rollout_ref.rollout.max_num_batched_tokens=2048 \
    actor_rollout_ref.rollout.max_num_seqs=32 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    +actor_rollout_ref.rollout.enable_prefix_caching=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    +actor_rollout_ref.ref.fsdp_config.model_dtype=fp16 \
    +actor_rollout_ref.ref.fsdp_config.mixed_precision.param_dtype=fp16 \
    +actor_rollout_ref.ref.fsdp_config.mixed_precision.reduce_dtype=fp32 \
    +actor_rollout_ref.ref.fsdp_config.mixed_precision.buffer_dtype=fp32 \
    trainer.balance_batch=True \
    trainer.critic_warmup=0 \
    trainer.logger='["console"]' \
    trainer.project_name=adaptive-rollout-baselines \
    trainer.experiment_name="${RUN_ID}" \
    trainer.n_gpus_per_node=1 \
    trainer.nnodes=1 \
    trainer.val_before_train=False \
    trainer.test_freq=999999 \
    trainer.save_freq=999999 \
    trainer.total_training_steps=10 \
    trainer.resume_mode=disable \
    trainer.rollout_data_dir="${ROLLOUT_DIR}/train" \
    trainer.validation_data_dir="${ROLLOUT_DIR}/validation" \
    trainer.default_local_dir="${VERL_STORAGE}/checkpoints/${RUN_ID}"

