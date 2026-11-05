#!/usr/bin/env bash
#SBATCH --job-name=verl-grpo-perf-v100
#SBATCH --account=cis260267p
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=5
#SBATCH --output=/ocean/projects/cis260267p/hchen58/verl_project/logs/%x-%j.out
#SBATCH --error=/ocean/projects/cis260267p/hchen58/verl_project/logs/%x-%j.err

set -euo pipefail

# Defaults: ten-step response-cap probe. Override TOTAL_TRAINING_STEPS=25
# for the clean baseline. Validation, checkpoints, and rollout dumps remain off
# so the timing path is clean and the run creates only small log/profile files.
export RUN_KIND="${RUN_KIND:-perf-v100}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-512}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
export ROLLOUT_N="${ROLLOUT_N:-4}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
export PPO_MICRO_BATCH_SIZE="${PPO_MICRO_BATCH_SIZE:-2}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-4096}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-10}"
export ACTOR_LR="${ACTOR_LR:-1e-6}"
export N_GPUS=1
export TENSOR_PARALLEL_SIZE=1
export VALIDATE_BEFORE=false
export TEST_FREQ=-1
export SAVE_FREQ=-1
export DUMP_ROLLOUTS=false

exec bash /jet/home/hchen58/verl/local/grpo_baseline/run_v100_grpo.sh
