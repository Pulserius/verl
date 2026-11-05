#!/usr/bin/env bash
#SBATCH --job-name=verl-grpo-static2-v100
#SBATCH --account=cis260267p
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:2
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=10
#SBATCH --output=/ocean/projects/cis260267p/hchen58/verl_project/logs/%x-%j.out
#SBATCH --error=/ocean/projects/cis260267p/hchen58/verl_project/logs/%x-%j.err

set -euo pipefail

# TP=1 creates two data-parallel rollout workers. TP=2 would create one
# tensor-parallel engine and would not test cross-worker scheduling.
export RUN_KIND="${RUN_KIND:-static2-v100}"
export RUN_TAG="${RUN_TAG:-fixed-b8-n4-cap512}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-512}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
export ROLLOUT_N="${ROLLOUT_N:-4}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
export PPO_MICRO_BATCH_SIZE="${PPO_MICRO_BATCH_SIZE:-2}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-25}"
export ACTOR_LR=0
export N_GPUS=2
export TENSOR_PARALLEL_SIZE=1
export VALIDATE_BEFORE=false
export TEST_FREQ=-1
export SAVE_FREQ=-1
export DUMP_ROLLOUTS=false

exec bash /jet/home/hchen58/verl/local/grpo_baseline/run_v100_grpo.sh
