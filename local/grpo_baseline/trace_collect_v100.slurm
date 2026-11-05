#!/usr/bin/env bash
#SBATCH --job-name=verl-grpo-trace-v100
#SBATCH --account=cis260267p
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=5
#SBATCH --output=/ocean/projects/cis260267p/hchen58/verl_project/logs/%x-%j.out
#SBATCH --error=/ocean/projects/cis260267p/hchen58/verl_project/logs/%x-%j.err

set -euo pipefail

# Freeze actor weights with LR=0 and dump all 25 x 32 generated trajectories.
# The JSONL files support length analysis and offline scheduling simulation.
export RUN_KIND="${RUN_KIND:-trace-v100}"
export RUN_TAG="${RUN_TAG:-fixed-b8-n4-cap512}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-512}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
export ROLLOUT_N="${ROLLOUT_N:-4}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-25}"
export ACTOR_LR=0
export N_GPUS=1
export TENSOR_PARALLEL_SIZE=1
export VALIDATE_BEFORE=false
export TEST_FREQ=-1
export SAVE_FREQ=-1
export DUMP_ROLLOUTS=true

exec bash /jet/home/hchen58/verl/local/grpo_baseline/run_v100_grpo.sh
