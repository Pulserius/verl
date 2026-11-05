#!/usr/bin/env bash
#SBATCH --job-name=verl-grpo-quality-v100
#SBATCH --account=cis260267p
#SBATCH --partition=GPU-shared
#SBATCH --gpus=v100-32:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=5
#SBATCH --output=/ocean/projects/cis260267p/hchen58/verl_project/logs/%x-%j.out
#SBATCH --error=/ocean/projects/cis260267p/hchen58/verl_project/logs/%x-%j.err

set -euo pipefail

# Measure validation reward before training and after step 25. Do not save a
# checkpoint, which avoids about 6 GB of output.
export RUN_KIND="${RUN_KIND:-quality-anchor-v100}"
export RUN_TAG="${RUN_TAG:-b8-n4-cap512}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-512}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
export ROLLOUT_N="${ROLLOUT_N:-4}"
export PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-8}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-25}"
export ACTOR_LR="${ACTOR_LR:-1e-6}"
export N_GPUS=1
export TENSOR_PARALLEL_SIZE=1
export VALIDATE_BEFORE=true
export TEST_FREQ=999999
export SAVE_FREQ=-1
export DUMP_ROLLOUTS=false

exec bash /jet/home/hchen58/verl/local/grpo_baseline/run_v100_grpo.sh
