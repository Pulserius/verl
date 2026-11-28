# Course-project GRPO experiment runbook

For the architecture, implementation map, experiment reasoning, validated
findings, and cross-machine recovery procedure, start with
[`HANDOFF.md`](HANDOFF.md).

On PSC, these scripts keep the veRL environment, model cache, data, logs, and profiles
under `/ocean/projects/cis260267p/hchen58/verl_project`. Nothing is installed
with Conda and no Python environment is written to the 25 GB home filesystem.
The system Anaconda module supplies only the Python 3.12 interpreter used by
`uv`.

## AWS T4 setup and validation

The AWS setup uses the 580-server NVIDIA compute driver and an isolated Python
3.12 environment in `outputs/grpo-aws`. `nvidia-smi` should list the four T4s.
PyTorch should be able to allocate a CUDA tensor. Run the commands from the
repository root.

The optional asynchronous vLLM V1 path also JIT-compiles a small CUDA helper.
Install its host compiler dependencies before running the async smoke:

```bash
sudo apt-get install -y gcc python3.12-dev
```

### Prepare a fresh environment

With `uv` available, extract veRL v0.5.0 from the local Git tag and apply the
T4 compatibility patch. It enables padded FP16 training with PyTorch SDPA
and lets the launcher control vLLM prefix caching.

```bash
source local/grpo_baseline/aws_env.sh
mkdir -p "$VERL_V100_SOURCE"
git archive v0.5.0 | tar -xf - -C "$VERL_V100_SOURCE"
git apply --directory=outputs/grpo-aws/source/verl-v0.5.0 local/grpo_baseline/verl-v0.5-t4.patch
git apply --directory=outputs/grpo-aws/source/verl-v0.5.0 local/grpo_baseline/verl-v0.5-rollout-scheduler.patch
git apply --directory=outputs/grpo-aws/source/verl-v0.5.0 local/grpo_baseline/verl-v0.5-scheduler-optimization.patch
git apply --directory=outputs/grpo-aws/source/verl-v0.5.0 local/grpo_baseline/verl-v0.5-controlled-length-profiles.patch
git apply --directory=outputs/grpo-aws/source/verl-v0.5.0 local/grpo_baseline/verl-v0.5-dynamic-rollout-queue.patch
git apply --directory=outputs/grpo-aws/source/verl-v0.5.0 local/grpo_baseline/verl-v0.5-async-routing.patch
cp local/grpo_baseline/rollout_scheduling.py "$VERL_V100_SOURCE/verl/utils/rollout_scheduling.py"
cp local/grpo_baseline/async_routing.py "$VERL_V100_SOURCE/verl/utils/async_routing.py"
uv --no-config venv --python 3.12 "$VERL_V100_ENV"
uv --no-config pip install --python "$VERL_V100_ENV/bin/python" \
    --constraint local/grpo_baseline/constraints-v100.txt \
    --editable "$VERL_V100_SOURCE[vllm]" xformers torchvision torchaudio
uv --no-config pip freeze --python "$VERL_V100_ENV/bin/python" > "$VERL_STORAGE/packages.txt"

"$VERL_V100_ENV/bin/python" - "$MODEL_PATH" <<'PY'
import sys
from huggingface_hub import snapshot_download

snapshot_download(
    "Qwen/Qwen2.5-0.5B-Instruct",
    revision="7ae557604adf67be50417f59c2c2f167def9a775",
    local_dir=sys.argv[1],
    allow_patterns=["config.json", "generation_config.json", "tokenizer*.json", "vocab.json", "merges.txt", "model.safetensors"],
)
PY
(cd "$VERL_V100_SOURCE" && "$VERL_V100_ENV/bin/python" examples/data_preprocess/gsm8k.py \
    --local_dir "$VERL_STORAGE/data/gsm8k")
```

### Run two-step smoke tests

Each step samples four answers for each of four math prompts and runs scoring
and the GRPO actor update. The 128-token answer cap keeps smoke tests small.

```bash
(
    set -e
    source local/grpo_baseline/aws_env.sh
    for gpu_count in 1 2; do
        visible_devices=0
        if [[ "$gpu_count" == 2 ]]; then visible_devices=0,1; fi
        CUDA_VISIBLE_DEVICES="$visible_devices" \
        VERL_GRPO_ENV_FILE="$PWD/local/grpo_baseline/aws_env.sh" \
        N_GPUS="$gpu_count" RUN_TAG="smoke-${gpu_count}gpu" TOTAL_TRAINING_STEPS=2 \
        TRAIN_BATCH_SIZE=4 ROLLOUT_N=4 PPO_MINI_BATCH_SIZE=4 PPO_MICRO_BATCH_SIZE=1 \
        MAX_RESPONSE_LENGTH=128 MAX_NUM_BATCHED_TOKENS=1024 MAX_NUM_SEQS=16 \
        bash local/grpo_baseline/run_v100_grpo.sh > "$VERL_STORAGE/logs/smoke-${gpu_count}gpu.log" 2>&1
    done
)
```

To check the planned workload size, run two steps with the launcher's defaults
of eight prompts, four responses per prompt, and a 512-token response cap.

```bash
source local/grpo_baseline/aws_env.sh
CUDA_VISIBLE_DEVICES=0,1 VERL_GRPO_ENV_FILE="$PWD/local/grpo_baseline/aws_env.sh" \
    N_GPUS=2 RUN_TAG=smoke-2gpu-cap512 TOTAL_TRAINING_STEPS=2 \
    bash local/grpo_baseline/run_v100_grpo.sh > "$VERL_STORAGE/logs/smoke-2gpu-cap512.log" 2>&1
```

### Replay saved rollout lengths on CPU

The first five batches supply initial response-length estimates. Each later
batch uses only earlier observations. The scheduling metric is the response
token count assigned to the busiest worker.

```bash
source local/grpo_baseline/aws_env.sh
"$VERL_V100_ENV/bin/python" local/grpo_baseline/analyze_midterm.py trace \
    --trace-dir artifacts/midterm_2026_11_04/rollouts/qwen25_fixed_trace \
    --model "$MODEL_PATH" --history-warmup-steps 5 \
    --summary-output "$VERL_STORAGE/results/trace-summary.csv" \
    --schedule-output "$VERL_STORAGE/results/length-aware-replay.csv"
```

### Benchmark live rollout dispatch

The launcher uses two GPUs, frozen weights, and 25 training steps. Each policy
owns the same number of requests on each worker. Static dispatch uses the
original contiguous chunks. Round-robin alternates workers. History-based
dispatch uses prompt length plus the mean response length from earlier batches
in the same 16-token prompt bucket, falling back to the global mean for a new
bucket. It places expensive requests first on the worker with the lowest
predicted load that still has room in its chunk.

The controller restores the request order before reward scoring and GRPO
grouping. All policies seed each logical request individually. The summary
checks prompt hashes and counts batches with identical generated token hashes.
The worker finish gap measures the elapsed time between the first and last
worker returning from vLLM generation. The scheduling metric measures work
on the controller before dispatch and after collection, including seed setup
and order restoration. The first five steps serve as warmup.

```bash
bash local/grpo_baseline/run_aws_scheduler.sh static 0
bash local/grpo_baseline/run_aws_scheduler.sh history 0
bash local/grpo_baseline/run_aws_scheduler.sh round_robin 0
python3 local/grpo_baseline/summarize_scheduler.py \
    outputs/grpo-aws/logs/scheduler-b8-n4-*.log \
    --output-dir outputs/grpo-aws/results
```

### Compare schedulers on four GPUs

Each batch contains eight prompts with three sampled answers per prompt and
six requests per GPU. The longest-response policy (`tail`) uses the same
history-based estimates as `history`. Its assignment score is the predicted
total prompt and response tokens on a worker plus four times its longest
predicted response. The multiplier is a fixed heuristic selected during CPU
replay. The live comparison measures generation time directly.

For the replay, omit one answer position per prompt from the saved midterm
trace. Repeat for all four positions and score steps 6 through 25 in each
pass. The four passes reuse the same trace batches. The oracle placement
uses completed response lengths to estimate headroom in the token-load proxy.

The frozen-weight comparison times round-robin, history, and `tail` on each
batch. It repeats all six possible orders to balance position effects and
uses the round-robin output for the training path. Each policy keeps its own
history from earlier steps. The first six steps are warmup, followed by 24
matched measurements per seed. The trainer's full-step time includes all
three rollouts.

```bash
bash local/grpo_baseline/run_aws_scheduler_comparison.sh 0 30
bash local/grpo_baseline/run_aws_scheduler_comparison.sh 1 30
python3 local/grpo_baseline/summarize_scheduler_comparison.py \
    outputs/grpo-aws/logs/scheduler-g4-b8-n3-compare-seed*-steps30.log \
    --output-dir outputs/grpo-aws/results/four-gpu-comparison
```

### Audit proposal evaluation metrics

After the complete two- and four-GPU scheduler runs are present, generate the
proposal-aligned metric audit without launching veRL:

```bash
python3 local/grpo_baseline/audit_scheduler_metrics.py \
    --storage-dir outputs/grpo-aws \
    --output-dir outputs/grpo-aws/results/proposal-metrics
```

The audit validates every measured request assignment and writes policy-level,
step-level, and worker-level tables. It adds trajectory throughput, worker-time
coefficients of variation, prompt and response distributions, paired descriptive
bootstrap intervals, and whole-process GPU utilization and memory summaries.
The GPU profiles cover the model-resident interval of the full veRL process and
cannot isolate rollout utilization from weight synchronization or actor work.

### Analyze scheduling headroom

Use the validated Phase 1 worker table and raw matched four-GPU records to
cross-validate a completion-time model, evaluate causal response-length
predictors, and replay oracle and deployable scheduling policies:

```bash
source local/grpo_baseline/aws_env.sh
"$VERL_V100_ENV/bin/python" local/grpo_baseline/analyze_scheduler_ceiling.py \
    --storage-dir outputs/grpo-aws \
    --phase1-dir outputs/grpo-aws/results/proposal-metrics \
    --output-dir outputs/grpo-aws/results/scheduler-ceiling
```

The analysis trains each latency-model fold on one live seed and evaluates it
on the other. Every causal response estimate uses only earlier rollout steps.
Counterfactual makespans are model predictions used to screen policies; they
must not be reported as measured latency improvements. The live data contains
exactly six requests per GPU, so adaptive-count replay rows are explicitly
marked out-of-distribution and excluded from the live-test decision gate. The
perfect-information equal-count policy uses 20 deterministic random restarts
plus pairwise-swap local search to test the robustness of its headroom estimate.

### Run controlled response-variance and worker-count experiments

Phase 3 uses synthetic per-request response budgets tied to the same 16-token
prompt buckets observed by the history scheduler. Low, medium, and high profiles
use budgets `(224, 256, 288)`, `(128, 256, 384)`, and `(32, 256, 512)` tokens.
Generation ignores EOS and the response mask preserves the exact requested
budget, so every policy performs the same amount of decoding work even when its
sampled token content differs. These are scheduler stress tests, not natural
GSM8K response distributions.

```bash
for profile in low medium high; do
    for seed in 0 1; do
        bash local/grpo_baseline/run_aws_scheduler_phase3.sh 4 "$profile" "$seed" 30
    done
done
for seed in 0 1; do
    bash local/grpo_baseline/run_aws_scheduler_phase3.sh 2 high "$seed" 30
done

python3 local/grpo_baseline/analyze_phase3_experiments.py \
    --storage-dir outputs/grpo-aws \
    --phase1-dir outputs/grpo-aws/results/proposal-metrics \
    --output-dir outputs/grpo-aws/results/phase3-controlled
```

The analyzer requires the complete eight-run matrix, validates every realized
response budget and assignment, and checks prompt identity across profiles and
worker counts. It reports paired scheduler effects, matched two-versus-four-GPU
scaling, full-process GPU profiles, and updated proposal coverage.

### Prototype synchronous dynamic queue dispatch

The dynamic prototype keeps the FSDP/vLLM rollout model resident while four GPU
workers pull three-request GRPO prompt groups from a shared Ray queue. Jobs use
past-only response history for longest-estimated-first admission, and outputs
are restored by request ID. The benchmark alternates round-robin and dynamic
execution on identical prompts and exact high-variance response budgets.

```bash
for seed in 0 1; do
    bash local/grpo_baseline/run_aws_scheduler_dynamic.sh "$seed" 30 3
done

python3 local/grpo_baseline/analyze_dynamic_queue.py \
    --storage-dir outputs/grpo-aws \
    --phase3-dir outputs/grpo-aws/results/phase3-controlled \
    --output-dir outputs/grpo-aws/results/dynamic-queue
```

This synchronous design is an experimental NO-GO branch, not the default
scheduler. Each queue pull invokes a separate `LLM.generate`, so smaller batches
lose continuous-batching efficiency. The experiment isolates why efficient
work stealing needs request-level admission through veRL's asynchronous rollout
engine rather than repeated synchronous microbatches.

### Validate asynchronous rollout feasibility

Stage A starts one vLLM V1 async server per T4, sends 24 logical requests, and
requires one complete GRPO step. It is opt-in and does not alter the default
synchronous backend or launcher behavior.

```bash
bash local/grpo_baseline/run_aws_async_smoke.sh 1 0
```

The validated T4 configuration uses the V1-specific Triton attention backend.
The wrapper captures a raw log and one-second GPU profile. See
`outputs/grpo-aws/results/async-feasibility/` for the GO decision and the
compatibility-attempt ladder. This smoke is not a performance comparison:
Stage B must first prevent the async server from reapplying `rollout.n` after
the manager has expanded the logical requests.

Stage B uses one agent-loop worker so all four servers share one pressure view.
Run either the upstream cumulative least-request policy or the completion-time
policy on the exact 32/256/512-token controlled workload:

```bash
bash local/grpo_baseline/run_aws_async_routing.sh least_requests 0 2
bash local/grpo_baseline/run_aws_async_routing.sh predicted_work 0 2
```

The runtime prints one `async_rollout_benchmark` JSON record per step with
logical IDs/seeds, budgets, server assignments, predicted work, completion
times, outstanding pressure, feedback calibration, and routing overhead.
The validated Stage B smoke and exact CSVs are under
`outputs/grpo-aws/results/async-routing-stage-b/`. For the longer Stage C
evaluation, use eight steps per policy and reverse policy launch order across
the two seeds; the analyzer excludes steps 1--2 as warmup.

```bash
# Seed 0: baseline first.
bash local/grpo_baseline/run_aws_async_routing.sh least_requests 0 8
bash local/grpo_baseline/run_aws_async_routing.sh predicted_work 0 8

# Seed 1: reverse the process launch order.
bash local/grpo_baseline/run_aws_async_routing.sh predicted_work 1 8
bash local/grpo_baseline/run_aws_async_routing.sh least_requests 1 8

uv --no-config run --no-project --python outputs/grpo-aws/env/bin/python \
    local/grpo_baseline/analyze_async_routing.py \
    --storage-dir outputs/grpo-aws \
    --phase3-dir outputs/grpo-aws/results/phase3-controlled \
    --output-dir outputs/grpo-aws/results/async-routing-stage-c
```

The analyzer requires the complete four-run matrix and checks all 32 traces,
paired prompt/ID/seed/budget/length identity, canonical output order, released
pressure state, the reversed profile timestamps, and eight rollout dumps per
run. The measured result is a default-policy NO-GO: predicted-work reduced
server token-load CV by about 70% and finish gap by 0.693 s, but generation
changed by +0.16% and the slowest server by +0.011 s. See
`outputs/grpo-aws/results/async-routing-stage-c/decision.md` for the launch-
order split and claim limitations.

The portable Stage A--C handoff is
`outputs/grpo-aws/results/group19-async-routing-prototype.zip`; verify it with
the adjacent `.zip.sha256` file. The archive deliberately excludes the Python
environment, caches, model, dataset, and ignored patched runtime tree.

## Submit

Submit the one-hour L40S smoke test:

```bash
cd /jet/home/hchen58/verl
SMOKE_JOB_ID=$(sbatch --parsable local/grpo_baseline/smoke_l40s.slurm)
```

The same script can target H100 through Slurm command-line overrides:

```bash
SMOKE_JOB_ID=$(sbatch --parsable \
    --job-name=verl-grpo-smoke-h100 \
    --gpus=h100-80:1 \
    --cpus-per-task=12 \
    --export=ALL,GPU_MODULE=cuda-h100/13.3.1,HARDWARE_TAG=h100 \
    local/grpo_baseline/smoke_l40s.slurm)
```

Inspect the job and its expected start time:

```bash
squeue --jobs="${SMOKE_JOB_ID}"
squeue --start --jobs="${SMOKE_JOB_ID}"
```

Follow a log after the corresponding job starts:

```bash
tail -f /ocean/projects/cis260267p/hchen58/verl_project/logs/verl-grpo-smoke-l40s-${SMOKE_JOB_ID}.out
```

The allocation has GPU service but no RM/CPU service, so the first GPU job also
materializes the environment and downloads the data/model. These artifacts are
cached on Ocean. If the one-hour job reaches its limit during setup, submit the
same script again and it will reuse the completed downloads.

## What the smoke test proves

The run validates that the locked veRL environment can see the GPU, vLLM can
generate grouped rollouts, GSM8K's rule-based reward can score them, and FSDP
can perform a GRPO actor update. Two steps are deliberately too short to make
claims about model quality or scheduling throughput.

The key console metrics are:

- `timing_s/gen`: rollout generation time for one training step.
- `timing_per_token_ms/gen`: rollout time normalized by generated tokens.
- `perf/time_per_step`: end-to-end step latency.
- `perf/throughput`: end-to-end tokens per second per GPU.
- `response_length/*`: the generated-length distribution.

The per-second GPU trace is written under
`/ocean/projects/cis260267p/hchen58/verl_project/profiles/`.

## V100 fallback

The current main branch requires CUDA 13 and cannot run on V100. The V100 job
therefore uses a separate patched veRL v0.5 worktree and a CUDA-12 environment,
both stored under Ocean. It does not modify `llmsys_hw3`.

```bash
V100_JOB_ID=$(sbatch --parsable local/grpo_baseline/smoke_v100.slurm)
squeue --jobs="${V100_JOB_ID}"
```

The first 30-minute job also materializes the environment. If it reaches the
time limit during setup, submit the same script again; the second job reuses the
environment and download caches.

## V100 learning-sanity run

After the two-step smoke test is stable, use the learning-sanity run to check
for nonzero GSM8K rewards and a real actor update. It uses longer responses,
ten training steps, rollout dumps, final validation, and one final checkpoint.

```bash
LEARNING_JOB_ID=$(sbatch --parsable local/grpo_baseline/learning_sanity_v100.slurm)
squeue --jobs="${LEARNING_JOB_ID}"
tail -f "/ocean/projects/cis260267p/hchen58/verl_project/logs/verl-grpo-learn-v100-${LEARNING_JOB_ID}.out"
```

Artifacts are grouped by job ID under:

- `rollouts/learning-sanity-v100-<job-id>/`
- `checkpoints/learning-sanity-v100-<job-id>/`
- `profiles/learning-sanity-v100-<job-id>-gpu.csv`

## V100 response-cap and clean performance probes

The learning-sanity run showed that the training path is healthy, but its
256-token response limit clipped most sampled answers. Before freezing the
workload for scheduler comparisons, run a short 512-token probe:

```bash
CAP_JOB_ID=$(sbatch --parsable local/grpo_baseline/perf_probe_v100.slurm)
squeue --jobs="${CAP_JOB_ID}"
tail -f "/ocean/projects/cis260267p/hchen58/verl_project/logs/verl-grpo-perf-v100-${CAP_JOB_ID}.out"
```

The launcher defaults to 8 prompts, 4 responses per prompt, 512 response
tokens, and 10 steps. It disables validation, checkpointing, and rollout dumps
so their work does not contaminate the timing or consume storage. Inspect
`response_length/clip_ratio`; the response cap is suitable for scheduler
experiments when the ratio is reasonably small (target below 0.10).

After choosing the cap, collect a 25-step single-GPU baseline and discard the
first five warmup steps when calculating performance statistics:

```bash
PERF_JOB_ID=$(sbatch --parsable \
    --export=ALL,MAX_RESPONSE_LENGTH=512,TOTAL_TRAINING_STEPS=25,RUN_TAG=baseline-cap512 \
    local/grpo_baseline/perf_probe_v100.slurm)
```

The same launcher supports controlled ablations. For example, these preserve
32 trajectories per step while changing the number of responses per prompt:

```bash
N2_JOB_ID=$(sbatch --parsable \
    --export=ALL,TRAIN_BATCH_SIZE=16,ROLLOUT_N=2,PPO_MINI_BATCH_SIZE=8,RUN_TAG=b16-n2 \
    local/grpo_baseline/perf_probe_v100.slurm)
N8_JOB_ID=$(sbatch --parsable \
    --export=ALL,TRAIN_BATCH_SIZE=4,ROLLOUT_N=8,PPO_MINI_BATCH_SIZE=8,RUN_TAG=b4-n8 \
    local/grpo_baseline/perf_probe_v100.slurm)
```

Change one experimental factor at a time. The model, data order, optimizer,
sampling settings, and rollout seed are fixed by the launcher.

Run the performance launcher inside an existing one-V100 interactive
allocation with:

```bash
interact -A cis260267p -p GPU-shared --gres=gpu:v100-32:1 -n 5 -t 00:30:00

cd /jet/home/hchen58/verl
set -o pipefail

MAX_RESPONSE_LENGTH=512 \
TOTAL_TRAINING_STEPS=25 \
RUN_TAG=baseline-cap512-r2 \
bash local/grpo_baseline/perf_probe_v100.slurm 2>&1 \
  | tee "/ocean/projects/cis260267p/hchen58/verl_project/logs/interactive-perf-${SLURM_JOB_ID}-r2.out"
```

The shared implementation automatically disables Ray task-event reporting to
avoid the Ray 2.43 actor-shutdown race seen after otherwise successful runs.

## V100 quality anchor

The quality anchor uses the same 25-step learning workload, validates before
training and after step 25, and does not save a checkpoint. The two validation
passes are intentionally part of this quality run, not part of a performance
measurement.

Submit it as a batch job:

```bash
QUALITY_JOB_ID=$(sbatch --parsable local/grpo_baseline/quality_anchor_v100.slurm)
squeue --jobs="${QUALITY_JOB_ID}"
tail -f "/ocean/projects/cis260267p/hchen58/verl_project/logs/verl-grpo-quality-v100-${QUALITY_JOB_ID}.out"
```

Or request a one-V100 interactive allocation and run it there:

```bash
interact -A cis260267p -p GPU-shared --gres=gpu:v100-32:1 -n 5 -t 00:30:00

cd /jet/home/hchen58/verl
set -o pipefail
bash local/grpo_baseline/quality_anchor_v100.slurm 2>&1 \
  | tee "/ocean/projects/cis260267p/hchen58/verl_project/logs/interactive-quality-${SLURM_JOB_ID}.out"
```

Look for both `Initial validation metrics` and `Final validation metrics`.
Do not mix their validation time into the clean performance baseline.

## V100 fixed-policy trace collection

The trace launcher sets the actor learning rate to zero, keeps the model fixed,
and dumps 25 steps x 32 trajectories. It does not validate or checkpoint.

Submit it as a batch job:

```bash
TRACE_JOB_ID=$(sbatch --parsable local/grpo_baseline/trace_collect_v100.slurm)
squeue --jobs="${TRACE_JOB_ID}"
tail -f "/ocean/projects/cis260267p/hchen58/verl_project/logs/verl-grpo-trace-v100-${TRACE_JOB_ID}.out"
```

Or run it in a one-V100 interactive allocation:

```bash
interact -A cis260267p -p GPU-shared --gres=gpu:v100-32:1 -n 5 -t 00:30:00

cd /jet/home/hchen58/verl
set -o pipefail
bash local/grpo_baseline/trace_collect_v100.slurm 2>&1 \
  | tee "/ocean/projects/cis260267p/hchen58/verl_project/logs/interactive-trace-${SLURM_JOB_ID}.out"
```

The log prints the exact `RUN_ID`. JSONL traces are stored under
`/ocean/projects/cis260267p/hchen58/verl_project/rollouts/<RUN_ID>/train/`.
These files are inputs to the offline static/random/greedy/oracle scheduling
comparison; they are not performance measurements because dumping adds I/O.

## V100 two-worker static baseline

The two-GPU launcher uses two rollout replicas (`N_GPUS=2`, tensor parallel
size 1) with veRL's current static equal-count dispatch. Do not change tensor
parallel size to 2: that would form one tensor-parallel inference engine and
remove the cross-worker scheduling problem.

First collect the matching fixed-policy one-GPU control in a one-V100
interactive allocation:

```bash
interact -A cis260267p -p GPU-shared --gres=gpu:v100-32:1 -n 5 -t 00:30:00

cd /jet/home/hchen58/verl
set -o pipefail
ACTOR_LR=0 \
TOTAL_TRAINING_STEPS=25 \
RUN_TAG=fixed1-b8-n4-cap512 \
bash local/grpo_baseline/perf_probe_v100.slurm 2>&1 \
  | tee "/ocean/projects/cis260267p/hchen58/verl_project/logs/interactive-fixed1-${SLURM_JOB_ID}.out"
```

Submit it as a batch job:

```bash
STATIC2_JOB_ID=$(sbatch --parsable local/grpo_baseline/static_2gpu_v100.slurm)
squeue --jobs="${STATIC2_JOB_ID}"
squeue --start --jobs="${STATIC2_JOB_ID}"
tail -f "/ocean/projects/cis260267p/hchen58/verl_project/logs/verl-grpo-static2-v100-${STATIC2_JOB_ID}.out"
```

Or request two V100s interactively:

```bash
interact -A cis260267p -p GPU-shared --gres=gpu:v100-32:2 -n 10 -t 00:30:00

cd /jet/home/hchen58/verl
set -o pipefail
bash local/grpo_baseline/static_2gpu_v100.slurm 2>&1 \
  | tee "/ocean/projects/cis260267p/hchen58/verl_project/logs/interactive-static2-${SLURM_JOB_ID}.out"
```

This is a fixed-policy systems run (`ACTOR_LR=0`) with 32 total trajectories
per step. Compare steps 6-25 against a matching one-GPU fixed-policy run, not
against a learning run whose rollout distribution changes over time.

## Optional Qwen3-0.6B workload

`Qwen/Qwen3-0.6B` is available as a secondary workload through `MODEL_PATH`.
The pinned environment has Transformers 4.51.3 and vLLM 0.8.5, both of which
contain Qwen3 support. Keep Qwen2.5-0.5B-Instruct as the primary midterm
baseline so the completed measurements remain comparable.

Qwen3 defaults to thinking mode. Its official recommendations use temperature
0.6, top-p 0.95, and top-k 20, and its reasoning responses are typically
longer. Start with a two-step, 1024-response-token compatibility smoke test in
a one-V100 interactive allocation:

```bash
interact -A cis260267p -p GPU-shared --gres=gpu:v100-32:1 -n 5 -t 00:30:00

cd /jet/home/hchen58/verl
set -o pipefail

MODEL_PATH=Qwen/Qwen3-0.6B \
DOWNLOAD_MODEL=1 \
MAX_RESPONSE_LENGTH=1024 \
MAX_NUM_BATCHED_TOKENS=4096 \
TOTAL_TRAINING_STEPS=2 \
ROLLOUT_TEMPERATURE=0.6 \
ROLLOUT_TOP_P=0.95 \
ROLLOUT_TOP_K=20 \
RUN_TAG=qwen3-thinking-smoke \
bash local/grpo_baseline/perf_probe_v100.slurm 2>&1 \
  | tee "/ocean/projects/cis260267p/hchen58/verl_project/logs/interactive-qwen3-smoke-${SLURM_JOB_ID}.out"
```

`DOWNLOAD_MODEL=1` stores the model under the Ocean-backed Hugging Face cache;
set it to 0 on later runs. Thinking-mode Qwen3 and non-thinking Qwen2.5 are
different workloads, so do not present them as a controlled scheduler
comparison. Before using Qwen3 for a quality anchor, decide whether the project
will evaluate thinking mode or create a separate `/no_think` GSM8K dataset.

## Midterm report experiment command sheet

This section is the consolidated interactive-session recipe for the midterm
baselines. Qwen2.5 is the primary controlled workload. Qwen3 thinking mode is a
useful secondary, longer-response workload, but its results must be reported in
a separate model row rather than averaged with or directly attributed to the
same factor as Qwen2.5.

The recommended order is:

1. quality anchor (learning/quality check);
2. fixed-policy trace (offline scheduling input);
3. matching fixed-policy one- and two-GPU static baselines;
4. two additional seeds for the timing baselines;
5. group-size and vLLM-capacity ablations if allocation time remains.

The quality and trace launchers deliberately do different jobs. Do not use the
quality run for timing, and do not interpret the trace run's zero learning rate
as a learning result. All commands below disable checkpoints, so the only
material storage output is the small JSONL trace from the trace launcher.

### One-GPU allocation and model preset

Start a fresh 30-minute one-V100 allocation for each long command, or run
several Qwen2.5 commands in one allocation when enough time remains:

```bash
interact -A cis260267p -p GPU-shared --gres=gpu:v100-32:1 -n 5 -t 00:30:00

cd /jet/home/hchen58/verl
set -o pipefail
LOG_ROOT=/ocean/projects/cis260267p/hchen58/verl_project/logs
```

Select exactly one model preset after entering the allocation. Use this primary
Qwen2.5 preset for the main tables:

```bash
export MODEL_PATH=Qwen/Qwen2.5-0.5B-Instruct
export MODEL_TAG=Qwen2.5-0.5B-Instruct
export MODEL_LABEL=qwen25
export DOWNLOAD_MODEL=0
export MAX_RESPONSE_LENGTH=512
export MAX_NUM_BATCHED_TOKENS=4096
export MAX_NUM_SEQS=32
export ROLLOUT_TEMPERATURE=1.0
export ROLLOUT_TOP_P=1.0
export ROLLOUT_TOP_K=-1
export VAL_DO_SAMPLE=false
export VAL_TEMPERATURE=0
export VAL_TOP_P=1.0
export VAL_TOP_K=-1
export BUDGET_LOW=1024
export BUDGET_MID=2048
export BUDGET_HIGH=4096
```

Or use this Qwen3 thinking-mode preset for a separate secondary workload. Its
smoke run clipped 29.7% of responses even at 1,024 tokens, so record the clip
ratio and do not claim this cap captures the complete natural length
distribution. Sampled validation follows Qwen3's recommended thinking-mode
decoding; it is consequently noisier than Qwen2.5's greedy validation.

```bash
export MODEL_PATH=Qwen/Qwen3-0.6B
export MODEL_TAG=Qwen3-0.6B
export MODEL_LABEL=qwen3
export DOWNLOAD_MODEL=0
export MAX_RESPONSE_LENGTH=1024
export MAX_NUM_BATCHED_TOKENS=4096
export MAX_NUM_SEQS=32
export ROLLOUT_TEMPERATURE=0.6
export ROLLOUT_TOP_P=0.95
export ROLLOUT_TOP_K=20
export VAL_DO_SAMPLE=true
export VAL_TEMPERATURE=0.6
export VAL_TOP_P=0.95
export VAL_TOP_K=20
export BUDGET_LOW=2048
export BUDGET_MID=3072
export BUDGET_HIGH=4096
```

If Qwen3 is not cached yet, set `DOWNLOAD_MODEL=1` for its first smoke run and
return it to `0` afterward.

### Compatibility smoke test

Run this only for a model/software combination that has not already passed.
It is a compatibility check, not a reportable quality or performance result:

```bash
TOTAL_TRAINING_STEPS=2 \
RUN_TAG="midterm-${MODEL_LABEL}-smoke" \
bash local/grpo_baseline/perf_probe_v100.slurm 2>&1 \
  | tee "${LOG_ROOT}/interactive-${MODEL_LABEL}-smoke-${SLURM_JOB_ID}.out"
```

### Quality anchor

This runs 25 learning steps and full GSM8K validation before and after
training. The observed Qwen2.5 training loop took roughly 6.5 minutes after
initialization (about 10.5 minutes of total GPU-profile time); Qwen3 thinking
mode is slower and should get its own allocation.

```bash
TOTAL_TRAINING_STEPS=25 \
RUN_TAG="midterm-${MODEL_LABEL}-quality" \
bash local/grpo_baseline/quality_anchor_v100.slurm 2>&1 \
  | tee "${LOG_ROOT}/interactive-${MODEL_LABEL}-quality-${SLURM_JOB_ID}.out"
```

Report both `Initial validation metrics` and `Final validation metrics`, along
with the model, decoding preset, response cap, and seed. A single 25-step run
is evidence that the training path learns; it is not a converged model-quality
claim.

### Fixed-policy trace

This collects 25 x 32 = 800 JSONL records for length analysis and offline
static/random/greedy/oracle scheduling simulation:

```bash
TOTAL_TRAINING_STEPS=25 \
ROLLOUT_SEED=0 \
RUN_TAG="midterm-${MODEL_LABEL}-trace" \
bash local/grpo_baseline/trace_collect_v100.slurm 2>&1 \
  | tee "${LOG_ROOT}/interactive-${MODEL_LABEL}-trace-${SLURM_JOB_ID}.out"
```

Verify the exact output directory from `RUN_ID` in the log. Rollout dumping
adds I/O, so use the following no-dump commands for timing comparisons.
The offline scheduler simulator/analyzer is the next implementation step and
is not yet present in this runbook; do not invent static/random/greedy/oracle
numbers from the trace until that analysis code is added and validated.

### Fixed-policy one-GPU timing baseline

Use learning rate zero so every scheduler/topology sees a stationary model.
Discard steps 1-5 as warmup and summarize steps 6-25:

```bash
ACTOR_LR=0 \
TOTAL_TRAINING_STEPS=25 \
ROLLOUT_SEED=0 \
RUN_TAG="midterm-${MODEL_LABEL}-fixed1-seed0" \
bash local/grpo_baseline/perf_probe_v100.slurm 2>&1 \
  | tee "${LOG_ROOT}/interactive-${MODEL_LABEL}-fixed1-seed0-${SLURM_JOB_ID}.out"
```

Repeat this timing command in fresh allocations with `ROLLOUT_SEED=1` and
`ROLLOUT_SEED=2`, changing `seed0` in both `RUN_TAG` and the log name. Report
the mean and variation across seeds, not only the fastest run.

### Fixed-policy two-GPU static baseline

Leave the one-GPU allocation, request two V100s, then paste the same Qwen2.5 or
Qwen3 model-preset block again because shell exports do not cross allocations:

```bash
interact -A cis260267p -p GPU-shared --gres=gpu:v100-32:2 -n 10 -t 00:30:00

cd /jet/home/hchen58/verl
set -o pipefail
LOG_ROOT=/ocean/projects/cis260267p/hchen58/verl_project/logs
# Paste one model-preset block from above here.

TOTAL_TRAINING_STEPS=25 \
ROLLOUT_SEED=0 \
RUN_TAG="midterm-${MODEL_LABEL}-static2-seed0" \
bash local/grpo_baseline/static_2gpu_v100.slurm 2>&1 \
  | tee "${LOG_ROOT}/interactive-${MODEL_LABEL}-static2-seed0-${SLURM_JOB_ID}.out"
```

Keep `TENSOR_PARALLEL_SIZE=1` as set by the wrapper. Repeat with seeds 1 and 2
only after seed 0 is stable. Compare steps 6-25 to the matching one-GPU run;
the primary scheduler baseline is the two-GPU static run itself.

### Group-size ablation

These fixed-policy runs hold the total at 32 trajectories per step while
changing responses per prompt. Run them in a one-GPU allocation with a model
preset active. The `B8_N4` case is the fixed one-GPU baseline above, so only
the two additional commands are needed:

```bash
ACTOR_LR=0 \
TRAIN_BATCH_SIZE=16 ROLLOUT_N=2 PPO_MINI_BATCH_SIZE=8 \
TOTAL_TRAINING_STEPS=25 ROLLOUT_SEED=0 \
RUN_TAG="midterm-${MODEL_LABEL}-b16-n2" \
bash local/grpo_baseline/perf_probe_v100.slurm 2>&1 \
  | tee "${LOG_ROOT}/interactive-${MODEL_LABEL}-b16-n2-${SLURM_JOB_ID}.out"

ACTOR_LR=0 \
TRAIN_BATCH_SIZE=4 ROLLOUT_N=8 PPO_MINI_BATCH_SIZE=4 \
TOTAL_TRAINING_STEPS=25 ROLLOUT_SEED=0 \
RUN_TAG="midterm-${MODEL_LABEL}-b4-n8" \
bash local/grpo_baseline/perf_probe_v100.slurm 2>&1 \
  | tee "${LOG_ROOT}/interactive-${MODEL_LABEL}-b4-n8-${SLURM_JOB_ID}.out"
```

veRL v0.5 validates the PPO mini-batch size against the number of prompts
before multiplying by `rollout.n`, so the `B4_N8` case requires
`PPO_MINI_BATCH_SIZE<=4`. For a strictly controlled group-size comparison,
rerun all three `B16_N2`, `B8_N4`, and `B4_N8` cases with
`PPO_MINI_BATCH_SIZE=4`; otherwise report the changed optimizer batching as a
limitation. Use the ablation to discuss whether within-prompt length variation
affects the scheduler workload.

### vLLM token-budget ablation

These runs keep the model, 32 trajectories, seed, and maximum sequence count
fixed while changing only `MAX_NUM_BATCHED_TOKENS`. The model presets provide
valid low/mid/high budgets for their different context lengths:

```bash
ACTOR_LR=0 MAX_NUM_BATCHED_TOKENS="${BUDGET_LOW}" MAX_NUM_SEQS=32 \
TOTAL_TRAINING_STEPS=25 ROLLOUT_SEED=0 \
RUN_TAG="midterm-${MODEL_LABEL}-budget-low" \
bash local/grpo_baseline/perf_probe_v100.slurm 2>&1 \
  | tee "${LOG_ROOT}/interactive-${MODEL_LABEL}-budget-low-${SLURM_JOB_ID}.out"

ACTOR_LR=0 MAX_NUM_BATCHED_TOKENS="${BUDGET_MID}" MAX_NUM_SEQS=32 \
TOTAL_TRAINING_STEPS=25 ROLLOUT_SEED=0 \
RUN_TAG="midterm-${MODEL_LABEL}-budget-mid" \
bash local/grpo_baseline/perf_probe_v100.slurm 2>&1 \
  | tee "${LOG_ROOT}/interactive-${MODEL_LABEL}-budget-mid-${SLURM_JOB_ID}.out"

ACTOR_LR=0 MAX_NUM_BATCHED_TOKENS="${BUDGET_HIGH}" MAX_NUM_SEQS=32 \
TOTAL_TRAINING_STEPS=25 ROLLOUT_SEED=0 \
RUN_TAG="midterm-${MODEL_LABEL}-budget-high" \
bash local/grpo_baseline/perf_probe_v100.slurm 2>&1 \
  | tee "${LOG_ROOT}/interactive-${MODEL_LABEL}-budget-high-${SLURM_JOB_ID}.out"
```

The high Qwen2.5 budget is the existing fixed one-GPU baseline, and the high
Qwen3 budget is its smoke-tested setting, so those runs do not need to be
duplicated when their other settings and seed match. Prioritize the Qwen2.5
core runs for the midterm; Qwen3 ablations are optional until the primary
one-/two-GPU comparison and offline trace analysis are complete.

## Shared launcher parameters

`run_v100_grpo.sh` is the shared implementation used by the wrappers and is
not normally invoked directly. Common safe overrides include:

- `MODEL_PATH` and `MODEL_TAG`
- `TRAIN_BATCH_SIZE`, `ROLLOUT_N`, and `PPO_MINI_BATCH_SIZE`
- `MAX_RESPONSE_LENGTH`, `MAX_NUM_BATCHED_TOKENS`, and `MAX_NUM_SEQS`
- `TOTAL_TRAINING_STEPS`, `ROLLOUT_SEED`, and `RUN_TAG`
- `ROLLOUT_TEMPERATURE`, `ROLLOUT_TOP_P`, and `ROLLOUT_TOP_K`
- `ROLLOUT_MODE` (`sync` by default) and `ASYNC_AGENT_WORKERS`

Every launcher prints the resolved model, workload, context, GPU topology, and
observability settings at the beginning of its log.
