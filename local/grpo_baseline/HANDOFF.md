# Group 19 adaptive rollout scheduling handoff

Last updated: 2026-11-28 (UTC), after asynchronous prototype Stage C.

This document is the portable project map for a student, reviewer, or a new
Codex session after the original AWS instance is unavailable. It explains the
system, code layout, experimental reasoning, validated results, and recovery
procedure. The command-level runbook remains in `local/grpo_baseline/README.md`;
the result directories contain the machine-readable evidence.

## 1. Current status in one page

The project studies whether veRL GRPO rollout generation can be accelerated by
assigning requests to rollout workers using predicted completion work instead
of the original fixed partition. The implementation and experiments currently
support seven conclusions:

1. A causal, history-based scheduler can greatly reduce imbalance in assigned
   response-token load. Under the controlled high-variance four-GPU workload,
   token-load CV fell by about 54% for `history` and 51% for `tail`.
2. Better token balance did not translate into a material synchronous rollout
   latency improvement. The best controlled result was `tail` at -0.33%, and
   its descriptive latency interval crossed zero.
3. Offline modeling predicted only -1.15% equal-request oracle headroom, below
   the predeclared 2% live-test gate. This explains why further static
   assignment heuristics were deprioritized.
4. A real synchronous work-stealing prototype was 25.79% slower because it
   fragmented each GPU's rollout into separate `LLM.generate` calls. The next
   justified direction is asynchronous request-level admission, which lets
   vLLM retain continuous batching.
5. The upstream asynchronous path is feasible on the four T4s after selecting
   the vLLM V1 Triton backend and installing its host compiler dependencies.
   Four servers returned 24 logical trajectories and completed one GRPO step;
   this is a compatibility result, not yet a scheduler speed result.
6. A request-level pressure-aware async scheduler is now implemented. In its
   final two-step functional pair, it reduced generation time by 1.61% and
   1.09% and reduced first-step server token-load CV from 0.324 to 0.016.
   This justified the longer controlled evaluation.
7. Across 12 post-warmup Stage C pairs, pressure-aware routing reduced server
   token-load CV by about 70% and finish gap by 0.693 s, but its slowest server
   finished 0.011 s later and generation was effectively unchanged (+0.16%).
   The policy launched first won every pair in its seed, so the balanced result
   is a NO-GO for changing the default rather than evidence of a speedup.

Code and evidence through asynchronous Stage C are preserved locally. Raw
console logs, one-second GPU traces, result tables, decision records,
manifests, and the earlier handoff ZIPs are tracked. A final convenience commit
also preserves the prepared GSM8K data and clean patched v0.5 source tree. The
cached Python environment, model weights, download caches, and generated
runtime metadata remain intentionally excluded.

## 2. System being changed

### 2.1 Original synchronous veRL workflow

For the configuration used here, one GRPO step behaves as follows:

1. The trainer reads eight GSM8K prompts.
2. Each prompt is repeated for `rollout.n` sampled responses. Most controlled
   experiments use three responses, producing 24 logical rollout requests.
3. The Ray actor-rollout worker group partitions the batch into equal contiguous
   chunks. With four rollout data-parallel workers, each GPU receives six
   requests.
4. Each worker invokes synchronous vLLM generation for its complete local
   chunk. The controller waits for every worker.
5. veRL concatenates the generated responses, computes rewards and log
   probabilities, forms GRPO advantages within each prompt's response group,
   and performs the actor update.

The step is bounded by the slowest rollout worker, but vLLM also continuously
batches the requests inside each worker's single generation call. Assignment
balance and local batching efficiency therefore both matter.

### 2.2 What the static scheduler assigns

The scheduler assigns **logical rollout requests** to rollout data-parallel
workers. One request is one prompt/response sample, not an entire prompt group,
token, model shard, training mini-batch, or physical CUDA kernel.

The controller keeps the same request count on every worker. This equal-count
constraint stays inside the distribution measured by the live completion-time
model and avoids changing GRPO semantics. After generation, responses are
restored to canonical request order before reward computation and GRPO
grouping.

The policies are:

- `static`: original contiguous equal-size chunks.
- `round_robin`: request positions alternate across workers.
- `history`: estimate response length from completed earlier steps in the same
  16-token prompt-length bucket, add prompt length, then use largest-estimated-
  work-first greedy placement on the currently lightest worker.
- `tail`: use the same causal history but score a worker by predicted total
  tokens plus four times its longest predicted response. This tries to reduce
  stragglers rather than only token sum.

The history is causal: the scheduler never observes the current response before
placing it. Unknown prompt buckets fall back to the global mean of earlier
responses. Logical requests receive deterministic per-request seeds so a
different partition does not silently change which random stream belongs to a
request.

### 2.3 Controlled workload

Natural GSM8K completions often terminate near similar lengths, leaving little
scheduling headroom. Phase 3 therefore uses deterministic response budgets
based on prompt buckets:

| Profile | Response budgets | Response standard deviation |
| --- | --- | ---: |
| low | 224, 256, 288 | 26.82 tokens |
| medium | 128, 256, 384 | 107.28 tokens |
| high | 32, 256, 512 | 201.43 tokens |

Generation ignores EOS and masks exactly the requested budget. Every compared
policy decodes the same total work, although sampled token contents can differ.
These are scheduler stress tests, not claims about the natural GSM8K length
distribution.

### 2.4 Synchronous dynamic queue

The dynamic prototype enqueues three-request GRPO prompt groups in predicted
longest-first order. Four GPU workers repeatedly pull a group from a shared Ray
queue, collectively enter the FSDP/vLLM sharding context, generate it, and
return outputs by request ID. This is real work stealing.

It is a NO-GO design. Every pull creates another synchronous `LLM.generate`
call, splitting a six-request per-GPU batch into smaller calls and discarding
continuous-batching efficiency. The queue's controller overhead was only about
9.33 ms; the dominant problem was generation fragmentation.

### 2.5 Asynchronous request-level scheduler

veRL v0.5 already has an experimental `rollout.mode=async` path. It creates one
`AsyncvLLMServer` per rollout data-parallel replica and agent-loop workers that
submit requests concurrently. Its `AsyncLLMServerManager` currently balances
new sessions by assigned request count and contains an upstream TODO for
pressure-aware routing.

The implemented prototype compares that least-request baseline with predicted-
outstanding-work routing. Requests enter running vLLM engines without closing
their current batches. Stage A established compatibility; Stage B corrected
the duplicated server-side `n=3`, added deterministic one-candidate requests,
and implemented pressure/feedback state; Stage C evaluated both policies over
two launch-order-balanced seeds. The implementation materially balances the
controlled workload but does not improve the slowest server or generation
latency in this configuration.

## 3. Repository map

### 3.1 Human-facing documents

- `local/grpo_baseline/HANDOFF.md`: this architecture, status, reasoning, and
  recovery document.
- `local/grpo_baseline/README.md`: exact setup, launch, analysis, and cluster
  commands.
- `outputs/grpo-aws/README.md`: tracked-evidence policy and diagnostic-versus-
  reportable run classification.
- `outputs/grpo-aws/results/*/README.md`: schema and interpretation of each
  generated result package.
- `outputs/grpo-aws/results/*/decision.md`: short GO/NO-GO records generated
  from validated result tables.

### 3.2 Environment and launch files

- `aws_env.sh`: AWS paths and T4 runtime settings. It points to ignored state
  under `outputs/grpo-aws/`.
- `common_env.sh`, `common_v100_env.sh`: shared PSC/V100 environment logic.
- `constraints-v100.txt`: pinned compatibility constraints.
- `run_v100_grpo.sh`: the shared GRPO launcher. Despite its historical name,
  it is also used on AWS T4 through `VERL_GRPO_ENV_FILE`.
- `run_aws_scheduler.sh`: two-GPU independent static/history/round-robin runs.
- `run_aws_scheduler_comparison.sh`: matched four-GPU static-policy comparison.
- `run_aws_scheduler_phase3.sh`: controlled low/medium/high variance matrix.
- `run_aws_scheduler_dynamic.sh`: paired synchronous queue experiment.
- `run_aws_async_smoke.sh`: staged vLLM V1 async compatibility probe.
- `run_aws_async_routing.sh`: four-T4 controlled async routing benchmark.
- `*.slurm`: PSC fallback, smoke, trace, learning-sanity, and quality jobs.

### 3.3 Scheduler and analysis code

- `rollout_scheduling.py`: shared equal-count largest-cost-first placement and
  causal `ResponseLengthHistory`.
- `summarize_scheduler.py`: parses independent scheduler records.
- `summarize_scheduler_comparison.py`: validates matched four-GPU comparisons.
- `audit_scheduler_metrics.py`: proposal Section 6 metric audit and portable
  evidence manifest.
- `analyze_scheduler_ceiling.py`: cross-seed completion-time model, causal
  predictors, oracle/deployable replay, and Phase 3 decision gate.
- `analyze_phase3_experiments.py`: validates the complete controlled workload
  matrix and computes paired policy and two-versus-four-GPU effects.
- `analyze_dynamic_queue.py`: validates dynamic assignments and produces the
  synchronous queue NO-GO record.
- `async_routing.py`: pure least-request and feedback-calibrated pressure state
  used by the asynchronous request router.
- `analyze_async_routing.py`: fail-closed Stage C identity, trace, latency,
  load-balance, GPU-profile, interval, and proposal-coverage analysis.
- `analyze_midterm.py`: earlier trace and replay utilities.

### 3.4 Patch stack

The root repository is not directly modified to run the experiments. A clean
veRL v0.5.0 tree is extracted under the ignored output directory, then these
patches are applied in order:

1. `verl-v0.5-t4.patch`: padded FP16/SDPA compatibility and T4-safe settings.
2. `verl-v0.5-rollout-scheduler.patch`: trainer hook, `RolloutDispatch`,
   deterministic request seeding, partitioning, reordering, and records.
3. `verl-v0.5-scheduler-optimization.patch`: tail policy and controlled matched
   policy-order comparison.
4. `verl-v0.5-controlled-length-profiles.patch`: exact per-request response
   budgets and response masks.
5. `verl-v0.5-dynamic-rollout-queue.patch`: shared Ray queue and synchronous
   worker-pull implementation.
6. `verl-v0.5-async-routing.patch`: deterministic async request identity,
   exact response budgets, one-candidate semantics, canonical-order checks,
   pressure-aware admission, completion feedback, and route traces.

`rollout_scheduling.py` and `async_routing.py` are copied into the extracted
tree because the patched veRL files import them. Preserve the order: later
patches are based on earlier ones.

The principal patched runtime locations are:

- `verl/trainer/ppo/ray_trainer.py`: selects normal, static-policy benchmark,
  dynamic benchmark, or upstream async generation.
- `verl/trainer/ppo/rollout_dispatch.py`: policy state, assignment, paired
  comparison ordering, queue jobs, output restoration, and JSON records.
- `verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py`: request seeds and
  controlled token budgets.
- `verl/workers/fsdp_workers.py`: synchronous dynamic queue worker loop.
- `verl/experimental/agent_loop/agent_loop.py`: async deterministic request
  construction, admission ordering, sticky routing, trace assembly, and output
  validation.
- `verl/workers/rollout/vllm_rollout/vllm_async_server.py`: enforces one vLLM
  candidate per already-expanded logical request.
- `verl/utils/async_routing.py`: pure least-request and feedback-calibrated
  predicted-outstanding-time state machine copied from
  `local/grpo_baseline/async_routing.py`.

### 3.5 Tracked evidence

- `outputs/grpo-aws/logs/`: raw stdout/stderr. Full `steps30` scheduler files
  are reportable when referenced by an analyzer. `smoke`, `steps2`,
  `phase3-g4-cap128`, and `phase3-greedy` files are retained diagnostics or
  excluded pilots.
- `outputs/grpo-aws/profiles/`: one-second `nvidia-smi` traces for the live
  processes.
- `outputs/grpo-aws/results/proposal-metrics/`: Phase 1 proposal audit.
- `outputs/grpo-aws/results/scheduler-ceiling/`: Phase 2 models and replay.
- `outputs/grpo-aws/results/phase3-controlled/`: controlled live matrix.
- `outputs/grpo-aws/results/dynamic-queue/`: synchronous queue comparison.
- `outputs/grpo-aws/results/async-feasibility/`: Stage A compatibility result,
  dependency/failure ladder, exact success metrics, and integrity manifest.
- `outputs/grpo-aws/results/async-routing-stage-b/`: Stage B implementation
  checkpoint, exact two-step paired metrics, server placement, and decision.
- `outputs/grpo-aws/results/async-routing-stage-c/`: complete two-seed paired
  evaluation, server metrics, GPU profiles, decision, and integrity manifest.
- `outputs/grpo-aws/results/*.zip`: exact offline handoff archives. They
  intentionally duplicate selected files.
- `outputs/grpo-aws/packages.txt`: installed Python versions.
- `outputs/grpo-aws/PREPARED_ASSETS.md`: provenance and integrity information
  for the committed GSM8K Parquet files and clean patched v0.5 source tree.
- `outputs/grpo-aws/data/gsm8k/`: prepared train/test Parquet inputs.
- `outputs/grpo-aws/source/verl-v0.5.0/`: clean convenience snapshot matching
  the documented six-patch reconstruction; generated runtime junk is excluded.

The ignored `env/`, `bin/`, `cache/`, and `models/` directories are
reproducible or downloaded state, not unique evidence. `data/` and `source/`
remain covered by the broad output ignore rule, but their reviewed clean files
are explicitly force-tracked for final recovery convenience.

## 4. Reconstructing the tested runtime

The tested AWS hardware was four NVIDIA T4 GPUs. The important software was
Python 3.12, PyTorch 2.6.0, Ray 2.43.0, transformers 4.51.3, and vLLM 0.8.5.
The model was `Qwen/Qwen2.5-0.5B-Instruct` at revision
`7ae557604adf67be50417f59c2c2f167def9a775`; the task was GSM8K GRPO.

Follow the `Prepare a fresh environment` section of the runbook. In summary:

1. Use `uv`, as required by the repository instructions; do not copy or commit
   the old virtual environment.
2. Extract the repository's `v0.5.0` tag to the configured storage directory.
3. Apply the six patches above in order and copy `rollout_scheduling.py` and
   `async_routing.py`.
4. Install the editable extracted source with `constraints-v100.txt`.
5. Download the pinned model revision and prepare GSM8K.
6. Run the one- or two-GPU smoke before any long experiment.

The committed prepared data and patched source can be reused directly, but the
steps above remain the authoritative way to verify or rebuild them on a new
machine. See `outputs/grpo-aws/PREPARED_ASSETS.md` for their exact provenance.

The asynchronous T4 path additionally needs a system C compiler and the
matching CPython headers for Triton's CUDA helper JIT:

```bash
sudo apt-get install -y gcc python3.12-dev
```

The successful Stage A run used `VLLM_USE_V1=1` and
`VLLM_ATTENTION_BACKEND=TRITON_ATTN_VLLM_V1`. These override the synchronous
defaults only inside the async wrapper.

CPU-only analysis can be reproduced directly from the tracked logs and
profiles. Each analyzer accepts `--storage-dir outputs/grpo-aws`; it should not
need model weights or the old Python environment.

## 5. Experiment chronology and decisions

### Phase 0: environment and baseline

T4 compatibility, pinned `uv` environment, GSM8K preparation, one/two-GPU
smokes, and a frozen-actor benchmark mode were established. Freezing actor
weights (`actor_lr=0`) keeps compared rollout policies on the same stationary
model; these runs evaluate systems performance, not training convergence.

### Phase 1: scheduler implementation and proposal audit

Two-GPU independent runs and matched four-GPU comparisons established the
measurement pipeline. The audit validates 284 measured policy steps and 856
worker-step observations. It records generation/step latency, token and
trajectory throughput, worker token/generation/completion CV, finish gap,
scheduler overhead, length distributions, reward, response clipping, GPU
utilization, memory, and power.

Natural-length results showed small and inconsistent latency effects. They
motivated a headroom analysis instead of adding heuristics blindly.

### Phase 2: optimization ceiling

The held-out completion-time model (`sum_and_longest`) achieved 0.1396 s RMSE
and 0.9707 R-squared. The best supported equal-count oracle predicted -1.15%
makespan change. The best supported causal policy predicted -0.10%. Both were
below the 2% live-test gate, so the branch was NO-GO for another natural-
workload static heuristic.

An adaptive-count oracle predicted -3.51%, but it was excluded from the gate:
the live model was trained only on six requests per GPU, so changing counts is
out of distribution.

### Phase 3: controlled variance and worker scaling

All effects below are paired live comparisons on identical prompts and exact
response budgets. Negative generation change means faster.

| Scope | Candidate | Generation change | Token-load CV change | Finish-gap change |
| --- | --- | ---: | ---: | ---: |
| 4 GPU, low | history / tail | -0.14% / -0.13% | about -18% | small |
| 4 GPU, medium | history / tail | +0.10% / +0.05% | about -56% | -0.077 / -0.082 s |
| 4 GPU, high | history / tail | -0.24% / -0.33% | -54.0% / -51.3% | -0.183 / -0.192 s |
| 2 GPU, high | history / tail | -0.03% / +0.01% | -29.1% | inconsistent by seed |

The latency intervals crossed zero. The defensible finding is therefore that
length-aware placement materially improves the load proxy and finish alignment
under high variance, but synchronous vLLM latency is insensitive at this scale.

Round-robin four-versus-two-GPU generation changed by only -0.18% (mean
two/four ratio 1.002x). More rollout workers did not provide useful scaling for
this small model and batch.

### Synchronous dynamic prototype

Across 48 paired post-warmup steps:

- generation latency: +2.134 s, or +25.79% slower;
- descriptive hierarchical bootstrap interval: [+1.355, +2.957] s;
- rollout token throughput: -15.55%;
- candidate faster fraction: 20.8%;
- worker token-load CV: +0.044 worse;
- worker finish gap: +2.630 s worse;
- driver scheduling overhead: +9.33 ms.

This is valuable negative evidence: dynamic scheduling at the wrong abstraction
boundary can be substantially worse than a static batch.

### Asynchronous Stage A feasibility

The final Stage A attempt initialized four vLLM V1 async servers, returned the
24 logical trajectories from eight prompts times three responses, completed
`training/global_step:1`, and exited normally. The successful step reported:

- generation time: 20.033 s;
- full step time: 24.490 s;
- agent-loop request time: 8.705--12.024 s;
- total prompt plus response tokens: 5,382;
- response length: 125.375 mean, 107 min, 128 max;
- maximum allocated GPU memory reported by the trainer: 4.426 GiB.

This timing includes first-run initialization/JIT effects and the unresolved
server-side `n=3` propagation. It is evidence of feasibility only. The complete
failure ladder and successful raw log/profile are in
`outputs/grpo-aws/results/async-feasibility/` and the referenced evidence files.

### Asynchronous Stage B pressure-aware routing

Stage B corrected the duplicated `n=3` server sampling, so the already-expanded
batch now creates exactly 24 one-candidate requests. It added deterministic
logical IDs and seeds, exact per-request high-variance budgets, canonical-order
validation, and a global routing state shared by all four async servers.

The new `predicted_work` policy admits the longest estimated requests first and
selects the server with the lowest projected outstanding completion seconds.
Initial estimates use the held-out Phase 2 prompt/response coefficients;
per-server bounded EWMA feedback updates the scale from observed completion
time. The upstream-compatible `least_requests` policy remains the baseline.

The final two-step seed-0 functional pair matched prompts, IDs, seeds, budgets,
and realized lengths. Predicted-work changed generation time by -1.61% on step
1 and -1.09% on step 2; full-step time changed by -1.32% and -0.77%. First-step
server token placement changed from `1120/1120/896/416` to
`896/896/896/864`, reducing population CV from 0.324 to 0.016. Routing and
accounting cost about 0.40--0.46 ms total per 24-request batch. Both processes
exited cleanly with zero active or outstanding requests.

The response-token hashes differ because vLLM V1 sampling is scheduling
dependent even with request seeds. Tensor shapes and realized response lengths
match, so Stage C treats this as a paired workload-shape experiment rather than
an identical-text comparison. Two measured pairs from one seed remain too
small for a performance conclusion.

### Asynchronous Stage C paired evaluation

Stage C ran both policies for eight steps on each of two seeds and excluded
steps 1--2 as warmup, leaving 12 matched pairs. Seed 0 launched least-request
first; seed 1 reversed the order. The fail-closed analyzer verified all 32
traces, 768 logical requests, prompts, canonical IDs, per-request seeds,
32/256/512-token budgets, realized lengths, success flags, final pressure
state, rollout dumps, and GPU profiles.

Predicted-work minus least-request over the measured pairs was:

- generation latency: +0.013 s, or +0.16%;
- descriptive hierarchical bootstrap interval: [-0.245, +0.275] s;
- full-step latency: +0.08%;
- rollout token throughput: -0.10%;
- maximum assigned response tokens: -14.35%;
- server response-token CV: -0.171, about a 70% reduction;
- server finish gap: -0.693 s;
- slowest server finish time: +0.011 s;
- routing/accounting overhead: 0.428 ms per 24-request batch.

The seed effects followed launch position: predicted-work was +2.44% slower
with zero wins when it ran second, then -2.13% faster with six wins when it ran
first. Reversing order therefore did its intended job of balancing a large
run-level drift, but two independent seeds cannot identify that drift more
precisely. The central systems result is still clear: the router makes the
other servers finish closer to the straggler, but it does not make the
straggler finish earlier. Better token balance alone is not a sufficient async
completion-time objective at this scale.

## 6. What may and may not be claimed

Safe claims:

- The implementation performs real controller-side length-aware assignment and
  preserves GRPO request ordering and group semantics.
- Controlled high variance demonstrates large reductions in assigned token
  imbalance and worker finish gap.
- Static equal-count scheduling has little latency headroom in this measured
  configuration.
- Synchronous work stealing fragments vLLM batching and is decisively slower.
- Async request admission is compatible with this pinned four-T4 runtime and is
  a motivated and implemented request-level design.
- Pressure-aware async routing balances heterogeneous request budgets at
  negligible controller cost, but did not improve the measured straggler or
  aggregate generation latency.

Do not claim:

- statistically conclusive speedups from two seeds;
- end-to-end training convergence or final model-quality improvement;
- isolated rollout GPU utilization from full-process `nvidia-smi` traces;
- that counterfactual Phase 2 predictions are measured latency;
- that controlled token budgets match natural GSM8K completions;
- that the Stage A smoke timing is comparable to the synchronous benchmarks or
  demonstrates an async speedup;
- that the two-step Stage B functional pair establishes a scheduler speedup;
- that the launch-position-aligned seed effects are independent policy
  replications or that their aggregate proves equivalence;
- that reduced token-load CV or finish gap necessarily reduces the slowest
  async server's completion time;
- that four GPUs generally fail to scale beyond this small-model workload;
- that the synchronous dynamic queue should replace veRL's dispatcher.

The bootstrap intervals are descriptive because there are only two or three
independent seeds. The benchmark freezes weights, so reward is a sanity check,
not a learning curve.

## 7. Artifact integrity and offline use

The result directories contain SHA-256 manifests covering their portable
source, raw evidence, and generated tables. Three particularly important handoff
archives are:

- `group19-phase3-controlled-experiments.zip`:
  `6f785daf875644d7e0ae9d63c48caf30d3f9590f953c8e44ecdb99d6c84a0c63`
- `group19-dynamic-queue-prototype.zip`:
  `12db8c5ad082933936262b8245cc9ed7a0b543dff251bd8941471da9c590c8f2`
- `group19-async-routing-prototype.zip`: the complete async Stage A--C code,
  results, raw logs, profiles, and rollout dumps. Verify it with the adjacent
  `group19-async-routing-prototype.zip.sha256` sidecar.

The evidence snapshot deliberately retains failed smokes and excluded pilots.
Use analyzer inclusion rules and result decision records; do not average every
log file together.

## 8. Commit map

- `ba5ef0fb`: AWS T4 environment and baseline support.
- `9e193967`: length-aware rollout scheduling.
- `c7549a04`: tail-aware live comparison.
- `934e6142`: proposal-aligned metric audit.
- `ffa578ca`: scheduler-ceiling and causal/oracle analysis.
- `713536d3`: controlled variance and worker-count experiments.
- `c144cf7e`: synchronous dynamic rollout queue.
- `3782e2da`: raw logs, profiles, result packages, and provenance snapshot.
- `e6ce4cfd`: consolidated architecture, implementation, evidence, and recovery
  handoff guide.
- `65cc103f`: asynchronous rollout feasibility launcher, failure ladder, raw
  evidence, and Stage A GO decision.
- `df48f2ec`: pressure-aware async router, v0.5 integration patch, tests,
  functional Stage B pair, and complete checkpoint evidence.

The Stage C analyzer/evidence commit follows `df48f2ec`; use `git log` for its
exact hash until this section is updated at the next checkpoint.

## 9. Async prototype checkpoints

### Stage A: baseline feasibility

Status: **GO, completed 2026-11-28 UTC.**

- The opt-in launcher leaves synchronous defaults unchanged.
- Four upstream async engines initialized on the T4s.
- All 24 logical requests were assembled into the canonical training batch and
  one complete GRPO step finished without OOM or deadlock.
- Seven separately tagged attempts preserve the compatibility progression from
  backend/configuration failures through the successful run.
- The successful process exited cleanly and released all Ray/GPU resources.
- Stage B must force one candidate per already-expanded logical request before
  treating the path as a performance baseline.

### Stage B: pressure-aware request routing

Status: **GO, completed 2026-11-28 UTC.**

- Corrected server-side candidate multiplication and validated 24 unique
  one-candidate requests per step.
- Added upstream-compatible least-request and predicted-outstanding-completion-
  time routing, including sticky sessions and bounded feedback calibration.
- Added exact controlled budgets, deterministic identity/seeding, canonical
  output checks, and complete per-request/server traces.
- Five pure state-machine tests pass; the patch reconstructs and compiles on
  top of the complete v0.5 experiment stack.
- The final two-step smoke favored predicted-work by 1.09--1.61% generation
  time while materially improving load balance. This passes the functional GO
  gate only; Stage C determines whether the effect persists after warmup.

### Stage C: paired evaluation

Status: **NO-GO as the default policy, completed 2026-11-28 UTC.**

- Completed the full two-policy, two-seed, eight-step matrix with reversed
  launch order and two warmup steps per run.
- All exact workload, output-order, trace, pressure-release, profile, and raw
  rollout checks passed.
- Predicted-work reduced token-load CV about 70% and finish gap by 0.693 s, but
  generation changed by +0.16% and the slowest server by +0.011 s.
- The first-launched policy won all six pairs in each seed. The balanced
  aggregate removes the obvious position bias but supports no speedup claim.

### Stage D: package and decision

Status: **completed 2026-11-28 UTC.**

- Generated the fail-closed decision, metric tables, proposal audit, and
  integrity manifest.
- Preserved all four raw logs, four GPU profiles, and 32 rollout dumps rather
  than retaining only aggregate or favorable results.
- Built a path-preserving offline archive with no environment, cache, model,
  dataset, or disposable runtime source; validated unique paths and every ZIP
  member CRC.
- Prepared the complete artifact set as a pushable local commit.

Stop after Stage A if the experimental vLLM async engine is incompatible with
the T4 runtime. That is a valid NO-GO result and must not be hidden by switching
hardware or software versions without documenting the change.

## 10. Suggested prompt for a new Codex session

> Read `AGENTS.md`, then read `local/grpo_baseline/HANDOFF.md` and
> `local/grpo_baseline/README.md` completely. Treat the tracked files under
> `outputs/grpo-aws` as immutable experimental evidence. Check `git log` and
> `git status`, verify the result manifests, and reproduce summaries from raw
> logs before changing claims. Use `uv` for Python environments, preserve
> synchronous defaults, and do not report modeled or controlled results as
> natural measured speedups. If extending the async scheduler, start from the
> Stage C finding that token balance improved while slowest-server completion
> did not; evaluate a batch-completion or live-engine-pressure objective rather
> than another token-sum heuristic.

