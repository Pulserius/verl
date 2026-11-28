# Asynchronous rollout Stage A feasibility

This directory records the fail-closed compatibility checkpoint for veRL
v0.5's experimental async vLLM rollout path on four NVIDIA T4 GPUs.

## Workload

- Model: Qwen2.5-0.5B-Instruct
- Hardware: four T4 GPUs, one vLLM data-parallel server per GPU
- Logical workload: 8 prompts x 3 responses = 24 trajectories
- Response cap: 128 tokens
- Agent-loop workers: 8
- Training steps: 1
- Actor learning rate: 0 (systems-only frozen-model run)
- vLLM: 0.8.5 V1 with `TRITON_ATTN_VLLM_V1`

## Result

Stage A is **GO**. The successful attempt initialized all four async servers,
assembled all 24 trajectories into the training batch, completed
`training/global_step:1`, exited with status 0, and released all Ray processes
and GPU memory.

The successful step reported 20.033 s generation time, 24.490 s full-step
time, 5,382 total prompt/response tokens, and 4.426 GiB maximum allocated GPU
memory. These values establish feasibility only; startup/JIT effects and an
upstream server-side `n=3` propagation make this run unsuitable as a speed
baseline.

## Compatibility ladder

Every attempt has its own raw log and one-second GPU profile:

1. `async-baseline-g4...`: V1 rejected the inherited XFormers backend.
2. `...v1-flashattn...`: generic FlashAttention selected a legacy builder.
3. `...v1-flashattnv1...`: the V1 FlashAttention backend rejected T4 compute
   capability 7.5.
4. `...v1-triton...`: all four engines initialized, then the async agent loop
   lacked `raw_prompt`.
5. `...v1-triton-rawchat...`: first model execution reached Triton JIT, which
   found no system C compiler.
6. `...rawchat-gcc...`: GCC ran, but the system lacked `Python.h`.
7. `...rawchat-gcc-pydev...`: four-server, 24-request, one-step success.

The required host packages are `gcc` and `python3.12-dev`. They are system
dependencies only; the Python environment remains managed with `uv`.

## Stage B gate

The manager expands the trainer batch to 24 logical requests, but the upstream
async server's generation override also contains `n=3`. Stage B must force
`n=1` at the server boundary, retain deterministic request identity/order, and
instrument the least-request baseline before adding pressure-aware routing.

`decision.md` contains the concise checkpoint decision. `stage-a-summary.csv`
contains the success metrics, and `artifact-manifest.sha256` binds this record
to the exact launchers, raw logs, and GPU profiles.
