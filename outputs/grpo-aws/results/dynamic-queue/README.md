# Synchronous dynamic rollout-queue prototype

This directory contains a paired live comparison of round-robin dispatch and a
real shared Ray queue. Four GPU workers repeatedly pull three-request GRPO prompt
groups while the FSDP/vLLM rollout model remains resident. The queue orders jobs
using past-only prompt-bucket response history and restores outputs by request ID.

- Runs: two seeds, 30 steps each
- Warmup: steps 1--6; measured: steps 7--30
- Workload: 24 requests, exact 32/256/512-token controlled profile
- Paired order: alternates every step
- Bootstrap intervals are descriptive because only two seeds are available

Files include policy/worker step metrics, paired effects, full-process GPU
profiles, an updated Section 6 audit, the decision, and an integrity manifest.
This prototype is synchronous; it is not veRL's asynchronous rollout mode.
