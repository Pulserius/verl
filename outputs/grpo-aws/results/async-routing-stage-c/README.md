# Asynchronous request-routing evaluation

This directory is the fail-closed Stage C comparison of upstream-compatible
`least_requests` routing and feedback-calibrated `predicted_work` routing over
four asynchronous vLLM servers.

- Workload: 8 GSM8K prompts x 3 responses = 24 logical requests per step
- Controlled budgets: exact 32/256/512-token high-variance profile
- Runs: 2 policies x 2 independent seeds x 8 steps
- Warmup: steps 1--2; measured: steps 3--8 (12 paired observations)
- Launch order: least then predicted for seed 0; reversed for seed 1
- Correctness gate: prompt, ID, seed, budget, realized-length, canonical-order,
  request-count, success, and final-pressure identity checks

The analyzer reports trainer latency/throughput, rollout-specific throughput,
server token/request/predicted-work CV, finish gap, routing overhead, full-run
GPU profiles, descriptive hierarchical bootstrap intervals, and the updated
proposal Section 6 audit. Response hashes are retained but are not an identity
gate because vLLM V1 sampling is scheduling dependent.

Measured headline: predicted-work generation changed by +0.16% and server token-load CV changed by -0.171. The policy launched first won every post-warmup pair in its seed; see `decision.md` for the balanced aggregate and limitations.
