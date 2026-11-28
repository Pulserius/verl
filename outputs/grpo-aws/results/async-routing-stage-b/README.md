# Async routing Stage B checkpoint

This directory records the implementation and functional validation of the
request-level async scheduler. It is a GO checkpoint for a longer paired
evaluation, not a report-level performance conclusion.

## What changed

- The async server now returns exactly one candidate for each logical request;
  the trainer still expands 8 prompts x 3 responses into 24 requests.
- Every request receives a deterministic logical ID and seed.
- The controlled high-variance profile supplies exact 32/256/512-token
  response budgets, with EOS ignored so realized lengths equal those budgets.
- A single agent-loop worker provides one global pressure view over four async
  vLLM servers while still launching all 24 requests concurrently.
- `least_requests` preserves upstream cumulative equal-count placement.
- `predicted_work` admits longest estimated requests first and minimizes
  projected outstanding completion time. Initial estimates use the prior
  Phase 2 completion-time coefficients; a bounded per-server EWMA calibrates
  later requests and steps from observed completion time.
- Sticky request IDs continue to select the same server for additional turns.
- Every step logs assignment, predicted time, active/outstanding pressure,
  response tokens/time, feedback calibration, and routing overhead.
- Output count, canonical order, prompt identity, IDs, seeds, and budgets fail
  closed if they do not match the expanded trainer batch.

The pure state machine is `local/grpo_baseline/async_routing.py`; its five unit
tests cover equal-count placement, mixed-budget balancing, completion release,
feedback, sticky routing, and invalid configuration. Runtime integration is in
`local/grpo_baseline/verl-v0.5-async-routing.patch`.

## Final two-step smoke

Both policies used seed 0, four T4s, 24 logical requests per step, one
agent-loop worker, frozen actor weights, and identical prompts, IDs, seeds, and
budgets. All four runs in the development trail exited cleanly; the final
`steps2` pair uses the committed trace schema.

| Step | Generation, least | Generation, predicted | Change | Full-step change |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 17.298 s | 17.019 s | -1.61% | -1.32% |
| 2 | 9.810 s | 9.702 s | -1.09% | -0.77% |

On step 1, response-token placement changed from
`1120/1120/896/416` to `896/896/896/864`; population token-load CV fell from
0.324 to 0.016. On step 2, feedback allowed request counts of `6/5/7/6`
instead of equal `6/6/6/6`, while token-load CV fell from 0.061 to 0.051.
Measured selection/accounting overhead was about 0.40--0.46 ms total for all
24 requests.

The paired response hashes differ even with identical request seeds because
vLLM V1 sampling is scheduling dependent. This does not change tensor shapes:
prompt hashes, IDs, seeds, budgets, and realized lengths match exactly. Stage C
must continue to validate those workload invariants and report generation time,
not claim identical sampled text.

## Decision

Proceed to Stage C with warmup exclusion, more measured steps, two seeds, and
reversed policy order across seeds. The isolated one-step pilot that showed a
13.6% change is retained as raw evidence but excluded because its policy order
confounded Triton/JIT cache warmup. See `decision.md` and the CSV files for the
checkpoint decision and exact final-smoke values.
