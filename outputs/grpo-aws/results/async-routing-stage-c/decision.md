# Asynchronous routing Stage C decision

**NO-GO as the default policy.**

The decision gate requires at least 0.5% mean paired generation improvement and predicted-work to win at least half of the 12 post-warmup pairs. Intervals are descriptive because only two independent seeds are available.

- Generation latency: +0.013 s (+0.16%)
- Descriptive 95% hierarchical bootstrap interval: [-0.245, +0.275] s
- Predicted-work faster fraction: 50.0%
- Seed 0 (least-request launched first): +2.44%, 0.0% predicted-work wins
- Seed 1 (predicted-work launched first): -2.13%, 100.0% predicted-work wins
- Full-step latency: +0.08%
- Rollout token throughput: -0.10%
- Server response-token CV: -0.171
- Server finish gap: -0.693 s
- Slowest server finish: +0.011 s
- Routing overhead: 0.428 ms per 24-request batch

The first-launched policy won every post-warmup pair in its seed. This launch-position-aligned split is consistent with run-level drift; reversing order balances the aggregate but does not create more independent replicates.

The comparison uses identical prompts, logical IDs, request seeds, response budgets, and realized lengths. Response token contents are not required to match because vLLM V1 sampling changes with request scheduling.
