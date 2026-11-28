# Phase 2 scheduling ceiling

All counterfactual completion times below are predictions from a latency model evaluated
on a held-out live seed. They are useful for screening policies and are not live speedups.

- Selected latency model: `sum_and_longest`
- Held-out worker-time RMSE: 0.1396 s
- Held-out worker-time R-squared: 0.9707
- Best causal response predictor: `prompt_linear`
- Best predictor RMSE: 98.97 tokens
- Current bucket-mean modeled change: -0.09%
- Best supported oracle policy: `oracle_completion_equal`
- Supported oracle modeled change: -1.15%
- Best supported causal policy: `linear_mean_equal`
- Supported causal modeled change: -0.10%
- Best causal direction consistent across seeds: True
- Phase 3 live-policy gate: **NO-GO**

Supported policies retain the six requests per GPU observed in every live run.
The exploratory adaptive oracle (`oracle_completion_variable`) changes the
modeled makespan by -3.51%,
and the best adaptive causal policy (`token_budget_mean_1.00`) changes it by
-0.09%.
Those adaptive-batch estimates are excluded from the gate because request counts fall
outside the latency model's live training distribution.

The gate requires at least a 2% modeled causal improvement with the same direction on both
held-out seeds. A no-go result redirects GPU time toward evaluation completeness and leaves
request-level online dispatch as the higher-upside future direction.
