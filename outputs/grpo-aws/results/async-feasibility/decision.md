# Async Stage A decision

**GO: proceed to pressure-aware routing, after correcting one-candidate async
request semantics.**

The upstream async engine is operational on the pinned four-T4 environment:
four servers initialized, 24 logical trajectories returned, one complete GRPO
step reached `training/global_step:1`, and the process exited cleanly.

This is not a speed claim. The successful smoke includes startup/JIT work and
revealed that each server receives `n=3` even though the manager has already
expanded the batch. Stage B must force `n=1`, validate output identity/order,
and then compare upstream least-request selection with predicted-outstanding-
work routing on identical controlled workloads.
