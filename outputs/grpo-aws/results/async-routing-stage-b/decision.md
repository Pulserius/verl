# Async routing Stage B decision

**GO: the pressure-aware async scheduler is correct and ready for a longer
paired evaluation.**

Both policies completed the final two-step four-T4 smoke with 24 unique logical
requests per step, `n=1` server semantics, canonical output order, matched
prompt/ID/seed/budget inputs, exact realized budgets, zero leaked outstanding
work, and clean process/GPU teardown.

The two functional pairs favored predicted-work by 1.61% and 1.09% in
generation time while materially reducing server token-load CV. Two steps from
one seed are not sufficient for a performance claim. Stage C must exclude
warmup, use more steps and a second seed, reverse launch order, and retain the
fail-closed workload checks.
