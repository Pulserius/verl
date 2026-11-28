# Dynamic queue prototype decision

**NO-GO: do not replace the static dispatcher with this synchronous queue.**

All values are dynamic minus round-robin over 48 paired post-warmup steps.
Positive latency values mean the dynamic prototype is slower.

- Generation latency: +2.134 s (+25.79%)
- Descriptive 95% hierarchical bootstrap interval: [+1.355, +2.957] s
- Dynamic faster fraction: 20.8%
- Worker token-load CV delta: +0.044
- Worker finish-gap delta: +2.630 s
- Driver scheduling overhead delta: +9.33 ms

The queue performs real work stealing, but each three-request pull is a separate synchronous
vLLM call. Fragmenting each worker's six-request batch removes continuous-batching efficiency
and dominates any assignment benefit. Efficient work stealing therefore requires the asynchronous
request-level rollout engine, where new requests can enter a running engine without closing its batch.
