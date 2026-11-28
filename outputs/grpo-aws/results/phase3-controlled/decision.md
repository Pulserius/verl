# Phase 3 controlled-experiment decision

All scheduler changes below are paired live measurements on identical prompts and exact
per-request response-length budgets. Negative latency changes mean faster generation.

## Workload manipulation

- Low profile (224+256+288 tokens): response std 26.82 tokens
- Medium profile (128+256+384 tokens): response std 107.28 tokens
- High profile (32+256+512 tokens): response std 201.43 tokens

## Scheduler result

- Best four-GPU policy/profile: `tail` on `high`
- Mean paired generation change: -0.33%
- Candidate faster fraction: 56.2%

## Worker scaling

- Round-robin four-versus-two-GPU latency change: -0.18%
- Mean two/four latency ratio: 1.002x

These results characterize when the existing scheduler helps; they do not authorize
a new scheduler automatically. A dynamic-queue prototype remains optional after all
raw evidence is packaged.
