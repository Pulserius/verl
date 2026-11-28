# Group 19 AWS experiment evidence

This directory preserves the experiment evidence and final recovery assets
collected on the AWS instance before access expires. Tracked files are limited
to material needed to audit, reproduce, present, or reconstruct the project:

- `logs/`: 44 raw console logs, including completed runs, short smoke tests,
  setup diagnostics, and explicitly excluded pilot runs.
- `profiles/`: 42 one-second `nvidia-smi` GPU traces corresponding to the live
  runs.
- `results/`: 78 analyzer outputs, decision records, SHA-256 manifests, and the
  small ZIP handoff archives.
- `rollouts/`: 38 per-step JSONL rollout dumps retained by the async routing
  checkpoints.
- `packages.txt`: the installed Python package versions used by the runs.
- `data/gsm8k/`: final prepared train/test inputs.
- `source/verl-v0.5.0/`: clean patched source matching the six-patch
  reconstruction used by the experiments.
- `PREPARED_ASSETS.md`: data hashes, source provenance, and exclusion details.

The primary reportable results are the full-step files summarized under
`results/proposal-metrics/`, `results/scheduler-ceiling/`,
`results/phase3-controlled/`, `results/dynamic-queue/`, and
`results/async-routing-stage-c/`. Files whose names contain `smoke`, `steps2`,
`phase3-g4-cap128`, or `phase3-greedy` are retained for provenance but are
diagnostics or excluded pilots, not evidence for final performance claims.
Each result directory documents its inclusion rules and limitations.

The ZIP files duplicate selected raw evidence by design: they are the exact
offline handoff packages copied from the instance. Their checksums are recorded
in the corresponding result manifests.

The following generated or downloadable state remains ignored and is not
needed in Git:

- `env/`, `bin/`, `cache/`, and `setup-python.log`: local environment and
  runtime caches.
- `models/`: downloaded Qwen model weights.

The broad output ignore rule still matches `data/` and `source/`, but their
reviewed clean files are force-tracked as a final convenience snapshot. Python
bytecode, Ruff caches, editable-install metadata, and Hydra source-tree outputs
were excluded. The ordered patches and launch/analysis code under
`local/grpo_baseline/` remain the authoritative representation of the changes.

Before this snapshot was staged, a content scan that reports only matching
filenames found no AWS access-key identifiers, secret-key labels, API/token
labels, password labels, or authorization/bearer headers. This is a targeted
safeguard, not a general guarantee that arbitrary logs contain no identifying
metadata.
