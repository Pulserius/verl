# Group 19 AWS experiment evidence

This directory preserves the non-reproducible evidence collected on the AWS
instance before access expires. The tracked evidence is intentionally limited
to files needed to audit, reproduce, or present the experiments:

- `logs/`: 29 raw console logs, including completed runs, short smoke tests,
  setup diagnostics, and explicitly excluded pilot runs.
- `profiles/`: 27 one-second `nvidia-smi` GPU traces corresponding to the live
  runs.
- `results/`: 56 analyzer outputs, decision records, SHA-256 manifests, and the
  small ZIP handoff archives.
- `packages.txt`: the installed Python package versions used by the runs.

The primary reportable results are the full-step files summarized under
`results/proposal-metrics/`, `results/scheduler-ceiling/`,
`results/phase3-controlled/`, and `results/dynamic-queue/`. Files whose names
contain `smoke`, `steps2`, `phase3-g4-cap128`, or `phase3-greedy` are retained
for provenance but are diagnostics or excluded pilots, not evidence for final
performance claims. Each result directory documents its inclusion rules and
limitations.

The ZIP files duplicate selected raw evidence by design: they are the exact
offline handoff packages copied from the instance. Their checksums are recorded
in the corresponding result manifests.

The following generated or downloadable state remains ignored and is not
needed in Git:

- `env/`, `bin/`, `cache/`, and `setup-python.log`: local environment and
  runtime caches.
- `models/`: downloaded Qwen model weights.
- `data/`: reproducible GSM8K preparation output.
- `source/`: a disposable veRL v0.5.0 working copy. The project changes are
  represented by the ordered patch files and launch/analysis code under
  `local/grpo_baseline/`.

Before this snapshot was staged, a content scan that reports only matching
filenames found no AWS access-key identifiers, secret-key labels, API/token labels,
password labels, or authorization/bearer headers. This is a targeted safeguard,
not a general guarantee that arbitrary logs contain no identifying metadata.
