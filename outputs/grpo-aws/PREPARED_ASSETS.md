# Prepared recovery assets

These files are committed as a final convenience snapshot before the AWS
instance is retired. They are reproducible inputs, not additional experimental
evidence.

## GSM8K data

`data/gsm8k/` was produced by the pinned veRL v0.5 preprocessing command in
`local/grpo_baseline/README.md`.

| File | Rows | SHA-256 |
| --- | ---: | --- |
| `train.parquet` | 7,473 | `a8ea8c4fa8e46b7e047660b5185e6fd4bae358f740b93bbbe863267441081c83` |
| `test.parquet` | 1,319 | `f284e0ad015991d0059d265051a3c0915c5c1def15a8c01ac9a9142eeb87a180` |

Both files have the columns `data_source`, `prompt`, `ability`, `reward_model`,
and `extra_info`.

## Patched veRL source

`source/verl-v0.5.0/` is a clean reconstruction of veRL tag `v0.5.0` at commit
`8fdc4d3f202f41461f4de9f42a637228e342668b`, with the six patches listed in
`local/grpo_baseline/HANDOFF.md` applied in order. The tracked
`rollout_scheduling.py` and `async_routing.py` modules were then copied into
`verl/utils/`.

Before staging, this snapshot was reconstructed independently under `/tmp` and
compared byte-for-byte with the tested runtime tree. The following generated
runtime state was deliberately excluded:

- Python bytecode and `__pycache__` directories;
- `.ruff_cache`;
- editable-install `verl.egg-info` metadata;
- Hydra runtime output under the source tree.

The ordered patches remain the authoritative and reviewable representation of
the project changes. This full tree simply removes a reconstruction dependency
after the AWS instance is gone.

The virtual environment, package/download cache, Qwen model weights, and AWS
credentials are not included. Package versions, model revision, system
dependencies, and complete reconstruction commands remain in the handoff and
runbook.
