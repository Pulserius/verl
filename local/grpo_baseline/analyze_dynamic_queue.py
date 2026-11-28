#!/usr/bin/env python3
"""Validate and summarize the synchronous dynamic rollout-queue prototype."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from analyze_midterm import mean, parse_log, write_rows
from analyze_phase3_experiments import RunSpec as ProfileRunSpec
from analyze_phase3_experiments import bootstrap_ci, mean_finite, profile_for_run, safe_ratio
from audit_scheduler_metrics import distribution, make_rows
from summarize_scheduler import read_benchmark_records

POLICIES = ("round_robin", "dynamic")
SEEDS = (0, 1)
STEPS = 30
WARMUP_STEPS = 6
WORKERS = 4
REQUESTS = 24
GROUP_SIZE = 3
PROFILE_BUDGETS = (32, 256, 512)
RUN_PATTERN = re.compile(
    r"scheduler-dynamic-controlled-g4-high-b8-n3-group3-seed(?P<seed>[01])-steps30\.log"
)
METRICS = {
    "generation_s": "lower",
    "rollout_tokens_s": "higher",
    "rollout_trajectories_s": "higher",
    "max_worker_response_tokens": "lower",
    "worker_response_tokens_cv": "lower",
    "worker_generation_cv": "lower",
    "worker_completion_cv": "lower",
    "worker_finish_gap_s": "lower",
    "schedule_ms": "lower",
}


@dataclass(frozen=True)
class DynamicRun:
    path: Path
    seed: int


def discover_runs(log_dir: Path) -> list[DynamicRun]:
    runs = {}
    for path in sorted(log_dir.glob("scheduler-dynamic-controlled-*.log")):
        match = RUN_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        seed = int(match.group("seed"))
        if seed in runs:
            raise ValueError(f"Duplicate dynamic run for seed {seed}: {path}")
        runs[seed] = DynamicRun(path, seed)
    if set(runs) != set(SEEDS):
        raise ValueError(f"Dynamic experiment matrix is incomplete; found seeds {sorted(runs)}")
    return [runs[seed] for seed in SEEDS]


def expected_lengths(prompts: list[int]) -> list[int]:
    return [PROFILE_BUDGETS[(tokens // 16) % len(PROFILE_BUDGETS)] for tokens in prompts]


def validate_dynamic_record(record: dict, path: Path) -> None:
    groups = [[int(index) for index in group] for group in record.get("queue_groups", [])]
    if len(groups) != REQUESTS // GROUP_SIZE or any(len(group) != GROUP_SIZE for group in groups):
        raise ValueError(f"{path}: unexpected dynamic queue groups at step {record['step']}")
    if sorted(index for group in groups for index in group) != list(range(REQUESTS)):
        raise ValueError(f"{path}: dynamic queue groups are not a request permutation")
    if int(record.get("dynamic_group_size", -1)) != GROUP_SIZE:
        raise ValueError(f"{path}: dynamic group-size mismatch")

    assignments = [[int(index) for index in group] for group in record["assignment"]]
    if len(assignments) != WORKERS:
        raise ValueError(f"{path}: expected {WORKERS} dynamic workers")
    request_to_worker = {
        request: worker for worker, assignment in enumerate(assignments) for request in assignment
    }
    derived_job_counts = [0] * WORKERS
    for group in groups:
        workers = {request_to_worker[index] for index in group}
        if len(workers) != 1:
            raise ValueError(f"{path}: a queue group was split across workers")
        derived_job_counts[workers.pop()] += 1
    reported = [int(value) for value in record.get("worker_job_count", [])]
    if reported != derived_job_counts or sum(reported) != len(groups) or min(reported) < 1:
        raise ValueError(f"{path}: worker job counts disagree with assignments")


def read_run(run: DynamicRun) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    grouped: dict[int, dict[str, dict]] = defaultdict(dict)
    for record in read_benchmark_records(run.path):
        step = int(record["step"])
        policy = str(record["policy"])
        if policy in grouped[step]:
            raise ValueError(f"{run.path}: duplicate {policy} record at step {step}")
        grouped[step][policy] = record

    expected_steps = set(range(1, STEPS + 1))
    if set(grouped) != expected_steps or not expected_steps <= set(parse_log(run.path)):
        raise ValueError(f"{run.path}: expected {STEPS} completed training steps")

    step_rows = []
    worker_rows = []
    for step, records in sorted(grouped.items()):
        if set(records) != set(POLICIES):
            raise ValueError(f"{run.path}: incomplete policy set at step {step}")
        order = POLICIES if step % 2 else tuple(reversed(POLICIES))
        if any(int(records[policy]["order"]) != position for position, policy in enumerate(order, 1)):
            raise ValueError(f"{run.path}: unexpected policy order at step {step}")
        baseline = records["round_robin"]
        dynamic = records["dynamic"]
        if baseline["prompt_sha256"] != dynamic["prompt_sha256"]:
            raise ValueError(f"{run.path}: policies saw different prompts at step {step}")
        if baseline["prompt_lengths"] != dynamic["prompt_lengths"]:
            raise ValueError(f"{run.path}: policies report different prompt lengths")
        lengths = expected_lengths([int(value) for value in baseline["prompt_lengths"]])
        for policy, record in records.items():
            if int(record["seed"]) != run.seed:
                raise ValueError(f"{run.path}: rollout seed mismatch")
            if [int(value) for value in record["response_lengths"]] != lengths:
                raise ValueError(f"{run.path}: {policy} did not realize exact controlled lengths")
        validate_dynamic_record(dynamic, run.path)
        if step <= WARMUP_STEPS:
            continue

        for policy in POLICIES:
            row, workers = make_rows("dynamic_g4_high", run.path, records[policy], 512, timing=None)
            if int(row["worker_count"]) != WORKERS or int(row["request_count"]) != REQUESTS:
                raise ValueError(f"{run.path}: unexpected worker or request count")
            row["response_content_matches_round_robin"] = (
                records[policy]["response_sha256"] == baseline["response_sha256"]
            )
            row["dynamic_group_size"] = GROUP_SIZE if policy == "dynamic" else ""
            job_counts = [int(value) for value in dynamic["worker_job_count"]]
            for worker in workers:
                worker["job_count"] = job_counts[int(worker["worker"])] if policy == "dynamic" else ""
            step_rows.append(row)
            worker_rows.extend(workers)
    return step_rows, worker_rows


def paired_effects(step_rows: list[dict[str, object]], trials: int) -> list[dict[str, object]]:
    indexed = {
        (str(row["policy"]), int(row["seed"]), int(row["step"])): row for row in step_rows
    }
    output = []
    keys = [(seed, step) for seed in SEEDS for step in range(WARMUP_STEPS + 1, STEPS + 1)]
    for metric, direction in METRICS.items():
        pairs = []
        for seed, step in keys:
            dynamic = indexed[("dynamic", seed, step)]
            baseline = indexed[("round_robin", seed, step)]
            if dynamic["prompt_sha256"] != baseline["prompt_sha256"]:
                raise ValueError("Paired dynamic comparison has mismatched prompts")
            pairs.append((seed, float(dynamic[metric]), float(baseline[metric])))
        deltas_by_seed: dict[int, list[float]] = defaultdict(list)
        for seed, dynamic, baseline in pairs:
            deltas_by_seed[seed].append(dynamic - baseline)
        ci_low, ci_high = bootstrap_ci(deltas_by_seed, f"dynamic:{metric}", trials)
        for scope, seed, selected in [
            ("aggregate", "all", pairs),
            *[("seed", value, [pair for pair in pairs if pair[0] == value]) for value in SEEDS],
        ]:
            deltas = [dynamic - baseline for _, dynamic, baseline in selected]
            relatives = [safe_ratio(100 * (dynamic - baseline), baseline) for _, dynamic, baseline in selected]
            result: dict[str, object] = {
                "scope": scope,
                "seed": seed,
                "candidate": "dynamic",
                "baseline": "round_robin",
                "metric": metric,
                "better_direction": direction,
                "matched_steps": len(selected),
                "candidate_mean": mean([dynamic for _, dynamic, _ in selected]),
                "baseline_mean": mean([baseline for _, _, baseline in selected]),
                "mean_delta_candidate_minus_baseline": mean(deltas),
                "mean_paired_delta_pct": mean_finite(relatives),
                "candidate_better_fraction": mean(
                    [delta < 0 if direction == "lower" else delta > 0 for delta in deltas]
                ),
            }
            if scope == "aggregate":
                result["descriptive_hierarchical_bootstrap_ci95_low"] = ci_low
                result["descriptive_hierarchical_bootstrap_ci95_high"] = ci_high
            output.append(result)
    return output


def summarize_policies(step_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    output = []
    for policy in POLICIES:
        selected = [row for row in step_rows if row["policy"] == policy]
        for metric in METRICS:
            stats = distribution([float(row[metric]) for row in selected])
            output.append({"policy": policy, "metric": metric, **stats})
    return output


def update_section6(source: Path) -> list[dict[str, object]]:
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if row["section"] == "6.2 Baselines" and row["requirement"] == "token-based dynamic batching":
            row.update(
                {
                    "status": "partial",
                    "evidence": "live synchronous prompt-group work-stealing queue with exact-length controls",
                    "limitation": (
                        "fixed three-request groups fragment synchronous vLLM batches; "
                        "no token-budget controller"
                    ),
                }
            )
        if row["section"] == "6.4 Ablations" and row["requirement"] == "workload prediction and scheduling policy":
            row["evidence"] += "; paired round-robin versus dynamic prompt-group queue"
            row["limitation"] = "two independent live seeds; dynamic queue tested only on controlled high variance"
    return rows


def find_effect(effects: list[dict[str, object]], metric: str) -> dict[str, object]:
    return next(row for row in effects if row["scope"] == "aggregate" and row["metric"] == metric)


def write_decision(path: Path, effects: list[dict[str, object]]) -> None:
    latency = find_effect(effects, "generation_s")
    load_cv = find_effect(effects, "worker_response_tokens_cv")
    finish_gap = find_effect(effects, "worker_finish_gap_s")
    schedule = find_effect(effects, "schedule_ms")
    verdict = "NO-GO" if float(latency["mean_delta_candidate_minus_baseline"]) >= 0 else "GO"
    lines = [
        "# Dynamic queue prototype decision",
        "",
        f"**{verdict}: do not replace the static dispatcher with this synchronous queue.**",
        "",
        "All values are dynamic minus round-robin over 48 paired post-warmup steps.",
        "Positive latency values mean the dynamic prototype is slower.",
        "",
        f"- Generation latency: {float(latency['mean_delta_candidate_minus_baseline']):+.3f} s "
        f"({float(latency['mean_paired_delta_pct']):+.2f}%)",
        f"- Descriptive 95% hierarchical bootstrap interval: "
        f"[{float(latency['descriptive_hierarchical_bootstrap_ci95_low']):+.3f}, "
        f"{float(latency['descriptive_hierarchical_bootstrap_ci95_high']):+.3f}] s",
        f"- Dynamic faster fraction: {100 * float(latency['candidate_better_fraction']):.1f}%",
        f"- Worker token-load CV delta: {float(load_cv['mean_delta_candidate_minus_baseline']):+.3f}",
        f"- Worker finish-gap delta: {float(finish_gap['mean_delta_candidate_minus_baseline']):+.3f} s",
        f"- Driver scheduling overhead delta: {float(schedule['mean_delta_candidate_minus_baseline']):+.2f} ms",
        "",
        "The queue performs real work stealing, but each three-request pull is a separate synchronous",
        "vLLM call. Fragmenting each worker's six-request batch removes continuous-batching efficiency",
        "and dominates any assignment benefit. Efficient work stealing therefore requires the asynchronous",
        "request-level rollout engine, where new requests can enter a running engine without closing its batch.",
    ]
    path.write_text("\n".join(lines) + "\n")


def write_readme(path: Path) -> None:
    path.write_text(
        """# Synchronous dynamic rollout-queue prototype

This directory contains a paired live comparison of round-robin dispatch and a
real shared Ray queue. Four GPU workers repeatedly pull three-request GRPO prompt
groups while the FSDP/vLLM rollout model remains resident. The queue orders jobs
using past-only prompt-bucket response history and restores outputs by request ID.

- Runs: two seeds, 30 steps each
- Warmup: steps 1--6; measured: steps 7--30
- Workload: 24 requests, exact 32/256/512-token controlled profile
- Paired order: alternates every step
- Bootstrap intervals are descriptive because only two seeds are available

Files include policy/worker step metrics, paired effects, full-process GPU
profiles, an updated Section 6 audit, the decision, and an integrity manifest.
This prototype is synchronous; it is not veRL's asynchronous rollout mode.
"""
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(repo_root: Path, path: Path, files: list[Path]) -> None:
    unique = sorted({file.resolve() for file in files})
    missing = [file for file in unique if not file.is_file()]
    if missing:
        raise ValueError(f"Dynamic artifact manifest inputs are missing: {missing}")
    lines = [f"{sha256(file)}  {file.relative_to(repo_root)}" for file in unique]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--storage-dir", type=Path, default=Path("outputs/grpo-aws"))
    parser.add_argument(
        "--phase3-dir", type=Path, default=Path("outputs/grpo-aws/results/phase3-controlled")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/grpo-aws/results/dynamic-queue")
    )
    parser.add_argument("--bootstrap-trials", type=int, default=10_000)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    storage = (repo_root / args.storage_dir).resolve()
    phase3 = (repo_root / args.phase3_dir).resolve()
    output = (repo_root / args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    runs = discover_runs(storage / "logs")
    step_rows = []
    worker_rows = []
    for run in runs:
        steps, workers = read_run(run)
        step_rows.extend(steps)
        worker_rows.extend(workers)
    if len(step_rows) != 96 or len(worker_rows) != 384:
        raise ValueError(f"Unexpected dynamic row counts: {len(step_rows)=}, {len(worker_rows)=}")

    effects = paired_effects(step_rows, args.bootstrap_trials)
    profiles = [
        profile_for_run(ProfileRunSpec(run.path, 4, "high", run.seed), storage / "profiles", 1024)
        for run in runs
    ]
    write_rows(output / "policy-step-metrics.csv", step_rows)
    write_rows(output / "worker-step-metrics.csv", worker_rows)
    write_rows(output / "policy-summary.csv", summarize_policies(step_rows))
    write_rows(output / "paired-effects.csv", effects)
    write_rows(output / "gpu-profile-metrics.csv", profiles)
    write_rows(output / "section6-audit.csv", update_section6(phase3 / "section6-audit.csv"))
    write_decision(output / "decision.md", effects)
    write_readme(output / "README.md")

    source_files = [
        repo_root / "local/grpo_baseline/README.md",
        repo_root / "local/grpo_baseline/analyze_dynamic_queue.py",
        repo_root / "local/grpo_baseline/analyze_midterm.py",
        repo_root / "local/grpo_baseline/analyze_phase3_experiments.py",
        repo_root / "local/grpo_baseline/audit_scheduler_metrics.py",
        repo_root / "local/grpo_baseline/aws_env.sh",
        repo_root / "local/grpo_baseline/rollout_scheduling.py",
        repo_root / "local/grpo_baseline/run_aws_scheduler_dynamic.sh",
        repo_root / "local/grpo_baseline/run_v100_grpo.sh",
        repo_root / "local/grpo_baseline/summarize_scheduler.py",
        repo_root / "local/grpo_baseline/verl-v0.5-t4.patch",
        repo_root / "local/grpo_baseline/verl-v0.5-rollout-scheduler.patch",
        repo_root / "local/grpo_baseline/verl-v0.5-scheduler-optimization.patch",
        repo_root / "local/grpo_baseline/verl-v0.5-controlled-length-profiles.patch",
        repo_root / "local/grpo_baseline/verl-v0.5-dynamic-rollout-queue.patch",
        storage / "source/verl-v0.5.0/verl/trainer/ppo/ray_trainer.py",
        storage / "source/verl-v0.5.0/verl/trainer/ppo/rollout_dispatch.py",
        storage / "source/verl-v0.5.0/verl/workers/fsdp_workers.py",
        storage / "source/verl-v0.5.0/verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py",
        storage / "packages.txt",
        phase3 / "decision.md",
        phase3 / "section6-audit.csv",
    ]
    profile_files = []
    for run in runs:
        matches = list((storage / "profiles").glob(f"*{run.path.stem}-interactive-gpu.csv"))
        if len(matches) != 1:
            raise ValueError(f"Expected one GPU profile for {run.path.name}, found {matches}")
        profile_files.extend(matches)
    result_files = [file for file in output.iterdir() if file.name != "artifact-manifest.sha256"]
    write_manifest(
        repo_root,
        output / "artifact-manifest.sha256",
        source_files + [run.path for run in runs] + profile_files + result_files,
    )


if __name__ == "__main__":
    main()
