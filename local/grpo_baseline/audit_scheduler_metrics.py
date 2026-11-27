#!/usr/bin/env python3
"""Audit scheduler experiments against the proposal's evaluation metrics.

The audit consumes only completed scheduler logs and nvidia-smi profiles. It
does not launch veRL or modify existing summaries. GPU utilization is reported
over the model-resident interval of the full process, which includes rollout,
training, and framework overhead rather than rollout generation alone.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import random
import re
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from analyze_midterm import mean, parse_log, percentile, write_rows
from summarize_scheduler import read_benchmark_records

TWO_GPU_STEPS = 25
TWO_GPU_WARMUP = 5
FOUR_GPU_STEPS = 30
FOUR_GPU_WARMUP = 6
POLICIES = ("round_robin", "history", "tail")
PROFILE_TIMESTAMP = "%Y/%m/%d %H:%M:%S.%f"


def finite(values: list[float]) -> list[float]:
    return [value for value in values if math.isfinite(value)]


def population_cv(values: list[float]) -> float:
    values = finite(values)
    average = mean(values)
    if not values or average == 0:
        return math.nan
    return statistics.pstdev(values) / average


def distribution(values: list[float]) -> dict[str, float]:
    values = finite(values)
    if not values:
        return {
            "count": 0,
            "min": math.nan,
            "mean": math.nan,
            "std": math.nan,
            "cv": math.nan,
            "p05": math.nan,
            "p50": math.nan,
            "p90": math.nan,
            "p95": math.nan,
            "p99": math.nan,
            "max": math.nan,
        }
    return {
        "count": len(values),
        "min": min(values),
        "mean": mean(values),
        "std": statistics.pstdev(values),
        "cv": population_cv(values),
        "p05": percentile(values, 0.05),
        "p50": percentile(values, 0.50),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "max": max(values),
    }


def validate_record(record: dict, path: Path) -> None:
    prompt_lengths = record.get("prompt_lengths")
    response_lengths = record.get("response_lengths")
    if (prompt_lengths is None) != (response_lengths is None):
        raise ValueError(f"{path}: only one request-length array is present at step {record['step']}")
    if prompt_lengths is not None and len(prompt_lengths) != len(response_lengths):
        raise ValueError(f"{path}: prompt and response counts differ at step {record['step']}")
    indices = [index for partition in record["assignment"] for index in partition]
    request_count = len(prompt_lengths) if prompt_lengths is not None else len(indices)
    if sorted(indices) != list(range(request_count)):
        raise ValueError(f"{path}: assignment is not a permutation at step {record['step']}")
    if len(record["worker_generation_s"]) != len(record["assignment"]):
        raise ValueError(f"{path}: worker generation times are incomplete at step {record['step']}")
    if len(record["worker_finish_s"]) != len(record["assignment"]):
        raise ValueError(f"{path}: worker finish times are incomplete at step {record['step']}")


def make_rows(
    experiment: str,
    path: Path,
    record: dict,
    response_cap: int,
    timing: dict[str, float] | None,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    validate_record(record, path)
    assignments = record["assignment"]
    prompt_lengths = [int(value) for value in record.get("prompt_lengths", [])]
    response_lengths = [int(value) for value in record.get("response_lengths", [])]
    request_count = sum(len(group) for group in assignments)
    worker_generation = [float(value) for value in record["worker_generation_s"]]
    worker_finish = [float(value) for value in record["worker_finish_s"]]
    worker_response_tokens = [int(value) for value in record["worker_response_tokens"]]
    if response_lengths:
        reconstructed_response_tokens = [sum(response_lengths[index] for index in group) for group in assignments]
        if reconstructed_response_tokens != worker_response_tokens:
            raise ValueError(f"{path}: worker response totals disagree at step {record['step']}")
    worker_prompt_tokens = (
        [sum(prompt_lengths[index] for index in group) for group in assignments]
        if prompt_lengths
        else [math.nan] * len(assignments)
    )
    worker_longest_response = (
        [max(response_lengths[index] for index in group) for group in assignments]
        if response_lengths
        else [math.nan] * len(assignments)
    )
    worker_counts = [len(group) for group in assignments]
    generation_s = float(record.get("generation_s", math.nan))
    if timing is not None:
        generation_s = float(timing["timing_s/gen"])
    response_tokens = sum(worker_response_tokens)
    step_s = float(timing.get("timing_s/step", math.nan)) if timing is not None else math.nan
    reward = float(timing.get("critic/score/mean", math.nan)) if timing is not None else math.nan
    processed_tokens_s = (
        float(timing.get("perf/throughput", math.nan)) * len(assignments) if timing is not None else math.nan
    )
    prompt_tokens_per_request_mean = (
        mean(prompt_lengths)
        if prompt_lengths
        else float(timing.get("prompt_length/mean", math.nan)) if timing is not None else math.nan
    )
    response_tokens_per_request_mean = (
        mean(response_lengths)
        if response_lengths
        else float(timing.get("response_length/mean", math.nan)) if timing is not None else math.nan
    )
    max_worker_longest_response = (
        max(worker_longest_response)
        if response_lengths
        else float(timing.get("response_length/max", math.nan)) if timing is not None else math.nan
    )
    response_cap_fraction = (
        mean([length >= response_cap for length in response_lengths])
        if response_lengths
        else float(timing.get("response_length/clip_ratio", math.nan)) if timing is not None else math.nan
    )
    row: dict[str, object] = {
        "experiment": experiment,
        "source_log": path.name,
        "policy": record["policy"],
        "seed": int(record["seed"]),
        "step": int(record["step"]),
        "order": record.get("order", ""),
        "prompt_sha256": record["prompt_sha256"],
        "response_sha256": record["response_sha256"],
        "worker_count": len(assignments),
        "request_count": request_count,
        "requests_per_worker_min": min(worker_counts),
        "requests_per_worker_max": max(worker_counts),
        "generation_s": generation_s,
        "step_s": step_s,
        "rollout_tokens_s": response_tokens / generation_s,
        "rollout_trajectories_s": request_count / generation_s,
        "end_to_end_trajectories_s": request_count / step_s if math.isfinite(step_s) else math.nan,
        "processed_tokens_s": processed_tokens_s,
        "prompt_tokens_per_request_mean": prompt_tokens_per_request_mean,
        "response_tokens_per_request_mean": response_tokens_per_request_mean,
        "response_tokens": response_tokens,
        "max_worker_response_tokens": max(worker_response_tokens),
        "max_worker_longest_response": max_worker_longest_response,
        "worker_response_tokens_cv": population_cv(worker_response_tokens),
        "worker_generation_cv": population_cv(worker_generation),
        "worker_completion_cv": population_cv(worker_finish),
        "max_worker_generation_s": max(worker_generation),
        "worker_finish_gap_s": max(worker_finish) - min(worker_finish),
        "schedule_ms": 1000 * float(record["schedule_s"]),
        "response_cap_fraction": response_cap_fraction,
        "reward": reward,
    }
    worker_rows = []
    for worker, group in enumerate(assignments):
        worker_rows.append(
            {
                "experiment": experiment,
                "source_log": path.name,
                "policy": record["policy"],
                "seed": int(record["seed"]),
                "step": int(record["step"]),
                "order": record.get("order", ""),
                "worker": worker,
                "request_count": len(group),
                "prompt_tokens": worker_prompt_tokens[worker],
                "response_tokens": worker_response_tokens[worker],
                "total_tokens": (
                    worker_prompt_tokens[worker] + worker_response_tokens[worker]
                    if math.isfinite(worker_prompt_tokens[worker])
                    else math.nan
                ),
                "longest_prompt": max(prompt_lengths[index] for index in group) if prompt_lengths else math.nan,
                "longest_response": worker_longest_response[worker],
                "response_cap_requests": (
                    sum(response_lengths[index] >= response_cap for index in group)
                    if response_lengths
                    else math.nan
                ),
                "worker_generation_s": worker_generation[worker],
                "worker_finish_s": worker_finish[worker],
                "batch_generation_s": generation_s,
            }
        )
    return row, worker_rows


def read_two_gpu_runs(
    log_dir: Path, response_cap: int
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[tuple[str, str, str], list[int]]]:
    step_rows: list[dict[str, object]] = []
    worker_rows: list[dict[str, object]] = []
    lengths: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    paths = sorted(log_dir.glob("scheduler-b8-n4-*-seed*.log"))
    expected_runs = {("static", seed) for seed in range(3)} | {("history", seed) for seed in range(3)} | {
        ("round_robin", 0)
    }
    found_runs = set()
    for path in paths:
        records = list(read_benchmark_records(path))
        identifiers = {(str(record["policy"]), int(record["seed"])) for record in records}
        if len(identifiers) != 1:
            raise ValueError(f"{path}: expected one policy and seed")
        policy, seed = identifiers.pop()
        if (policy, seed) not in expected_runs:
            continue
        found_runs.add((policy, seed))
        by_step = {int(record["step"]): record for record in records}
        expected_steps = set(range(1, TWO_GPU_STEPS + 1))
        metrics = parse_log(path)
        if set(by_step) != expected_steps or not expected_steps <= metrics.keys():
            raise ValueError(f"{path}: incomplete two-GPU run")
        for step in range(TWO_GPU_WARMUP + 1, TWO_GPU_STEPS + 1):
            record = by_step[step]
            row, workers = make_rows("two_gpu_independent", path, record, response_cap, metrics[step])
            step_rows.append(row)
            worker_rows.extend(workers)
            if "prompt_lengths" in record:
                lengths[("two_gpu_independent", policy, "prompt")].extend(record["prompt_lengths"])
                lengths[("two_gpu_independent", policy, "response")].extend(record["response_lengths"])
    if found_runs != expected_runs:
        raise ValueError(f"Missing two-GPU runs: {sorted(expected_runs - found_runs)}")
    return step_rows, worker_rows, lengths


def read_four_gpu_runs(
    log_dir: Path, response_cap: int
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[tuple[str, str, str], list[int]]]:
    step_rows: list[dict[str, object]] = []
    worker_rows: list[dict[str, object]] = []
    lengths: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    paths = sorted(log_dir.glob("scheduler-g4-b8-n3-compare-seed*-steps30.log"))
    if len(paths) != 2:
        raise ValueError(f"Expected two complete four-GPU logs, found {len(paths)}")
    found_seeds = set()
    for path in paths:
        records = list(read_benchmark_records(path))
        seeds = {int(record["seed"]) for record in records}
        if len(seeds) != 1:
            raise ValueError(f"{path}: expected one seed")
        seed = seeds.pop()
        found_seeds.add(seed)
        by_step: dict[int, dict[str, dict]] = defaultdict(dict)
        for record in records:
            step = int(record["step"])
            policy = str(record["policy"])
            if policy in by_step[step]:
                raise ValueError(f"{path}: duplicate {policy} at step {step}")
            by_step[step][policy] = record
        expected_steps = set(range(1, FOUR_GPU_STEPS + 1))
        if set(by_step) != expected_steps or any(set(group) != set(POLICIES) for group in by_step.values()):
            raise ValueError(f"{path}: incomplete four-GPU comparison")
        for step in range(FOUR_GPU_WARMUP + 1, FOUR_GPU_STEPS + 1):
            group = by_step[step]
            prompt_hashes = {record["prompt_sha256"] for record in group.values()}
            if len(prompt_hashes) != 1:
                raise ValueError(f"{path}: prompt mismatch at step {step}")
            for policy in POLICIES:
                record = group[policy]
                row, workers = make_rows("four_gpu_matched", path, record, response_cap, None)
                step_rows.append(row)
                worker_rows.extend(workers)
                lengths[("four_gpu_matched", policy, "prompt")].extend(record["prompt_lengths"])
                lengths[("four_gpu_matched", policy, "response")].extend(record["response_lengths"])
    if found_seeds != {0, 1}:
        raise ValueError(f"Expected four-GPU seeds 0 and 1, found {sorted(found_seeds)}")
    return step_rows, worker_rows, lengths


def summarize_policies(step_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in step_rows:
        groups[(str(row["experiment"]), str(row["policy"]))].append(row)
    fields = (
        "generation_s",
        "step_s",
        "rollout_tokens_s",
        "rollout_trajectories_s",
        "end_to_end_trajectories_s",
        "processed_tokens_s",
        "prompt_tokens_per_request_mean",
        "response_tokens_per_request_mean",
        "response_tokens",
        "max_worker_response_tokens",
        "max_worker_longest_response",
        "worker_response_tokens_cv",
        "worker_generation_cv",
        "worker_completion_cv",
        "max_worker_generation_s",
        "worker_finish_gap_s",
        "schedule_ms",
        "response_cap_fraction",
        "reward",
    )
    summary = []
    for (experiment, policy), rows in sorted(groups.items()):
        result: dict[str, object] = {
            "experiment": experiment,
            "policy": policy,
            "seed_count": len({int(row["seed"]) for row in rows}),
            "measured_steps": len(rows),
            "worker_count": rows[0]["worker_count"],
            "requests_per_step": rows[0]["request_count"],
            "batches_with_at_least_one_capped_response_fraction": mean(
                [float(row["response_cap_fraction"]) > 0 for row in rows]
            ),
        }
        for field in fields:
            values = finite([float(row[field]) for row in rows])
            result[f"{field}_mean"] = mean(values)
            result[f"{field}_p95"] = percentile(values, 0.95)
        summary.append(result)
    return summary


def hierarchical_bootstrap_ci(
    values_by_seed: dict[int, list[float]], label: str, trials: int
) -> tuple[float, float]:
    if not values_by_seed:
        return math.nan, math.nan
    seed = int(hashlib.sha256(label.encode()).hexdigest()[:16], 16)
    generator = random.Random(seed)
    run_seeds = list(values_by_seed)
    estimates = []
    for _ in range(trials):
        sample = []
        for selected_seed in generator.choices(run_seeds, k=len(run_seeds)):
            values = values_by_seed[selected_seed]
            sample.extend(generator.choices(values, k=len(values)))
        estimates.append(mean(sample))
    return percentile(estimates, 0.025), percentile(estimates, 0.975)


def paired_differences(step_rows: list[dict[str, object]], bootstrap_trials: int) -> list[dict[str, object]]:
    comparisons = (
        ("two_gpu_independent", "history", "static"),
        ("two_gpu_independent", "round_robin", "static"),
        ("four_gpu_matched", "history", "round_robin"),
        ("four_gpu_matched", "tail", "round_robin"),
    )
    metrics = {
        "generation_s": "lower",
        "step_s": "lower",
        "rollout_tokens_s": "higher",
        "rollout_trajectories_s": "higher",
        "worker_generation_cv": "lower",
        "worker_completion_cv": "lower",
        "worker_finish_gap_s": "lower",
        "max_worker_response_tokens": "lower",
        "response_tokens": "neutral",
    }
    output = []
    for experiment, candidate, baseline in comparisons:
        candidate_rows = {
            (int(row["seed"]), int(row["step"])): row
            for row in step_rows
            if row["experiment"] == experiment and row["policy"] == candidate
        }
        baseline_rows = {
            (int(row["seed"]), int(row["step"])): row
            for row in step_rows
            if row["experiment"] == experiment and row["policy"] == baseline
        }
        keys = sorted(set(candidate_rows) & set(baseline_rows))
        if not keys:
            raise ValueError(f"No matched pairs for {experiment} {candidate} versus {baseline}")
        if any(candidate_rows[key]["prompt_sha256"] != baseline_rows[key]["prompt_sha256"] for key in keys):
            raise ValueError(f"Prompt mismatch for {experiment} {candidate} versus {baseline}")
        response_matches = sum(
            candidate_rows[key]["response_sha256"] == baseline_rows[key]["response_sha256"] for key in keys
        )
        for metric, better in metrics.items():
            pairs = []
            by_seed: dict[int, list[float]] = defaultdict(list)
            for key in keys:
                candidate_value = float(candidate_rows[key][metric])
                baseline_value = float(baseline_rows[key][metric])
                if not math.isfinite(candidate_value) or not math.isfinite(baseline_value):
                    continue
                delta = candidate_value - baseline_value
                pairs.append((candidate_value, baseline_value, delta))
                by_seed[key[0]].append(delta)
            if not pairs:
                continue
            deltas = [pair[2] for pair in pairs]
            ci_low, ci_high = hierarchical_bootstrap_ci(
                by_seed, f"{experiment}:{candidate}:{baseline}:{metric}", bootstrap_trials
            )
            if better == "lower":
                better_fraction = mean([delta < 0 for delta in deltas])
            elif better == "higher":
                better_fraction = mean([delta > 0 for delta in deltas])
            else:
                better_fraction = math.nan
            baseline_mean = mean([pair[1] for pair in pairs])
            output.append(
                {
                    "experiment": experiment,
                    "candidate": candidate,
                    "baseline": baseline,
                    "metric": metric,
                    "better_direction": better,
                    "seed_count": len(by_seed),
                    "matched_steps": len(pairs),
                    "response_hash_match_fraction": response_matches / len(keys),
                    "candidate_mean": mean([pair[0] for pair in pairs]),
                    "baseline_mean": baseline_mean,
                    "mean_delta_candidate_minus_baseline": mean(deltas),
                    "mean_delta_pct_of_baseline": 100 * mean(deltas) / baseline_mean if baseline_mean else math.nan,
                    "median_delta_candidate_minus_baseline": statistics.median(deltas),
                    "descriptive_hierarchical_bootstrap_ci95_low": ci_low,
                    "descriptive_hierarchical_bootstrap_ci95_high": ci_high,
                    "candidate_better_fraction": better_fraction,
                }
            )
    return output


def summarize_lengths(
    lengths: dict[tuple[str, str, str], list[int]], response_cap: int
) -> list[dict[str, object]]:
    rows = []
    for (experiment, policy, kind), values in sorted(lengths.items()):
        row: dict[str, object] = {
            "experiment": experiment,
            "policy": policy,
            "kind": kind,
            "unit": "rollout_request",
            **distribution([float(value) for value in values]),
        }
        row["response_cap"] = response_cap if kind == "response" else ""
        row["at_or_above_cap_fraction"] = (
            mean([value >= response_cap for value in values]) if kind == "response" else math.nan
        )
        rows.append(row)
    return rows


def parse_number(value: str) -> float:
    return float(value.strip().split()[0])


def profile_identity(path: Path) -> tuple[str, str, int, list[int]] | None:
    two_gpu = re.search(r"scheduler-b8-n4-(static|history|round_robin)-seed(\d+)-interactive", path.name)
    if two_gpu:
        return "two_gpu_independent", two_gpu.group(1), int(two_gpu.group(2)), [0, 1]
    four_gpu = re.search(r"scheduler-g4-b8-n3-compare-seed(\d+)-steps30-interactive", path.name)
    if four_gpu:
        return "four_gpu_matched", "comparison_all", int(four_gpu.group(1)), [0, 1, 2, 3]
    return None


def profile_statistics(
    profile_dir: Path, active_memory_mib: float
) -> list[dict[str, object]]:
    output = []
    for path in sorted(profile_dir.glob("*scheduler*-gpu.csv")):
        identity = profile_identity(path)
        if identity is None:
            continue
        experiment, policy, seed, selected_gpus = identity
        samples_by_gpu: dict[int, list[dict[str, object]]] = defaultdict(list)
        with path.open(newline="") as stream:
            for raw in csv.DictReader(stream, skipinitialspace=True):
                gpu = int(raw["index"].strip())
                if gpu not in selected_gpus:
                    continue
                samples_by_gpu[gpu].append(
                    {
                        "timestamp": datetime.strptime(raw["timestamp"].strip(), PROFILE_TIMESTAMP),
                        "gpu_utilization": parse_number(raw["utilization.gpu [%]"]),
                        "memory_utilization": parse_number(raw["utilization.memory [%]"]),
                        "memory_used": parse_number(raw["memory.used [MiB]"]),
                        "memory_total": parse_number(raw["memory.total [MiB]"]),
                        "power": parse_number(raw["power.draw [W]"]),
                    }
                )
        resident_by_gpu: dict[int, list[dict[str, object]]] = {}
        for gpu in selected_gpus:
            samples = samples_by_gpu[gpu]
            resident_indices = [
                index for index, sample in enumerate(samples) if float(sample["memory_used"]) >= active_memory_mib
            ]
            if not resident_indices:
                raise ValueError(f"{path}: GPU {gpu} never reached {active_memory_mib} MiB")
            resident_by_gpu[gpu] = samples[min(resident_indices) : max(resident_indices) + 1]

        worker_means = []
        for gpu in selected_gpus:
            samples = resident_by_gpu[gpu]
            utilization = [float(sample["gpu_utilization"]) for sample in samples]
            worker_means.append(mean(utilization))
            output.append(
                summarize_profile_samples(
                    experiment, policy, seed, path, f"gpu_{gpu}", samples, active_memory_mib, math.nan
                )
            )
        combined = [sample for gpu in selected_gpus for sample in resident_by_gpu[gpu]]
        output.append(
            summarize_profile_samples(
                experiment,
                policy,
                seed,
                path,
                "all_selected_gpus",
                combined,
                active_memory_mib,
                population_cv(worker_means),
            )
        )
    return output


def summarize_profile_samples(
    experiment: str,
    policy: str,
    seed: int,
    path: Path,
    scope: str,
    samples: list[dict[str, object]],
    active_memory_mib: float,
    worker_mean_utilization_cv: float,
) -> dict[str, object]:
    utilization = [float(sample["gpu_utilization"]) for sample in samples]
    memory_utilization = [float(sample["memory_utilization"]) for sample in samples]
    memory = [float(sample["memory_used"]) for sample in samples]
    memory_total = [float(sample["memory_total"]) for sample in samples]
    power = [float(sample["power"]) for sample in samples]
    timestamps = [sample["timestamp"] for sample in samples]
    return {
        "experiment": experiment,
        "policy": policy,
        "seed": seed,
        "source_profile": path.name,
        "scope": scope,
        "interval_definition": f"first_to_last_sample_with_memory_at_least_{active_memory_mib:g}_mib",
        "samples": len(samples),
        "duration_s": (max(timestamps) - min(timestamps)).total_seconds(),
        "gpu_utilization_mean_pct": mean(utilization),
        "gpu_utilization_p05_pct": percentile(utilization, 0.05),
        "gpu_utilization_p50_pct": percentile(utilization, 0.50),
        "gpu_utilization_p95_pct": percentile(utilization, 0.95),
        "gpu_utilization_zero_fraction": mean([value == 0 for value in utilization]),
        "gpu_utilization_below_10_fraction": mean([value < 10 for value in utilization]),
        "memory_controller_utilization_mean_pct": mean(memory_utilization),
        "memory_controller_utilization_p95_pct": percentile(memory_utilization, 0.95),
        "memory_used_mean_mib": mean(memory),
        "memory_used_peak_mib": max(memory),
        "memory_used_peak_fraction": max(memory) / max(memory_total),
        "power_mean_w": mean(power),
        "power_p95_w": percentile(power, 0.95),
        "mean_gpu_utilization_cv_across_workers": worker_mean_utilization_cv,
    }


def summarize_gpu_profiles(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        if row["scope"] == "all_selected_gpus":
            groups[(str(row["experiment"]), str(row["policy"]))].append(row)
    fields = (
        "duration_s",
        "gpu_utilization_mean_pct",
        "gpu_utilization_p05_pct",
        "gpu_utilization_p50_pct",
        "gpu_utilization_p95_pct",
        "gpu_utilization_zero_fraction",
        "gpu_utilization_below_10_fraction",
        "memory_controller_utilization_mean_pct",
        "memory_controller_utilization_p95_pct",
        "memory_used_mean_mib",
        "power_mean_w",
        "power_p95_w",
        "mean_gpu_utilization_cv_across_workers",
    )
    output = []
    for (experiment, policy), group in sorted(groups.items()):
        row: dict[str, object] = {
            "experiment": experiment,
            "policy": policy,
            "profile_count": len(group),
            "seed_count": len({int(item["seed"]) for item in group}),
            "profile_scope": "model_resident_full_process",
        }
        for field in fields:
            row[f"{field}_mean_across_runs"] = mean([float(item[field]) for item in group])
        row["memory_used_peak_mib_max_across_runs"] = max(float(item["memory_used_peak_mib"]) for item in group)
        row["memory_used_peak_fraction_max_across_runs"] = max(
            float(item["memory_used_peak_fraction"]) for item in group
        )
        output.append(row)
    return output


def section6_audit_rows() -> list[dict[str, str]]:
    return [
        {
            "section": "6.1 Workloads",
            "requirement": "GSM8K reasoning workload",
            "status": "complete",
            "evidence": "two- and four-GPU live GRPO runs",
            "limitation": "Qwen2.5-0.5B-Instruct only",
        },
        {
            "section": "6.1 Workloads",
            "requirement": "controlled low, medium, and high response variance",
            "status": "missing",
            "evidence": "natural GSM8K variation is summarized",
            "limitation": "no controlled workload groups",
        },
        {
            "section": "6.1 Workloads",
            "requirement": "long-context workload",
            "status": "missing",
            "evidence": "none",
            "limitation": "512-token response cap and T4 memory",
        },
        {
            "section": "6.2 Baselines",
            "requirement": "static and default veRL dispatch",
            "status": "complete",
            "evidence": "static live runs",
            "limitation": "assignment-equivalent wrapper adds instrumentation and per-request seeds",
        },
        {
            "section": "6.2 Baselines",
            "requirement": "random assignment",
            "status": "partial",
            "evidence": "random equal-count CPU trace replay",
            "limitation": "no live random-policy run",
        },
        {
            "section": "6.2 Baselines",
            "requirement": "token-based dynamic batching",
            "status": "missing",
            "evidence": "none at rollout request layer",
            "limitation": "vLLM capacity setting is not a controller policy",
        },
        {
            "section": "6.2 Baselines",
            "requirement": "asynchronous veRL rollout",
            "status": "missing",
            "evidence": "none",
            "limitation": "current implementation is synchronous",
        },
        {
            "section": "6.3 Metrics",
            "requirement": "rollout tokens and trajectories per second",
            "status": "complete",
            "evidence": "policy-metrics.csv",
            "limitation": "four-GPU experiment uses frozen weights",
        },
        {
            "section": "6.3 Metrics",
            "requirement": "end-to-end training throughput and iteration latency",
            "status": "partial",
            "evidence": "two-GPU step time and trajectories per second",
            "limitation": "four-GPU comparison step includes three rollouts",
        },
        {
            "section": "6.3 Metrics",
            "requirement": "GPU utilization",
            "status": "partial",
            "evidence": "gpu-profile-metrics.csv",
            "limitation": "one-second full-process samples cannot isolate rollout from actor work",
        },
        {
            "section": "6.3 Metrics",
            "requirement": "worker completion-time coefficient of variation",
            "status": "complete",
            "evidence": "policy-metrics.csv and policy-step-metrics.csv",
            "limitation": "descriptive measurements from two workload shapes",
        },
        {
            "section": "6.3 Metrics",
            "requirement": "peak GPU memory and KV-cache utilization",
            "status": "partial",
            "evidence": "nvidia-smi peak memory in gpu-profile-metrics.csv",
            "limitation": "KV-cache occupancy is not instrumented",
        },
        {
            "section": "6.3 Metrics",
            "requirement": "time-to-target reward and learning behavior",
            "status": "missing",
            "evidence": "short reward checks only",
            "limitation": "scheduler comparisons freeze actor weights",
        },
        {
            "section": "6.4 Ablations",
            "requirement": "workload prediction and scheduling policy",
            "status": "partial",
            "evidence": "static, round-robin, history, tail, and oracle trace replay",
            "limitation": "prediction accuracy is not yet reported directly",
        },
        {
            "section": "6.4 Ablations",
            "requirement": "token budget",
            "status": "missing",
            "evidence": "none",
            "limitation": "equal request counts are enforced",
        },
        {
            "section": "6.4 Ablations",
            "requirement": "number of rollout workers",
            "status": "partial",
            "evidence": "two- and four-GPU live experiments",
            "limitation": "request shape differs, so this is not a controlled scaling comparison",
        },
        {
            "section": "6.4 Ablations",
            "requirement": "prompt and response variance",
            "status": "missing",
            "evidence": "natural distributions only",
            "limitation": "no controlled variance experiment",
        },
        {
            "section": "6.4 Ablations",
            "requirement": "rollout-to-training GPU ratio and sync versus async",
            "status": "missing",
            "evidence": "none",
            "limitation": "single synchronous hybrid worker group",
        },
    ]


def write_readme(output_dir: Path, step_rows: list[dict[str, object]], worker_rows: list[dict[str, object]]) -> None:
    output_dir.joinpath("README.md").write_text(
        "\n".join(
            [
                "# Proposal metric audit",
                "",
                "This directory is generated by `local/grpo_baseline/audit_scheduler_metrics.py`.",
                "It validates and summarizes completed scheduler records without launching veRL.",
                "",
                f"- Validated measured policy steps: {len(step_rows)}",
                f"- Validated worker-step observations: {len(worker_rows)}",
                "- Two-GPU warmup: steps 1--5",
                "- Four-GPU warmup: steps 1--6",
                "- Response cap: 512 tokens",
                "",
                "## Files",
                "",
                "- `policy-metrics.csv` aggregates the proposal-aligned performance metrics.",
                "- `policy-step-metrics.csv` preserves one validated row per policy and measured step.",
                "- `worker-step-metrics.csv` is the Phase 2 completion-time modeling dataset.",
                "- `length-distributions.csv` summarizes prompt and response lengths per rollout request.",
                "- `paired-policy-differences.csv` reports candidate-minus-baseline deltas and descriptive",
                "  95% hierarchical bootstrap intervals, resampling both seeds and matched steps.",
                "- `gpu-profile-metrics.csv` summarizes the model-resident interval of each process.",
                "- `gpu-profile-summary.csv` aggregates full-process GPU profiles across runs.",
                "- `section6-audit.csv` records complete, partial, and missing proposal requirements.",
                "- `artifact-manifest.sha256` verifies portable source, raw evidence, and result files.",
                "",
                "## Metric definitions",
                "",
                "`worker_completion_cv` is the population standard deviation divided by the mean of",
                "worker finish times measured relative to controller dispatch. `worker_generation_cv`",
                "uses local vLLM generation durations. Trajectory throughput is the fixed number of",
                "rollout requests divided by generation time.",
                "",
                "GPU profile statistics use samples between the first and last point at which the model",
                "occupies at least 1000 MiB on the selected GPU. These samples cover the full process and",
                "cannot separate rollout utilization from weight synchronization or actor computation.",
                "The older two-GPU record schema did not store individual request lengths, so exact",
                "per-request length distributions are reported from the four-GPU records. The bootstrap",
                "intervals remain descriptive because there are only two or three independent run seeds.",
                "",
            ]
        )
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(repo_root: Path, storage_dir: Path, output_dir: Path) -> None:
    paths = set()
    local_dir = repo_root / "local" / "grpo_baseline"
    paths.update(path for path in local_dir.iterdir() if path.is_file())
    paths.update((storage_dir / "logs").glob("scheduler*.log"))
    paths.update((storage_dir / "profiles").glob("*scheduler*-gpu.csv"))
    paths.update(path for path in (storage_dir / "results").rglob("*") if path.is_file())
    runtime = storage_dir / "source" / "verl-v0.5.0" / "verl"
    paths.update(
        {
            runtime / "trainer" / "ppo" / "ray_trainer.py",
            runtime / "trainer" / "ppo" / "rollout_dispatch.py",
            runtime / "utils" / "rollout_scheduling.py",
            runtime / "workers" / "rollout" / "vllm_rollout" / "vllm_rollout_spmd.py",
            storage_dir / "packages.txt",
        }
    )
    manifest = output_dir / "artifact-manifest.sha256"
    paths.discard(manifest)
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise ValueError(f"Missing manifest inputs: {missing}")
    lines = [f"{sha256(path)}  {path.relative_to(repo_root)}" for path in sorted(paths)]
    manifest.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage-dir", type=Path, default=Path("outputs/grpo-aws"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/grpo-aws/results/proposal-metrics"))
    parser.add_argument("--response-cap", type=int, default=512)
    parser.add_argument("--active-memory-mib", type=float, default=1000.0)
    parser.add_argument("--bootstrap-trials", type=int, default=10_000)
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    storage_dir = args.storage_dir.resolve()
    output_dir = args.output_dir.resolve()

    two_steps, two_workers, two_lengths = read_two_gpu_runs(storage_dir / "logs", args.response_cap)
    four_steps, four_workers, four_lengths = read_four_gpu_runs(storage_dir / "logs", args.response_cap)
    step_rows = two_steps + four_steps
    worker_rows = two_workers + four_workers
    lengths = two_lengths
    for key, values in four_lengths.items():
        lengths[key].extend(values)

    write_rows(output_dir / "policy-metrics.csv", summarize_policies(step_rows))
    write_rows(output_dir / "policy-step-metrics.csv", step_rows)
    write_rows(output_dir / "worker-step-metrics.csv", worker_rows)
    write_rows(output_dir / "length-distributions.csv", summarize_lengths(lengths, args.response_cap))
    write_rows(output_dir / "paired-policy-differences.csv", paired_differences(step_rows, args.bootstrap_trials))
    profile_rows = profile_statistics(storage_dir / "profiles", args.active_memory_mib)
    write_rows(output_dir / "gpu-profile-metrics.csv", profile_rows)
    write_rows(output_dir / "gpu-profile-summary.csv", summarize_gpu_profiles(profile_rows))
    write_rows(output_dir / "section6-audit.csv", section6_audit_rows())
    write_readme(output_dir, step_rows, worker_rows)
    write_manifest(repo_root, storage_dir, output_dir)


if __name__ == "__main__":
    main()
