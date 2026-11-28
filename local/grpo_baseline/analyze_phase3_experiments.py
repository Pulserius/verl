#!/usr/bin/env python3
"""Validate and summarize the controlled Phase 3 scheduler experiments."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import random
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from itertools import permutations
from pathlib import Path

from analyze_midterm import mean, parse_log, percentile, write_rows
from audit_scheduler_metrics import distribution, make_rows, population_cv
from summarize_scheduler import read_benchmark_records

POLICIES = ("round_robin", "history", "tail")
POLICY_ORDERS = tuple(permutations(POLICIES))
SEEDS = (0, 1)
LENGTH_PROFILES = {
    "low": (224, 256, 288),
    "medium": (128, 256, 384),
    "high": (32, 256, 512),
}
STEPS = 30
WARMUP_STEPS = 6
REQUESTS_PER_STEP = 24
PROFILE_TIMESTAMP = "%Y/%m/%d %H:%M:%S.%f"
PHASE3_PATTERN = re.compile(
    r"scheduler-phase3-controlled-g(?P<gpus>[24])-(?P<profile>low|medium|high)-b8-n3-seed"
    r"(?P<seed>[01])-steps30\.log"
)


@dataclass(frozen=True)
class RunSpec:
    path: Path
    gpus: int
    length_profile: str
    seed: int

    @property
    def key(self) -> tuple[int, str, int]:
        return self.gpus, self.length_profile, self.seed

    @property
    def experiment(self) -> str:
        return f"g{self.gpus}_{self.length_profile}"


def finite(values: list[float]) -> list[float]:
    return [value for value in values if math.isfinite(value)]


def mean_finite(values: list[float]) -> float:
    selected = finite(values)
    return mean(selected) if selected else math.nan


def safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator != 0 else math.nan


def discover_runs(log_dir: Path) -> list[RunSpec]:
    runs: dict[tuple[int, str, int], RunSpec] = {}
    for path in sorted(log_dir.glob("scheduler-phase3-controlled-*.log")):
        match = PHASE3_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        spec = RunSpec(
            path=path,
            gpus=int(match.group("gpus")),
            length_profile=match.group("profile"),
            seed=int(match.group("seed")),
        )
        if spec.key in runs:
            raise ValueError(f"Duplicate Phase 3 run for {spec.key}: {path}")
        runs[spec.key] = spec

    expected = {
        *((4, profile, seed) for profile in LENGTH_PROFILES for seed in SEEDS),
        *((2, "high", seed) for seed in SEEDS),
    }
    if set(runs) != expected:
        missing = sorted(expected - set(runs))
        extra = sorted(set(runs) - expected)
        raise ValueError(f"Phase 3 matrix is incomplete; missing={missing}, extra={extra}")
    return [runs[key] for key in sorted(runs)]


def read_run(
    spec: RunSpec,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    grouped: dict[int, dict[str, dict]] = defaultdict(dict)
    for record in read_benchmark_records(spec.path):
        step = int(record["step"])
        policy = str(record["policy"])
        if policy in grouped[step]:
            raise ValueError(f"{spec.path}: duplicate {policy} record at step {step}")
        grouped[step][policy] = record

    expected_steps = set(range(1, STEPS + 1))
    if set(grouped) != expected_steps or not expected_steps <= set(parse_log(spec.path)):
        raise ValueError(f"{spec.path}: expected {STEPS} completed training steps")

    step_rows: list[dict[str, object]] = []
    worker_rows: list[dict[str, object]] = []
    request_rows: list[dict[str, object]] = []
    for step, records in sorted(grouped.items()):
        if set(records) != set(POLICIES):
            raise ValueError(f"{spec.path}: incomplete policy set at step {step}")
        order = POLICY_ORDERS[(step - 1) % len(POLICY_ORDERS)]
        if any(int(records[policy]["order"]) != position for position, policy in enumerate(order, 1)):
            raise ValueError(f"{spec.path}: unexpected policy order at step {step}")
        baseline = records["round_robin"]
        if any(record["prompt_sha256"] != baseline["prompt_sha256"] for record in records.values()):
            raise ValueError(f"{spec.path}: policies saw different prompts at step {step}")
        if any(int(record["seed"]) != spec.seed for record in records.values()):
            raise ValueError(f"{spec.path}: rollout seed mismatch")
        expected_lengths = [
            LENGTH_PROFILES[spec.length_profile][
                (int(prompt_tokens) // 16) % len(LENGTH_PROFILES[spec.length_profile])
            ]
            for prompt_tokens in baseline["prompt_lengths"]
        ]
        for policy, record in records.items():
            if [int(value) for value in record["response_lengths"]] != expected_lengths:
                raise ValueError(
                    f"{spec.path}: {policy} did not realize the controlled length profile at step {step}"
                )
        if step <= WARMUP_STEPS:
            continue

        for policy in POLICIES:
            row, workers = make_rows(
                spec.experiment,
                spec.path,
                records[policy],
                512,
                timing=None,
            )
            if int(row["worker_count"]) != spec.gpus or int(row["request_count"]) != REQUESTS_PER_STEP:
                raise ValueError(f"{spec.path}: unexpected worker or request count at step {step}")
            metadata = {
                "gpus": spec.gpus,
                "length_profile": spec.length_profile,
                "response_content_matches_round_robin": (
                    records[policy]["response_sha256"] == baseline["response_sha256"]
                ),
                "assignment_matches_round_robin": (
                    records[policy]["assignment"] == baseline["assignment"]
                ),
                "assignment_matches_history": (
                    records[policy]["assignment"] == records["history"]["assignment"]
                ),
            }
            row.update(metadata)
            for worker in workers:
                worker.update(metadata)
            step_rows.append(row)
            worker_rows.extend(workers)

        prompts = [int(value) for value in baseline["prompt_lengths"]]
        responses = [int(value) for value in baseline["response_lengths"]]
        if len(prompts) != REQUESTS_PER_STEP or len(responses) != REQUESTS_PER_STEP:
            raise ValueError(f"{spec.path}: unexpected request-length count at step {step}")
        batch_std = statistics.pstdev(responses)
        for request, (prompt, response) in enumerate(zip(prompts, responses, strict=True)):
            request_rows.append(
                {
                    "gpus": spec.gpus,
                    "length_profile": spec.length_profile,
                    "seed": spec.seed,
                    "step": step,
                    "request": request,
                    "prompt_tokens": prompt,
                    "response_tokens": response,
                    "prompt_length_bucket": prompt // 16,
                    "controlled_budget": expected_lengths[request],
                    "at_global_cap": response >= 512,
                    "batch_response_std": batch_std,
                    "prompt_sha256": baseline["prompt_sha256"],
                    "response_sha256": baseline["response_sha256"],
                    "source_log": spec.path.name,
                }
            )
    return step_rows, worker_rows, request_rows


def validate_cross_run_identity(step_rows: list[dict[str, object]]) -> None:
    canonical = [row for row in step_rows if row["policy"] == "round_robin"]
    by_seed_step: dict[tuple[int, int], list[dict[str, object]]] = defaultdict(list)
    for row in canonical:
        seed_step = int(row["seed"]), int(row["step"])
        by_seed_step[seed_step].append(row)
    for key, rows in by_seed_step.items():
        if len({str(row["prompt_sha256"]) for row in rows}) != 1:
            raise ValueError(f"Controlled runs use different prompts for seed/step {key}")


def summarize_workloads(request_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[int, str], list[dict[str, object]]] = defaultdict(list)
    for row in request_rows:
        groups[(int(row["gpus"]), str(row["length_profile"]))].append(row)
    output = []
    for (gpus, profile), rows in sorted(groups.items()):
        prompts = [float(row["prompt_tokens"]) for row in rows]
        responses = [float(row["response_tokens"]) for row in rows]
        batches: dict[tuple[int, int], list[dict[str, object]]] = defaultdict(list)
        for row in rows:
            batches[(int(row["seed"]), int(row["step"]))].append(row)
        result: dict[str, object] = {
            "gpus": gpus,
            "length_profile": profile,
            "profile_budgets": "+".join(str(value) for value in LENGTH_PROFILES[profile]),
            "seeds": len({int(row["seed"]) for row in rows}),
            "measured_steps": len(batches),
            "requests": len(rows),
            "global_cap_request_fraction": mean([float(row["at_global_cap"]) for row in rows]),
            "batches_with_global_cap_fraction": mean(
                [any(bool(row["at_global_cap"]) for row in batch) for batch in batches.values()]
            ),
            "batch_response_std_mean": mean(
                [statistics.pstdev([float(row["response_tokens"]) for row in batch]) for batch in batches.values()]
            ),
        }
        result.update({f"prompt_{key}": value for key, value in distribution(prompts).items()})
        result.update({f"response_{key}": value for key, value in distribution(responses).items()})
        output.append(result)
    return output


def summarize_policies(step_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    fields = (
        "generation_s",
        "rollout_tokens_s",
        "rollout_trajectories_s",
        "max_worker_response_tokens",
        "max_worker_longest_response",
        "worker_response_tokens_cv",
        "worker_generation_cv",
        "worker_completion_cv",
        "worker_finish_gap_s",
        "schedule_ms",
        "response_cap_fraction",
    )
    groups: dict[tuple[int, str, str], list[dict[str, object]]] = defaultdict(list)
    for row in step_rows:
        groups[(int(row["gpus"]), str(row["length_profile"]), str(row["policy"]))].append(row)
    output = []
    for (gpus, profile, policy), rows in sorted(groups.items()):
        result: dict[str, object] = {
            "gpus": gpus,
            "length_profile": profile,
            "policy": policy,
            "seed_count": len({int(row["seed"]) for row in rows}),
            "measured_steps": len(rows),
            "requests_per_step": rows[0]["request_count"],
        }
        for field in fields:
            values = finite([float(row[field]) for row in rows])
            result[f"{field}_mean"] = mean(values)
            result[f"{field}_p95"] = percentile(values, 0.95)
        for field in (
            "response_content_matches_round_robin",
            "assignment_matches_round_robin",
            "assignment_matches_history",
        ):
            result[f"{field}_fraction"] = mean([float(row[field]) for row in rows])
        output.append(result)
    return output


def bootstrap_ci(values_by_seed: dict[int, list[float]], label: str, trials: int) -> tuple[float, float]:
    generator = random.Random(int(hashlib.sha256(label.encode()).hexdigest()[:16], 16))
    seeds = sorted(values_by_seed)
    estimates = []
    for _ in range(trials):
        values = []
        for selected in generator.choices(seeds, k=len(seeds)):
            batch = values_by_seed[selected]
            values.extend(generator.choices(batch, k=len(batch)))
        estimates.append(mean(values))
    return percentile(estimates, 0.025), percentile(estimates, 0.975)


PAIR_METRICS = {
    "generation_s": "lower",
    "rollout_tokens_s": "higher",
    "rollout_trajectories_s": "higher",
    "max_worker_response_tokens": "lower",
    "max_worker_longest_response": "lower",
    "worker_response_tokens_cv": "lower",
    "worker_generation_cv": "lower",
    "worker_completion_cv": "lower",
    "worker_finish_gap_s": "lower",
    "schedule_ms": "lower",
}


def paired_policy_effects(
    step_rows: list[dict[str, object]], bootstrap_trials: int
) -> list[dict[str, object]]:
    indexed = {
        (
            int(row["gpus"]),
            str(row["length_profile"]),
            str(row["policy"]),
            int(row["seed"]),
            int(row["step"]),
        ): row
        for row in step_rows
    }
    output = []
    for gpus, profile in sorted(
        {(int(row["gpus"]), str(row["length_profile"])) for row in step_rows}
    ):
        for candidate in ("history", "tail"):
            keys = [(seed, step) for seed in SEEDS for step in range(WARMUP_STEPS + 1, STEPS + 1)]
            for metric, direction in PAIR_METRICS.items():
                pairs = []
                for seed, step in keys:
                    candidate_row = indexed[(gpus, profile, candidate, seed, step)]
                    baseline_row = indexed[(gpus, profile, "round_robin", seed, step)]
                    if candidate_row["prompt_sha256"] != baseline_row["prompt_sha256"]:
                        raise ValueError("Paired policy comparison has mismatched prompts")
                    candidate_value = float(candidate_row[metric])
                    baseline_value = float(baseline_row[metric])
                    pairs.append(
                        (
                            seed,
                            candidate_value,
                            baseline_value,
                            bool(candidate_row["response_content_matches_round_robin"]),
                        )
                    )
                deltas_by_seed: dict[int, list[float]] = defaultdict(list)
                for seed, candidate_value, baseline_value, _ in pairs:
                    deltas_by_seed[seed].append(candidate_value - baseline_value)
                ci_low, ci_high = bootstrap_ci(
                    deltas_by_seed,
                    f"policy:{gpus}:{profile}:{candidate}:{metric}",
                    bootstrap_trials,
                )
                for scope, seed, selected in [
                    ("aggregate", "all", pairs),
                    *[("seed", value, [pair for pair in pairs if pair[0] == value]) for value in SEEDS],
                ]:
                    deltas = [
                        candidate_value - baseline_value
                        for _, candidate_value, baseline_value, _ in selected
                    ]
                    relatives = [
                        safe_ratio(100 * (candidate_value - baseline_value), baseline_value)
                        for _, candidate_value, baseline_value, _ in selected
                    ]
                    better = [
                        delta < 0 if direction == "lower" else delta > 0 for delta in deltas
                    ]
                    result: dict[str, object] = {
                        "scope": scope,
                        "seed": seed,
                        "gpus": gpus,
                        "length_profile": profile,
                        "candidate": candidate,
                        "baseline": "round_robin",
                        "metric": metric,
                        "better_direction": direction,
                        "matched_steps": len(selected),
                        "candidate_mean": mean([value for _, value, _, _ in selected]),
                        "baseline_mean": mean([value for _, _, value, _ in selected]),
                        "mean_delta_candidate_minus_baseline": mean(deltas),
                        "mean_paired_delta_pct": mean_finite(relatives),
                        "candidate_better_fraction": mean(better),
                        "response_content_match_fraction": mean(
                            [matches for _, _, _, matches in selected]
                        ),
                    }
                    if scope == "aggregate":
                        result["descriptive_hierarchical_bootstrap_ci95_low"] = ci_low
                        result["descriptive_hierarchical_bootstrap_ci95_high"] = ci_high
                    output.append(result)
    return output


def worker_scaling_effects(
    step_rows: list[dict[str, object]], bootstrap_trials: int
) -> list[dict[str, object]]:
    indexed = {
        (
            int(row["gpus"]),
            str(row["length_profile"]),
            str(row["policy"]),
            int(row["seed"]),
            int(row["step"]),
        ): row
        for row in step_rows
    }
    output = []
    for policy in POLICIES:
        for metric, direction in PAIR_METRICS.items():
            pairs = []
            for seed in SEEDS:
                for step in range(WARMUP_STEPS + 1, STEPS + 1):
                    two = indexed[(2, "high", policy, seed, step)]
                    four = indexed[(4, "high", policy, seed, step)]
                    if two["prompt_sha256"] != four["prompt_sha256"]:
                        raise ValueError("Worker-scaling comparison is not prompt-identical")
                    pairs.append(
                        (
                            seed,
                            float(four[metric]),
                            float(two[metric]),
                            two["response_sha256"] == four["response_sha256"],
                        )
                    )
            deltas_by_seed: dict[int, list[float]] = defaultdict(list)
            for seed, four_value, two_value, _ in pairs:
                deltas_by_seed[seed].append(four_value - two_value)
            ci_low, ci_high = bootstrap_ci(
                deltas_by_seed, f"scaling:{policy}:{metric}", bootstrap_trials
            )
            for scope, seed, selected in [
                ("aggregate", "all", pairs),
                *[("seed", value, [pair for pair in pairs if pair[0] == value]) for value in SEEDS],
            ]:
                deltas = [four - two for _, four, two, _ in selected]
                result: dict[str, object] = {
                    "scope": scope,
                    "seed": seed,
                    "length_profile": "high",
                    "policy": policy,
                    "metric": metric,
                    "better_direction": direction,
                    "matched_steps": len(selected),
                    "four_gpu_mean": mean([four for _, four, _, _ in selected]),
                    "two_gpu_mean": mean([two for _, _, two, _ in selected]),
                    "mean_delta_four_minus_two": mean(deltas),
                    "mean_paired_delta_pct": mean_finite(
                        [safe_ratio(100 * (four - two), two) for _, four, two, _ in selected]
                    ),
                    "mean_four_over_two_ratio": mean_finite(
                        [safe_ratio(four, two) for _, four, two, _ in selected]
                    ),
                    "mean_two_over_four_ratio": mean_finite(
                        [safe_ratio(two, four) for _, four, two, _ in selected]
                    ),
                    "response_content_match_fraction": mean(
                        [matches for _, _, _, matches in selected]
                    ),
                }
                if scope == "aggregate":
                    result["descriptive_hierarchical_bootstrap_ci95_low"] = ci_low
                    result["descriptive_hierarchical_bootstrap_ci95_high"] = ci_high
                output.append(result)
    return output


def parse_number(value: str) -> float:
    match = re.search(r"-?[0-9]+(?:\.[0-9]+)?", value)
    return float(match.group()) if match else math.nan


def profile_for_run(spec: RunSpec, profile_dir: Path, active_memory_mib: float) -> dict[str, object]:
    matches = sorted(profile_dir.glob(f"*{spec.path.stem}-interactive-gpu.csv"))
    if len(matches) != 1:
        raise ValueError(f"Expected one GPU profile for {spec.path.name}, found {matches}")
    path = matches[0]
    samples: dict[int, list[dict[str, float | datetime]]] = defaultdict(list)
    with path.open(newline="") as stream:
        for raw in csv.DictReader(stream, skipinitialspace=True):
            gpu = int(raw["index"].strip())
            if gpu >= spec.gpus:
                continue
            samples[gpu].append(
                {
                    "timestamp": datetime.strptime(raw["timestamp"].strip(), PROFILE_TIMESTAMP),
                    "utilization": parse_number(raw["utilization.gpu [%]"]),
                    "memory_used": parse_number(raw["memory.used [MiB]"]),
                    "power": parse_number(raw["power.draw [W]"]),
                }
            )
    resident: dict[int, list[dict[str, float | datetime]]] = {}
    for gpu in range(spec.gpus):
        indices = [
            index
            for index, sample in enumerate(samples[gpu])
            if float(sample["memory_used"]) >= active_memory_mib
        ]
        if not indices:
            raise ValueError(f"{path}: GPU {gpu} never became model-resident")
        resident[gpu] = samples[gpu][min(indices) : max(indices) + 1]
    combined = [sample for gpu in range(spec.gpus) for sample in resident[gpu]]
    worker_means = [mean([float(sample["utilization"]) for sample in resident[gpu]]) for gpu in range(spec.gpus)]
    utilization = [float(sample["utilization"]) for sample in combined]
    memory = [float(sample["memory_used"]) for sample in combined]
    power = [float(sample["power"]) for sample in combined]
    return {
        "gpus": spec.gpus,
        "length_profile": spec.length_profile,
        "seed": spec.seed,
        "source_profile": path.name,
        "samples": len(combined),
        "gpu_utilization_mean_pct": mean(utilization),
        "gpu_utilization_p50_pct": percentile(utilization, 0.50),
        "gpu_utilization_p95_pct": percentile(utilization, 0.95),
        "gpu_utilization_below_10_fraction": mean([value < 10 for value in utilization]),
        "gpu_utilization_cv_across_workers": population_cv(worker_means),
        "peak_memory_mib": max(memory),
        "mean_power_w": mean(power),
    }


def update_section6_audit(path: Path) -> list[dict[str, object]]:
    with path.open(newline="") as stream:
        rows: list[dict[str, object]] = list(csv.DictReader(stream))
    updates = {
        "controlled low, medium, and high response variance": (
            "complete",
            "paired live low-, medium-, and high-spread controlled token-budget profiles",
            "synthetic budgets are tied to prompt-length buckets and ignore EOS",
        ),
        "workload prediction and scheduling policy": (
            "complete",
            "live round-robin/history/tail plus causal predictor and oracle replay tables",
            "only two independent live seeds",
        ),
        "token budget": (
            "partial",
            "offline adaptive token-budget and bounded-count replay",
            "variable request counts remain outside live latency-model support",
        ),
        "number of rollout workers": (
            "complete",
            "request-identical two- versus four-GPU live comparison",
            "single node and one model size",
        ),
        "prompt and response variance": (
            "complete",
            "paired exact-length profile ablation with per-request distributions",
            "prompt distribution is held fixed rather than independently varied",
        ),
    }
    for row in rows:
        requirement = str(row["requirement"])
        if requirement in updates:
            status, evidence, limitation = updates[requirement]
            row.update(status=status, evidence=evidence, limitation=limitation)
    return rows


def write_decision(
    path: Path,
    workload_rows: list[dict[str, object]],
    policy_effects: list[dict[str, object]],
    scaling_effects: list[dict[str, object]],
) -> None:
    workload = {
        (int(row["gpus"]), str(row["length_profile"])): row for row in workload_rows
    }
    generation = [
        row
        for row in policy_effects
        if row["scope"] == "aggregate" and row["metric"] == "generation_s" and row["gpus"] == 4
    ]
    best = min(generation, key=lambda row: float(row["mean_paired_delta_pct"]))
    scaling = next(
        row
        for row in scaling_effects
        if row["scope"] == "aggregate"
        and row["policy"] == "round_robin"
        and row["metric"] == "generation_s"
    )
    lines = [
        "# Phase 3 controlled-experiment decision",
        "",
        "All scheduler changes below are paired live measurements on identical prompts and exact",
        "per-request response-length budgets. Negative latency changes mean faster generation.",
        "",
        "## Workload manipulation",
        "",
    ]
    for profile in LENGTH_PROFILES:
        row = workload[(4, profile)]
        lines.append(
            f"- {profile.title()} profile ({row['profile_budgets']} tokens): response std "
            f"{float(row['response_std']):.2f} tokens"
        )
    lines.extend(
        [
            "",
            "## Scheduler result",
            "",
            f"- Best four-GPU policy/profile: `{best['candidate']}` on `{best['length_profile']}`",
            f"- Mean paired generation change: {float(best['mean_paired_delta_pct']):+.2f}%",
            f"- Candidate faster fraction: {100 * float(best['candidate_better_fraction']):.1f}%",
            "",
            "## Worker scaling",
            "",
            f"- Round-robin four-versus-two-GPU latency change: {float(scaling['mean_paired_delta_pct']):+.2f}%",
            f"- Mean two/four latency ratio: {float(scaling['mean_two_over_four_ratio']):.3f}x",
            "",
            "These results characterize when the existing scheduler helps; they do not authorize",
            "a new scheduler automatically. A dynamic-queue prototype remains optional after all",
            "raw evidence is packaged.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def write_readme(output_dir: Path, runs: list[RunSpec], measured_steps: int) -> None:
    output_dir.joinpath("README.md").write_text(
        "\n".join(
            [
                "# Phase 3 controlled scheduler experiments",
                "",
                "Generated by `local/grpo_baseline/analyze_phase3_experiments.py`.",
                "The analysis validates paired live response-variance and worker-count experiments.",
                "",
                f"- Validated runs: {len(runs)}",
                f"- Measured policy steps after warmup: {measured_steps}",
                "- Global rollout requests per step: 24",
                "- Warmup: steps 1--6; measured: steps 7--30",
                "- Frozen actor weights and deterministic per-request seeds",
                "- Exact per-request token budgets make policy workloads length-identical",
                "",
                "## Files",
                "",
                "- `policy-step-metrics.csv`: one row per policy and measured live step.",
                "- `worker-step-metrics.csv`: per-worker assignment and completion metrics.",
                "- `request-lengths.csv`: canonical round-robin request lengths.",
                "- `workload-summary.csv`: prompt/response distributions by profile and worker count.",
                "- `policy-summary.csv`: aggregate policy performance.",
                "- `paired-policy-effects.csv`: paired scheduler-minus-round-robin effects.",
                "- `worker-scaling-effects.csv`: request-identical four-versus-two-GPU effects.",
                "- `gpu-profile-metrics.csv`: full-process nvidia-smi summaries.",
                "- `section6-audit.csv`: proposal coverage updated with Phases 2 and 3.",
                "- `decision.md`: concise interpretation of the controlled results.",
                "- `artifact-manifest.sha256`: source, input, and output integrity manifest.",
                "",
                "GPU utilization covers each model-resident process interval, not rollout-only",
                "kernels. Bootstrap intervals are descriptive because there are only two seeds.",
                "The synthetic profiles use prompt-length buckets and ignore EOS to realize exact",
                "low-, medium-, and high-spread response budgets. They are stress workloads, not",
                "samples of the natural GSM8K response distribution.",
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


def write_manifest(
    repo_root: Path,
    storage_dir: Path,
    phase1_dir: Path,
    output_dir: Path,
    runs: list[RunSpec],
    profile_rows: list[dict[str, object]],
) -> None:
    local_dir = repo_root / "local" / "grpo_baseline"
    paths = {
        local_dir / "README.md",
        local_dir / "analyze_midterm.py",
        local_dir / "analyze_phase3_experiments.py",
        local_dir / "audit_scheduler_metrics.py",
        local_dir / "run_aws_scheduler_phase3.sh",
        local_dir / "run_v100_grpo.sh",
        local_dir / "rollout_scheduling.py",
        local_dir / "summarize_scheduler.py",
        local_dir / "verl-v0.5-controlled-length-profiles.patch",
        storage_dir / "packages.txt",
        phase1_dir / "section6-audit.csv",
        storage_dir
        / "source"
        / "verl-v0.5.0"
        / "verl"
        / "workers"
        / "rollout"
        / "vllm_rollout"
        / "vllm_rollout_spmd.py",
        *(spec.path for spec in runs),
        *(storage_dir / "profiles" / str(row["source_profile"]) for row in profile_rows),
        *(path for path in output_dir.iterdir() if path.is_file()),
    }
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
    parser.add_argument(
        "--phase1-dir", type=Path, default=Path("outputs/grpo-aws/results/proposal-metrics")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/grpo-aws/results/phase3-controlled")
    )
    parser.add_argument("--bootstrap-trials", type=int, default=10_000)
    parser.add_argument("--active-memory-mib", type=float, default=1000.0)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    storage_dir = args.storage_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = discover_runs(storage_dir / "logs")

    step_rows: list[dict[str, object]] = []
    worker_rows: list[dict[str, object]] = []
    request_rows: list[dict[str, object]] = []
    for spec in runs:
        steps, workers, requests = read_run(spec)
        step_rows.extend(steps)
        worker_rows.extend(workers)
        request_rows.extend(requests)
    validate_cross_run_identity(step_rows)

    expected_steps = len(runs) * (STEPS - WARMUP_STEPS) * len(POLICIES)
    if len(step_rows) != expected_steps:
        raise ValueError(f"Expected {expected_steps} policy-step rows, found {len(step_rows)}")
    expected_worker_rows = sum(
        (STEPS - WARMUP_STEPS) * len(POLICIES) * spec.gpus for spec in runs
    )
    if len(worker_rows) != expected_worker_rows:
        raise ValueError(f"Expected {expected_worker_rows} worker rows, found {len(worker_rows)}")
    if len(request_rows) != len(runs) * (STEPS - WARMUP_STEPS) * REQUESTS_PER_STEP:
        raise ValueError("Unexpected canonical request-row count")

    workload_rows = summarize_workloads(request_rows)
    policy_summary = summarize_policies(step_rows)
    policy_effects = paired_policy_effects(step_rows, args.bootstrap_trials)
    scaling_effects = worker_scaling_effects(step_rows, args.bootstrap_trials)
    profile_rows = [
        profile_for_run(spec, storage_dir / "profiles", args.active_memory_mib) for spec in runs
    ]

    write_rows(output_dir / "policy-step-metrics.csv", step_rows)
    write_rows(output_dir / "worker-step-metrics.csv", worker_rows)
    write_rows(output_dir / "request-lengths.csv", request_rows)
    write_rows(output_dir / "workload-summary.csv", workload_rows)
    write_rows(output_dir / "policy-summary.csv", policy_summary)
    write_rows(output_dir / "paired-policy-effects.csv", policy_effects)
    write_rows(output_dir / "worker-scaling-effects.csv", scaling_effects)
    write_rows(output_dir / "gpu-profile-metrics.csv", profile_rows)
    write_rows(
        output_dir / "section6-audit.csv",
        update_section6_audit(args.phase1_dir.resolve() / "section6-audit.csv"),
    )
    write_decision(output_dir / "decision.md", workload_rows, policy_effects, scaling_effects)
    write_readme(output_dir, runs, len(step_rows))
    write_manifest(
        repo_root,
        storage_dir,
        args.phase1_dir.resolve(),
        output_dir,
        runs,
        profile_rows,
    )


if __name__ == "__main__":
    main()
