#!/usr/bin/env python3
"""Validate and summarize the request-level asynchronous routing experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from analyze_midterm import mean, parse_log, write_rows
from analyze_phase3_experiments import (
    RunSpec as ProfileRunSpec,
)
from analyze_phase3_experiments import (
    bootstrap_ci,
    mean_finite,
    profile_for_run,
    safe_ratio,
)
from audit_scheduler_metrics import distribution, population_cv

POLICIES = ("least_requests", "predicted_work")
SEEDS = (0, 1)
STEPS = 8
WARMUP_STEPS = 2
SERVERS = 4
REQUESTS = 24
CONTROLLED_BUDGETS = {32, 256, 512}
PROFILE_TIMESTAMP = "%Y/%m/%d %H:%M:%S.%f"
MIN_GO_IMPROVEMENT_PCT = 0.5
RUN_PATTERN = re.compile(
    r"async-routing-(?P<policy>least_requests|predicted_work)-v1-triton-"
    r"g4-high-b8-n3-seed(?P<seed>[01])-steps8\.log"
)
REQUEST_ID_PATTERN = re.compile(r"train:(?P<step>[1-9][0-9]*):(?P<request>[0-9]+):[0-9]+")
TRACE_MARKER = "async_rollout_benchmark "
PAIR_METRICS = {
    "generation_s": "lower",
    "step_s": "lower",
    "rollout_tokens_s": "higher",
    "rollout_trajectories_s": "higher",
    "max_server_response_tokens": "lower",
    "max_server_finish_s": "lower",
    "server_response_tokens_cv": "lower",
    "server_request_count_cv": "descriptive",
    "server_predicted_seconds_cv": "lower",
    "server_finish_gap_s": "lower",
    "routing_ms": "lower",
}


@dataclass(frozen=True)
class AsyncRun:
    path: Path
    policy: str
    seed: int

    @property
    def key(self) -> tuple[str, int]:
        return self.policy, self.seed


def discover_runs(log_dir: Path) -> list[AsyncRun]:
    runs: dict[tuple[str, int], AsyncRun] = {}
    for path in sorted(log_dir.glob("async-routing-*-steps8.log")):
        match = RUN_PATTERN.fullmatch(path.name)
        if match is None:
            continue
        run = AsyncRun(path, match.group("policy"), int(match.group("seed")))
        if run.key in runs:
            raise ValueError(f"Duplicate async routing run for {run.key}: {path}")
        runs[run.key] = run
    expected = {(policy, seed) for policy in POLICIES for seed in SEEDS}
    if set(runs) != expected:
        raise ValueError(
            f"Async routing matrix is incomplete; missing={sorted(expected - set(runs))}, "
            f"extra={sorted(set(runs) - expected)}"
        )
    return [runs[key] for key in sorted(runs)]


def read_traces(path: Path) -> dict[int, dict]:
    decoder = json.JSONDecoder()
    traces: dict[int, dict] = {}
    with path.open(errors="replace") as stream:
        for line_number, line in enumerate(stream, 1):
            if TRACE_MARKER not in line:
                continue
            payload = line.split(TRACE_MARKER, 1)[1]
            try:
                trace, _ = decoder.raw_decode(payload)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: malformed async trace") from error
            step = int(trace["step"])
            if step in traces:
                raise ValueError(f"{path}: duplicate async trace for step {step}")
            traces[step] = trace
    return traces


def validate_request_ids(request_ids: list[str], step: int, path: Path) -> None:
    if len(set(request_ids)) != REQUESTS:
        raise ValueError(f"{path}: step {step} does not have {REQUESTS} unique request IDs")
    for expected_request, request_id in enumerate(request_ids):
        match = REQUEST_ID_PATTERN.fullmatch(request_id)
        if match is None:
            raise ValueError(f"{path}: malformed request ID {request_id!r}")
        if int(match.group("step")) != step or int(match.group("request")) != expected_request:
            raise ValueError(f"{path}: request IDs are not in canonical order at step {step}")


def validate_trace(
    trace: dict,
    run: AsyncRun,
    step: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    if trace.get("policy") != run.policy or int(trace.get("step", -1)) != step:
        raise ValueError(f"{run.path}: trace policy/step mismatch at step {step}")
    if bool(trace.get("validate")):
        raise ValueError(f"{run.path}: validation trace found in training benchmark")
    if int(trace.get("request_count", -1)) != REQUESTS:
        raise ValueError(f"{run.path}: expected {REQUESTS} logical requests at step {step}")

    request_ids = [str(value) for value in trace["request_ids"]]
    request_seeds = [int(value) for value in trace["request_seeds"]]
    budgets = [int(value) for value in trace["response_budgets"]]
    lengths = [int(value) for value in trace["response_lengths"]]
    validate_request_ids(request_ids, step, run.path)
    if any(len(values) != REQUESTS for values in (request_seeds, budgets, lengths)):
        raise ValueError(f"{run.path}: incomplete request metadata at step {step}")
    if len(set(request_seeds)) != REQUESTS:
        raise ValueError(f"{run.path}: duplicate request seeds at step {step}")
    if set(budgets) - CONTROLLED_BUDGETS or lengths != budgets:
        raise ValueError(f"{run.path}: controlled budgets were not realized exactly at step {step}")

    worker_traces = trace.get("worker_traces", [])
    if len(worker_traces) != 1:
        raise ValueError(f"{run.path}: Stage C requires one global agent-loop worker")
    worker_trace = worker_traces[0]
    if worker_trace.get("policy") != run.policy:
        raise ValueError(f"{run.path}: worker policy mismatch at step {step}")
    admission_order = [int(value) for value in worker_trace["admission_order"]]
    if sorted(admission_order) != list(range(REQUESTS)):
        raise ValueError(f"{run.path}: admission order is not a request permutation")

    records = worker_trace.get("records", [])
    if len(records) != REQUESTS:
        raise ValueError(f"{run.path}: expected {REQUESTS} routing records at step {step}")
    by_request: dict[int, dict] = {}
    by_server: dict[int, list[dict]] = defaultdict(list)
    for record in records:
        request = int(record["request_index"])
        server = int(record["server_index"])
        if request in by_request or not 0 <= request < REQUESTS:
            raise ValueError(f"{run.path}: duplicate/out-of-range request record at step {step}")
        if not 0 <= server < SERVERS:
            raise ValueError(f"{run.path}: out-of-range server at step {step}")
        if (
            str(record["request_id"]) != request_ids[request]
            or int(record["request_seed"]) != request_seeds[request]
            or int(record["response_budget"]) != budgets[request]
            or int(record["response_tokens"]) != lengths[request]
        ):
            raise ValueError(f"{run.path}: routing record disagrees with batch metadata")
        if not bool(record["success"]):
            raise ValueError(f"{run.path}: failed logical request at step {step}")
        for field in (
            "base_seconds",
            "predicted_seconds",
            "elapsed_seconds",
            "finish_offset_s",
            "route_overhead_s",
        ):
            value = float(record[field])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{run.path}: invalid {field} at step {step}")
        by_request[request] = record
        by_server[server].append(record)
    if set(by_request) != set(range(REQUESTS)) or set(by_server) != set(range(SERVERS)):
        raise ValueError(f"{run.path}: incomplete request/server coverage at step {step}")

    server_state = worker_trace.get("server_state", [])
    if len(server_state) != SERVERS:
        raise ValueError(f"{run.path}: incomplete final server state at step {step}")
    for expected_server, state in enumerate(server_state):
        if int(state["server_index"]) != expected_server:
            raise ValueError(f"{run.path}: server state is not canonical")
        if int(state["active_requests"]) != 0 or abs(float(state["outstanding_seconds"])) > 1e-9:
            raise ValueError(f"{run.path}: leaked async pressure at step {step}")

    server_rows: list[dict[str, object]] = []
    for server in range(SERVERS):
        selected = by_server[server]
        server_rows.append(
            {
                "policy": run.policy,
                "seed": run.seed,
                "step": step,
                "server": server,
                "requests": len(selected),
                "prompt_tokens": sum(int(record["prompt_tokens"]) for record in selected),
                "response_tokens": sum(int(record["response_tokens"]) for record in selected),
                "predicted_s": sum(float(record["predicted_seconds"]) for record in selected),
                "mean_request_s": mean([float(record["elapsed_seconds"]) for record in selected]),
                "max_request_s": max(float(record["elapsed_seconds"]) for record in selected),
                "finish_s": max(float(record["finish_offset_s"]) for record in selected),
                "route_overhead_s": sum(float(record["route_overhead_s"]) for record in selected),
                "final_calibration": float(server_state[server]["calibration"]),
                "final_total_assigned": int(server_state[server]["total_assigned"]),
                "prompt_sha256": str(trace["prompt_sha256"]),
                "source_log": run.path.name,
            }
        )
    request_counts = [int(row["requests"]) for row in server_rows]
    if run.policy == "least_requests" and request_counts != [REQUESTS // SERVERS] * SERVERS:
        raise ValueError(f"{run.path}: least-request routing did not preserve equal counts")

    prompt_tokens = [int(by_request[index]["prompt_tokens"]) for index in range(REQUESTS)]
    trace_metadata: dict[str, object] = {
        "policy": run.policy,
        "seed": run.seed,
        "step": step,
        "request_count": REQUESTS,
        "prompt_sha256": str(trace["prompt_sha256"]),
        "response_sha256": str(trace["response_sha256"]),
        "request_ids": request_ids,
        "request_seeds": request_seeds,
        "response_budgets": budgets,
        "response_lengths": lengths,
        "prompt_tokens": prompt_tokens,
    }
    return trace_metadata, server_rows


def read_run(
    run: AsyncRun,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[int, dict[str, object]]]:
    traces = read_traces(run.path)
    metrics = parse_log(run.path)
    expected_steps = set(range(1, STEPS + 1))
    if set(traces) != expected_steps or not expected_steps <= set(metrics):
        raise ValueError(f"{run.path}: expected {STEPS} complete traces and metric lines")

    step_rows: list[dict[str, object]] = []
    server_rows: list[dict[str, object]] = []
    metadata: dict[int, dict[str, object]] = {}
    for step in range(1, STEPS + 1):
        trace_metadata, trace_servers = validate_trace(traces[step], run, step)
        metadata[step] = trace_metadata
        required = ("timing_s/gen", "timing_s/step", "perf/throughput")
        if any(field not in metrics[step] for field in required):
            raise ValueError(f"{run.path}: missing trainer metrics at step {step}")
        if step <= WARMUP_STEPS:
            continue

        response_tokens = sum(int(value) for value in trace_metadata["response_lengths"])
        generation_s = float(metrics[step]["timing_s/gen"])
        loads = [int(row["response_tokens"]) for row in trace_servers]
        counts = [int(row["requests"]) for row in trace_servers]
        predicted = [float(row["predicted_s"]) for row in trace_servers]
        finishes = [float(row["finish_s"]) for row in trace_servers]
        routing_s = sum(float(row["route_overhead_s"]) for row in trace_servers)
        step_rows.append(
            {
                "policy": run.policy,
                "seed": run.seed,
                "step": step,
                "generation_s": generation_s,
                "step_s": float(metrics[step]["timing_s/step"]),
                "trainer_throughput_tokens_s_gpu": float(metrics[step]["perf/throughput"]),
                "response_tokens": response_tokens,
                "rollout_tokens_s": response_tokens / generation_s,
                "rollout_trajectories_s": REQUESTS / generation_s,
                "max_server_response_tokens": max(loads),
                "max_server_finish_s": max(finishes),
                "server_response_tokens_cv": population_cv(loads),
                "server_request_count_cv": population_cv(counts),
                "server_predicted_seconds_cv": population_cv(predicted),
                "server_finish_gap_s": max(finishes) - min(finishes),
                "routing_ms": routing_s * 1000,
                "prompt_sha256": trace_metadata["prompt_sha256"],
                "response_sha256": trace_metadata["response_sha256"],
                "source_log": run.path.name,
            }
        )
        server_rows.extend(trace_servers)
    return step_rows, server_rows, metadata


def validate_pairs(metadata: dict[tuple[str, int], dict[int, dict[str, object]]]) -> None:
    identity_fields = (
        "prompt_sha256",
        "request_ids",
        "request_seeds",
        "response_budgets",
        "response_lengths",
        "prompt_tokens",
    )
    for seed in SEEDS:
        baseline = metadata[("least_requests", seed)]
        candidate = metadata[("predicted_work", seed)]
        for step in range(1, STEPS + 1):
            for field in identity_fields:
                if baseline[step][field] != candidate[step][field]:
                    raise ValueError(f"Paired workload mismatch for seed={seed}, step={step}, {field=}")
    for step in range(1, STEPS + 1):
        seed_zero = metadata[("least_requests", 0)][step]
        seed_one = metadata[("least_requests", 1)][step]
        for field in ("prompt_sha256", "request_ids", "response_budgets", "prompt_tokens"):
            if seed_zero[field] != seed_one[field]:
                raise ValueError(f"Cross-seed workload mismatch for step={step}, {field=}")


def paired_effects(
    step_rows: list[dict[str, object]],
    bootstrap_trials: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    indexed = {(str(row["policy"]), int(row["seed"]), int(row["step"])): row for row in step_rows}
    aggregate_rows: list[dict[str, object]] = []
    pair_rows: list[dict[str, object]] = []
    keys = [(seed, step) for seed in SEEDS for step in range(WARMUP_STEPS + 1, STEPS + 1)]
    for seed, step in keys:
        baseline = indexed[("least_requests", seed, step)]
        candidate = indexed[("predicted_work", seed, step)]
        row: dict[str, object] = {
            "seed": seed,
            "step": step,
            "prompt_sha256": baseline["prompt_sha256"],
            "response_content_matches": baseline["response_sha256"] == candidate["response_sha256"],
        }
        for metric in PAIR_METRICS:
            baseline_value = float(baseline[metric])
            candidate_value = float(candidate[metric])
            row[f"{metric}_least_requests"] = baseline_value
            row[f"{metric}_predicted_work"] = candidate_value
            row[f"{metric}_delta"] = candidate_value - baseline_value
            row[f"{metric}_delta_pct"] = safe_ratio(100 * (candidate_value - baseline_value), baseline_value)
        pair_rows.append(row)

    for metric, direction in PAIR_METRICS.items():
        pairs = [
            (
                seed,
                float(indexed[("predicted_work", seed, step)][metric]),
                float(indexed[("least_requests", seed, step)][metric]),
            )
            for seed, step in keys
        ]
        deltas_by_seed: dict[int, list[float]] = defaultdict(list)
        for seed, candidate, baseline in pairs:
            deltas_by_seed[seed].append(candidate - baseline)
        ci_low, ci_high = bootstrap_ci(
            deltas_by_seed,
            f"async-routing:{metric}",
            bootstrap_trials,
        )
        for scope, seed, selected in [
            ("aggregate", "all", pairs),
            *[("seed", value, [pair for pair in pairs if pair[0] == value]) for value in SEEDS],
        ]:
            deltas = [candidate - baseline for _, candidate, baseline in selected]
            relatives = [safe_ratio(100 * (candidate - baseline), baseline) for _, candidate, baseline in selected]
            result: dict[str, object] = {
                "scope": scope,
                "seed": seed,
                "candidate": "predicted_work",
                "baseline": "least_requests",
                "metric": metric,
                "better_direction": direction,
                "matched_steps": len(selected),
                "candidate_mean": mean([candidate for _, candidate, _ in selected]),
                "baseline_mean": mean([baseline for _, _, baseline in selected]),
                "mean_delta_candidate_minus_baseline": mean(deltas),
                "mean_paired_delta_pct": mean_finite(relatives),
                "candidate_better_fraction": (
                    mean([delta < 0 if direction == "lower" else delta > 0 for delta in deltas])
                    if direction in {"lower", "higher"}
                    else math.nan
                ),
            }
            if scope == "aggregate":
                result["descriptive_hierarchical_bootstrap_ci95_low"] = ci_low
                result["descriptive_hierarchical_bootstrap_ci95_high"] = ci_high
            aggregate_rows.append(result)
    return aggregate_rows, pair_rows


def policy_summary(step_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for policy in POLICIES:
        selected = [row for row in step_rows if row["policy"] == policy]
        for metric in PAIR_METRICS:
            rows.append(
                {
                    "policy": policy,
                    "metric": metric,
                    "seeds": len({int(row["seed"]) for row in selected}),
                    "measured_steps": len(selected),
                    **distribution([float(row[metric]) for row in selected]),
                }
            )
    return rows


def profile_path(run: AsyncRun, profile_dir: Path) -> Path:
    matches = sorted(profile_dir.glob(f"*{run.path.stem}-interactive-gpu.csv"))
    if len(matches) != 1:
        raise ValueError(f"Expected one GPU profile for {run.path.name}, found {matches}")
    return matches[0]


def profile_start(path: Path) -> datetime:
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream, skipinitialspace=True)
        first = next(rows, None)
    if first is None:
        raise ValueError(f"Empty GPU profile: {path}")
    return datetime.strptime(first["timestamp"].strip(), PROFILE_TIMESTAMP)


def gpu_profiles(runs: list[AsyncRun], profile_dir: Path) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    starts: dict[tuple[str, int], datetime] = {}
    for run in runs:
        path = profile_path(run, profile_dir)
        starts[run.key] = profile_start(path)
        row = profile_for_run(
            ProfileRunSpec(run.path, SERVERS, "controlled_high", run.seed),
            profile_dir,
            1024,
        )
        row["policy"] = run.policy
        row["start_timestamp"] = starts[run.key].isoformat()
        output.append(row)
    if not starts[("least_requests", 0)] < starts[("predicted_work", 0)]:
        raise ValueError("Seed 0 did not launch least_requests before predicted_work")
    if not starts[("predicted_work", 1)] < starts[("least_requests", 1)]:
        raise ValueError("Seed 1 did not reverse policy launch order")
    return output


def update_section6(source: Path) -> list[dict[str, object]]:
    with source.open(newline="") as stream:
        rows: list[dict[str, object]] = list(csv.DictReader(stream))
    for row in rows:
        requirement = row["requirement"]
        if requirement == "token-based dynamic batching":
            row.update(
                status="partial",
                evidence=(
                    "live request-level predicted-outstanding-time admission into four continuously "
                    "batching async vLLM servers"
                ),
                limitation="no explicit global token-budget batch constructor or KV-cache pressure signal",
            )
        elif requirement == "asynchronous veRL rollout":
            row.update(
                status="complete",
                evidence="live four-server veRL async rollout with least-request and pressure-aware routing",
                limitation="single node, one model size, and one controlled workload",
            )
        elif requirement == "workload prediction and scheduling policy":
            row["evidence"] += "; live feedback-calibrated async predicted-work routing"
            row["limitation"] = "two independent live seeds; async evaluation uses controlled high variance"
        elif requirement == "rollout-to-training GPU ratio and sync versus async":
            row.update(
                status="partial",
                evidence="both synchronous and asynchronous four-GPU prototypes measured",
                limitation="not a request-identical direct sync-versus-async speed comparison",
            )
    return rows


def find_effect(effects: list[dict[str, object]], metric: str) -> dict[str, object]:
    return next(row for row in effects if row["scope"] == "aggregate" and row["metric"] == metric)


def write_decision(path: Path, effects: list[dict[str, object]]) -> None:
    generation = find_effect(effects, "generation_s")
    generation_by_seed = {
        int(row["seed"]): row for row in effects if row["scope"] == "seed" and row["metric"] == "generation_s"
    }
    step = find_effect(effects, "step_s")
    throughput = find_effect(effects, "rollout_tokens_s")
    load = find_effect(effects, "server_response_tokens_cv")
    finish = find_effect(effects, "server_finish_gap_s")
    max_finish = find_effect(effects, "max_server_finish_s")
    routing = find_effect(effects, "routing_ms")
    generation_pct = float(generation["mean_paired_delta_pct"])
    faster_fraction = float(generation["candidate_better_fraction"])
    go = generation_pct <= -MIN_GO_IMPROVEMENT_PCT and faster_fraction >= 0.5
    verdict = "GO" if go else "NO-GO as the default policy"
    lines = [
        "# Asynchronous routing Stage C decision",
        "",
        f"**{verdict}.**",
        "",
        (
            "The decision gate requires at least 0.5% mean paired generation improvement and predicted-work "
            "to win at least half of the 12 post-warmup pairs. Intervals are descriptive because only two "
            "independent seeds are available."
        ),
        "",
        f"- Generation latency: {float(generation['mean_delta_candidate_minus_baseline']):+.3f} s "
        f"({generation_pct:+.2f}%)",
        f"- Descriptive 95% hierarchical bootstrap interval: "
        f"[{float(generation['descriptive_hierarchical_bootstrap_ci95_low']):+.3f}, "
        f"{float(generation['descriptive_hierarchical_bootstrap_ci95_high']):+.3f}] s",
        f"- Predicted-work faster fraction: {100 * faster_fraction:.1f}%",
        f"- Seed 0 (least-request launched first): "
        f"{float(generation_by_seed[0]['mean_paired_delta_pct']):+.2f}%, "
        f"{100 * float(generation_by_seed[0]['candidate_better_fraction']):.1f}% predicted-work wins",
        f"- Seed 1 (predicted-work launched first): "
        f"{float(generation_by_seed[1]['mean_paired_delta_pct']):+.2f}%, "
        f"{100 * float(generation_by_seed[1]['candidate_better_fraction']):.1f}% predicted-work wins",
        f"- Full-step latency: {float(step['mean_paired_delta_pct']):+.2f}%",
        f"- Rollout token throughput: {float(throughput['mean_paired_delta_pct']):+.2f}%",
        f"- Server response-token CV: {float(load['mean_delta_candidate_minus_baseline']):+.3f}",
        f"- Server finish gap: {float(finish['mean_delta_candidate_minus_baseline']):+.3f} s",
        f"- Slowest server finish: {float(max_finish['mean_delta_candidate_minus_baseline']):+.3f} s",
        f"- Routing overhead: {float(routing['candidate_mean']):.3f} ms per 24-request batch",
        "",
        (
            "The first-launched policy won every post-warmup pair in its seed. This launch-position-aligned "
            "split is consistent with run-level drift; reversing order balances the aggregate but does not "
            "create more independent replicates."
        ),
        "",
        (
            "The comparison uses identical prompts, logical IDs, request seeds, response budgets, and realized "
            "lengths. Response token contents are not required to match because vLLM V1 sampling changes with "
            "request scheduling."
        ),
    ]
    path.write_text("\n".join(lines) + "\n")


def write_readme(path: Path, effects: list[dict[str, object]]) -> None:
    generation = find_effect(effects, "generation_s")
    load = find_effect(effects, "server_response_tokens_cv")
    path.write_text(
        """# Asynchronous request-routing evaluation

This directory is the fail-closed Stage C comparison of upstream-compatible
`least_requests` routing and feedback-calibrated `predicted_work` routing over
four asynchronous vLLM servers.

- Workload: 8 GSM8K prompts x 3 responses = 24 logical requests per step
- Controlled budgets: exact 32/256/512-token high-variance profile
- Runs: 2 policies x 2 independent seeds x 8 steps
- Warmup: steps 1--2; measured: steps 3--8 (12 paired observations)
- Launch order: least then predicted for seed 0; reversed for seed 1
- Correctness gate: prompt, ID, seed, budget, realized-length, canonical-order,
  request-count, success, and final-pressure identity checks

The analyzer reports trainer latency/throughput, rollout-specific throughput,
server token/request/predicted-work CV, finish gap, routing overhead, full-run
GPU profiles, descriptive hierarchical bootstrap intervals, and the updated
proposal Section 6 audit. Response hashes are retained but are not an identity
gate because vLLM V1 sampling is scheduling dependent.

Measured headline: predicted-work generation changed by """
        f"{float(generation['mean_paired_delta_pct']):+.2f}% and server token-load CV changed by "
        f"{float(load['mean_delta_candidate_minus_baseline']):+.3f}. The policy launched first won every "
        "post-warmup pair in its seed; see `decision.md` for the balanced aggregate and limitations.\n"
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
        raise ValueError(f"Async routing manifest inputs are missing: {missing}")
    lines = [f"{sha256(file)}  {file.relative_to(repo_root)}" for file in unique]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--storage-dir", type=Path, default=Path("outputs/grpo-aws"))
    parser.add_argument(
        "--phase3-dir",
        type=Path,
        default=Path("outputs/grpo-aws/results/phase3-controlled"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/grpo-aws/results/async-routing-stage-c"),
    )
    parser.add_argument("--bootstrap-trials", type=int, default=10_000)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    storage = (repo_root / args.storage_dir).resolve()
    phase3 = (repo_root / args.phase3_dir).resolve()
    output = (repo_root / args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)

    runs = discover_runs(storage / "logs")
    step_rows: list[dict[str, object]] = []
    server_rows: list[dict[str, object]] = []
    metadata: dict[tuple[str, int], dict[int, dict[str, object]]] = {}
    for run in runs:
        steps, servers, run_metadata = read_run(run)
        step_rows.extend(steps)
        server_rows.extend(servers)
        metadata[run.key] = run_metadata
    validate_pairs(metadata)
    if len(step_rows) != len(POLICIES) * len(SEEDS) * (STEPS - WARMUP_STEPS):
        raise ValueError(f"Unexpected async policy-step row count: {len(step_rows)}")
    if len(server_rows) != len(step_rows) * SERVERS:
        raise ValueError(f"Unexpected async server-step row count: {len(server_rows)}")

    effects, pair_rows = paired_effects(step_rows, args.bootstrap_trials)
    profiles = gpu_profiles(runs, storage / "profiles")
    write_rows(output / "policy-step-metrics.csv", step_rows)
    write_rows(output / "server-step-metrics.csv", server_rows)
    write_rows(output / "paired-step-effects.csv", pair_rows)
    write_rows(output / "paired-effects.csv", effects)
    write_rows(output / "policy-summary.csv", policy_summary(step_rows))
    write_rows(output / "gpu-profile-metrics.csv", profiles)
    write_rows(output / "section6-audit.csv", update_section6(phase3 / "section6-audit.csv"))
    write_decision(output / "decision.md", effects)
    write_readme(output / "README.md", effects)

    source_files = [
        repo_root / "local/grpo_baseline/HANDOFF.md",
        repo_root / "local/grpo_baseline/README.md",
        repo_root / "local/grpo_baseline/analyze_async_routing.py",
        repo_root / "local/grpo_baseline/analyze_midterm.py",
        repo_root / "local/grpo_baseline/analyze_phase3_experiments.py",
        repo_root / "local/grpo_baseline/async_routing.py",
        repo_root / "local/grpo_baseline/audit_scheduler_metrics.py",
        repo_root / "local/grpo_baseline/aws_env.sh",
        repo_root / "local/grpo_baseline/rollout_scheduling.py",
        repo_root / "local/grpo_baseline/run_aws_async_routing.sh",
        repo_root / "local/grpo_baseline/run_v100_grpo.sh",
        repo_root / "local/grpo_baseline/verl-v0.5-async-routing.patch",
        storage / "packages.txt",
        storage / "results/async-routing-stage-b/decision.md",
        storage / "results/async-routing-stage-b/artifact-manifest.sha256",
        phase3 / "section6-audit.csv",
    ]
    profile_files = [profile_path(run, storage / "profiles") for run in runs]
    rollout_files: list[Path] = []
    for run in runs:
        matches = sorted((storage / "rollouts").glob(f"*{run.path.stem}-interactive/train/*.jsonl"))
        if len(matches) != STEPS:
            raise ValueError(f"Expected {STEPS} rollout dumps for {run.path.name}, found {matches}")
        rollout_files.extend(matches)
    result_files = [file for file in output.iterdir() if file.name != "artifact-manifest.sha256"]
    write_manifest(
        repo_root,
        output / "artifact-manifest.sha256",
        source_files + [run.path for run in runs] + profile_files + rollout_files + result_files,
    )

    generation = find_effect(effects, "generation_s")
    print(
        "async-routing analysis complete: "
        f"generation_delta_pct={float(generation['mean_paired_delta_pct']):+.3f}, "
        f"faster_fraction={float(generation['candidate_better_fraction']):.3f}, "
        f"output={output}"
    )


if __name__ == "__main__":
    main()
