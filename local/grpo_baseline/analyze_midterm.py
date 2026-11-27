#!/usr/bin/env python3
"""Summarize veRL console logs and fixed-policy rollout traces.

The log mode discards steps 1--5 as warmup by default and writes one CSV row
per run. The trace mode tokenizes the saved JSONL rollouts and reports both the
length distribution and a two-worker, token-load scheduling proxy. The proxy
does not predict wall-clock speedup; it only quantifies load-balance headroom.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import statistics
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

if __package__:
    from .rollout_scheduling import ResponseLengthHistory, assign_by_cost
else:
    from rollout_scheduling import ResponseLengthHistory, assign_by_cost

ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
STEP_RE = re.compile(r"step:(\d+)\s+-")
METRIC_RE = re.compile(
    r"([A-Za-z0-9_./@-]+):"
    r"(-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
)

METRICS = {
    "timing_s/gen": "gen_s",
    "timing_s/step": "step_s",
    "perf/throughput": "throughput_tokens_s_gpu",
    "timing_per_token_ms/gen": "gen_ms_per_token",
    "response_length/mean": "response_tokens",
    "response_length/clip_ratio": "clip_ratio",
    "critic/score/mean": "reward",
    "perf/max_memory_allocated_gb": "max_memory_allocated_gb",
}


def mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else math.nan


def stdev(values: list[float]) -> float:
    return statistics.stdev(values) if len(values) > 1 else 0.0


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return math.nan
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def parse_log(path: Path) -> dict[int, dict[str, float]]:
    steps: dict[int, dict[str, float]] = {}
    with path.open(errors="replace") as stream:
        for raw_line in stream:
            line = ANSI_RE.sub("", raw_line)
            step_match = STEP_RE.search(line)
            if not step_match:
                continue
            metrics = {name: float(value) for name, value in METRIC_RE.findall(line)}
            if metrics:
                steps[int(step_match.group(1))] = metrics
    return steps


def summarize_log(label: str, path: Path, warmup_steps: int) -> dict[str, object]:
    steps = parse_log(path)
    measured = [
        metrics
        for step, metrics in sorted(steps.items())
        if step > warmup_steps and "timing_s/step" in metrics
    ]
    row: dict[str, object] = {
        "run": label,
        "source_log": path.name,
        "last_step": max(steps, default=0),
        "measured_steps": len(measured),
        "status": "complete" if max(steps, default=0) >= 25 else "incomplete",
    }
    for metric, short_name in METRICS.items():
        values = [record[metric] for record in measured if metric in record]
        row[f"{short_name}_mean"] = mean(values)
        row[f"{short_name}_sd"] = stdev(values)
    validation = [
        metrics["val-core/openai/gsm8k/reward/mean@1"]
        for _, metrics in sorted(steps.items())
        if "val-core/openai/gsm8k/reward/mean@1" in metrics
    ]
    row["validation_initial"] = validation[0] if validation else math.nan
    row["validation_final"] = validation[-1] if validation else math.nan
    return row


def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parse_labelled_paths(values: Iterable[str]) -> list[tuple[str, Path]]:
    parsed = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected LABEL=PATH, got {value!r}")
        label, raw_path = value.split("=", 1)
        parsed.append((label, Path(raw_path)))
    return parsed


def assign_contiguous(costs: list[int], workers: int) -> list[int]:
    loads = [0] * workers
    for index, cost in enumerate(costs):
        worker = min(index * workers // len(costs), workers - 1)
        loads[worker] += cost
    return loads


def assign_round_robin(costs: list[int], workers: int) -> list[int]:
    loads = [0] * workers
    for index, cost in enumerate(costs):
        loads[index % workers] += cost
    return loads


def assign_lpt(costs: list[int], workers: int) -> list[int]:
    loads = [0] * workers
    for cost in sorted(costs, reverse=True):
        worker = min(range(workers), key=loads.__getitem__)
        loads[worker] += cost
    return loads


def assign_estimated_costs(costs: list[int], estimates: Sequence[float], workers: int) -> list[int]:
    return [sum(costs[index] for index in partition) for partition in assign_by_cost(estimates, workers)]


def load_stats(loads: list[int]) -> tuple[float, float]:
    makespan = max(loads)
    ideal = sum(loads) / len(loads)
    overhead = makespan / ideal - 1 if ideal else 0.0
    return makespan, overhead


def trace_mode(args: argparse.Namespace) -> None:
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise SystemExit("trace mode requires transformers") from error

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    records_by_step: dict[int, list[dict[str, object]]] = defaultdict(list)
    for path in sorted(Path(args.trace_dir).glob("*.jsonl"), key=lambda p: int(p.stem)):
        with path.open() as stream:
            for line in stream:
                record = json.loads(line)
                record["prompt_tokens"] = len(
                    tokenizer.encode(record["input"], add_special_tokens=False)
                )
                record["response_tokens"] = len(
                    tokenizer.encode(record["output"], add_special_tokens=False)
                )
                records_by_step[int(record["step"])].append(record)

    steps = sorted(records_by_step)
    warmup = args.history_warmup_steps
    if warmup is not None and not 0 <= warmup < len(steps):
        raise SystemExit("--history-warmup-steps must leave at least one step for evaluation")
    records = [record for step in steps for record in records_by_step[step]]
    prompt_lengths = [int(record["prompt_tokens"]) for record in records]
    response_lengths = [int(record["response_tokens"]) for record in records]
    rewards = [float(record["score"]) for record in records]
    trace_row = {
        "steps": len(records_by_step),
        "trajectories": len(records),
        "prompt_tokens_mean": mean(prompt_lengths),
        "prompt_tokens_p50": percentile(prompt_lengths, 0.50),
        "prompt_tokens_p95": percentile(prompt_lengths, 0.95),
        "response_tokens_mean": mean(response_lengths),
        "response_tokens_sd": stdev(response_lengths),
        "response_tokens_cv": stdev(response_lengths) / mean(response_lengths),
        "response_tokens_p50": percentile(response_lengths, 0.50),
        "response_tokens_p90": percentile(response_lengths, 0.90),
        "response_tokens_p95": percentile(response_lengths, 0.95),
        "response_tokens_max": max(response_lengths),
        "response_cap_fraction": mean([length >= args.response_cap for length in response_lengths]),
        "reward_mean": mean(rewards),
    }
    write_rows(Path(args.summary_output), [trace_row])

    random_generator = random.Random(args.seed)
    policies: dict[str, list[tuple[float, float]]] = defaultdict(list)
    history = ResponseLengthHistory()
    for index, step in enumerate(steps):
        batch = records_by_step[step]
        costs = [int(record["response_tokens"]) for record in batch]
        prompts = [int(record["prompt_tokens"]) for record in batch]
        if warmup is not None and index < warmup:
            history.observe(prompts, costs)
            continue
        policies["equal-count contiguous"].append(load_stats(assign_contiguous(costs, args.workers)))
        policies["equal-count round-robin"].append(load_stats(assign_round_robin(costs, args.workers)))
        if warmup is None:
            policies["oracle LPT"].append(load_stats(assign_lpt(costs, args.workers)))
        else:
            estimates = [tokens + history.predict(tokens) for tokens in prompts]
            policies["prompt-length LPT"].append(load_stats(assign_estimated_costs(costs, prompts, args.workers)))
            policies["history LPT"].append(load_stats(assign_estimated_costs(costs, estimates, args.workers)))
            policies["oracle LPT (equal count)"].append(load_stats(assign_estimated_costs(costs, costs, args.workers)))
            history.observe(prompts, costs)
        random_trials = []
        for _ in range(args.random_trials):
            shuffled = costs.copy()
            random_generator.shuffle(shuffled)
            random_trials.append(load_stats(assign_contiguous(shuffled, args.workers)))
        policies["random equal-count"].append(
            (mean([value[0] for value in random_trials]), mean([value[1] for value in random_trials]))
        )

    schedule_rows = []
    for policy, values in policies.items():
        makespans = [value[0] for value in values]
        overheads = [value[1] for value in values]
        schedule_rows.append(
            {
                "policy": policy,
                "workers": args.workers,
                "steps": len(values),
                "mean_makespan_response_tokens": mean(makespans),
                "p95_makespan_response_tokens": percentile(makespans, 0.95),
                "mean_overhead_vs_ideal": mean(overheads),
            }
        )
    write_rows(Path(args.schedule_output), schedule_rows)


def parse_unit(value: str) -> float:
    return float(value.strip().split()[0])


def profile_mode(args: argparse.Namespace) -> None:
    rows = []
    for label, path in parse_labelled_paths(args.profiles):
        samples_by_gpu: dict[str, list[dict[str, float]]] = defaultdict(list)
        with path.open(newline="") as stream:
            for record in csv.DictReader(stream, skipinitialspace=True):
                sample = {
                    "utilization": parse_unit(record["utilization.gpu [%]"]),
                    "memory": parse_unit(record["memory.used [MiB]"]),
                    "power": parse_unit(record["power.draw [W]"]),
                }
                if sample["memory"] >= args.active_memory_mib:
                    samples_by_gpu[record["index"].strip()].append(sample)
        for gpu, samples in sorted(samples_by_gpu.items()):
            utilization = [sample["utilization"] for sample in samples]
            memory = [sample["memory"] for sample in samples]
            power = [sample["power"] for sample in samples]
            rows.append(
                {
                    "run": label,
                    "source_profile": path.name,
                    "gpu": gpu,
                    "active_samples": len(samples),
                    "gpu_utilization_mean_pct": mean(utilization),
                    "gpu_utilization_p50_pct": percentile(utilization, 0.50),
                    "gpu_utilization_p95_pct": percentile(utilization, 0.95),
                    "memory_used_mean_mib": mean(memory),
                    "memory_used_peak_mib": max(memory, default=math.nan),
                    "power_mean_w": mean(power),
                }
            )
    write_rows(Path(args.output), rows)


def log_mode(args: argparse.Namespace) -> None:
    rows = [
        summarize_log(label, path, args.warmup_steps)
        for label, path in parse_labelled_paths(args.logs)
    ]
    write_rows(Path(args.output), rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    logs = subparsers.add_parser("logs", help="summarize console logs")
    logs.add_argument("logs", nargs="+", metavar="LABEL=PATH")
    logs.add_argument("--warmup-steps", type=int, default=5)
    logs.add_argument("--output", required=True)
    logs.set_defaults(function=log_mode)

    trace = subparsers.add_parser("trace", help="summarize rollout JSONL files")
    trace.add_argument("--trace-dir", required=True)
    trace.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    trace.add_argument("--response-cap", type=int, default=512)
    trace.add_argument("--workers", type=int, default=2)
    trace.add_argument("--random-trials", type=int, default=1000)
    trace.add_argument("--seed", type=int, default=0)
    trace.add_argument(
        "--history-warmup-steps",
        type=int,
        help="compare prompt and history estimates using only earlier steps, after this many warmup steps",
    )
    trace.add_argument("--summary-output", required=True)
    trace.add_argument("--schedule-output", required=True)
    trace.set_defaults(function=trace_mode)

    profiles = subparsers.add_parser("profiles", help="summarize nvidia-smi CSV traces")
    profiles.add_argument("profiles", nargs="+", metavar="LABEL=PATH")
    profiles.add_argument("--active-memory-mib", type=float, default=1000.0)
    profiles.add_argument("--output", required=True)
    profiles.set_defaults(function=profile_mode)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
