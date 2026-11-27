"""Summarize complete, matched-seed scheduler runs from their console logs."""

import argparse
import json
from collections.abc import Iterator
from pathlib import Path

from analyze_midterm import ANSI_RE, mean, parse_log, percentile, write_rows

RECORD_PREFIX = "rollout_benchmark "


def read_benchmark_records(path: Path) -> Iterator[dict]:
    with path.open(errors="replace") as stream:
        for raw_line in stream:
            line = ANSI_RE.sub("", raw_line)
            _, delimiter, payload = line.partition(RECORD_PREFIX)
            if delimiter:
                record, _ = json.JSONDecoder().raw_decode(payload)
                yield record


def read_run(path: Path, steps: int, warmup: int) -> tuple[str, int, list[dict]]:
    benchmark = {}
    for record in read_benchmark_records(path):
        if record["step"] in benchmark:
            raise ValueError(f"{path}: repeated benchmark step {record['step']}")
        benchmark[record["step"]] = record

    metrics = parse_log(path)
    expected = set(range(1, steps + 1))
    measured = [benchmark[step] for step in sorted(benchmark) if step > warmup]
    if set(benchmark) != expected or not expected <= metrics.keys():
        raise ValueError(f"{path}: expected {steps} complete training and benchmark records")
    identifiers = {(record["policy"], record["seed"]) for record in benchmark.values()}
    if len(identifiers) != 1:
        raise ValueError(f"{path}: mixed policies or seeds")
    policy, seed = identifiers.pop()
    rows = []
    for record in measured:
        step = record["step"]
        timing = metrics[step]
        tokens = record["worker_response_tokens"]
        finish = record["worker_finish_s"]
        workers = len(tokens)
        per_worker = len(record["assignment"][0])
        round_robin = [list(range(worker, workers * per_worker, workers)) for worker in range(workers)]
        rows.append(
            {
                "policy": policy,
                "seed": seed,
                "step": step,
                "prompt_sha256": record["prompt_sha256"],
                "response_sha256": record["response_sha256"],
                "matches_round_robin": record["assignment"] == round_robin,
                "generation_s": timing["timing_s/gen"],
                "step_s": timing["timing_s/step"],
                "processed_tokens_s": timing["perf/throughput"] * workers,
                "rollout_tokens_s": sum(tokens) / timing["timing_s/gen"],
                "response_tokens": sum(tokens),
                "max_worker_response_tokens": max(tokens),
                "max_worker_generation_s": max(record["worker_generation_s"]),
                "worker_finish_gap_s": max(finish) - min(finish),
                "schedule_ms": 1000 * record["schedule_s"],
                "reward": timing["critic/score/mean"],
                "response_cap_fraction": timing["response_length/clip_ratio"],
                **{f"worker_{index}_response_tokens": value for index, value in enumerate(tokens)},
                **{f"worker_{index}_finish_s": value for index, value in enumerate(finish)},
            }
        )
    return policy, seed, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.warmup_steps < args.steps:
        parser.error("Warmup must leave at least one measured step")

    runs = {}
    for path in args.logs:
        policy, seed, rows = read_run(path, args.steps, args.warmup_steps)
        key = (policy, seed)
        if key in runs:
            parser.error(f"Duplicate run for {policy} seed {seed}")
        runs[key] = rows

    summary = []
    for (policy, seed), rows in runs.items():
        baseline = runs.get(("static", seed))
        if baseline is None:
            parser.error(f"Missing static run for seed {seed}")
        pairs = list(zip(rows, baseline, strict=True))
        if any(row["prompt_sha256"] != ref["prompt_sha256"] for row, ref in pairs):
            parser.error(f"Prompt batches differ between static and {policy} at seed {seed}")
        row = {
            "policy": policy,
            "seed": seed,
            "measured_steps": len(rows),
            "matching_response_steps_vs_static": sum(r["response_sha256"] == b["response_sha256"] for r, b in pairs),
            "matching_round_robin_steps": sum(r["matches_round_robin"] for r in rows),
        }
        fields = (
            "generation_s",
            "step_s",
            "processed_tokens_s",
            "rollout_tokens_s",
            "response_tokens",
            "max_worker_response_tokens",
            "max_worker_generation_s",
            "worker_finish_gap_s",
            "schedule_ms",
            "reward",
            "response_cap_fraction",
        )
        row.update({f"{field}_mean": mean([r[field] for r in rows]) for field in fields})
        row["response_tokens_change_pct_vs_static"] = 100 * (
            row["response_tokens_mean"] / mean([r["response_tokens"] for r in baseline]) - 1
        )
        row["mean_abs_batch_response_token_change_pct"] = mean(
            [100 * abs(r["response_tokens"] / b["response_tokens"] - 1) for r, b in pairs]
        )
        for field in ("generation_s", "step_s"):
            row[f"{field}_p95"] = percentile([r[field] for r in rows], 0.95)
            baseline_mean = mean([r[field] for r in baseline])
            row[f"{field}_change_pct_vs_static"] = 100 * (row[f"{field}_mean"] / baseline_mean - 1)
        summary.append(row)

    write_rows(args.output_dir / "scheduler-summary.csv", summary)
    write_rows(args.output_dir / "scheduler-steps.csv", [row for rows in runs.values() for row in rows])


if __name__ == "__main__":
    main()
