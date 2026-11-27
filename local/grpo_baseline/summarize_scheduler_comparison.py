"""Summarize rollout generation measured on matched batches within one run."""

import argparse
from collections import defaultdict
from itertools import permutations
from pathlib import Path

from analyze_midterm import mean, parse_log, percentile, write_rows
from summarize_scheduler import read_benchmark_records

POLICIES = ("round_robin", "history", "tail")
ORDERS = tuple(permutations(POLICIES))


def read_comparison(path: Path, steps: int, warmup: int) -> list[dict]:
    by_step = defaultdict(dict)
    for record in read_benchmark_records(path):
        step, policy = record["step"], record["policy"]
        if policy in by_step[step]:
            raise ValueError(f"{path}: duplicate {policy} measurement at step {step}")
        by_step[step][policy] = record

    expected_steps = set(range(1, steps + 1))
    if set(by_step) != expected_steps or not expected_steps <= parse_log(path).keys():
        raise ValueError(f"{path}: expected {steps} complete training steps")
    seeds = {record["seed"] for policies in by_step.values() for record in policies.values()}
    if len(seeds) != 1:
        raise ValueError(f"{path}: expected one rollout seed")
    seed = seeds.pop()

    rows = []
    for step, group in sorted(by_step.items()):
        order = ORDERS[(step - 1) % len(ORDERS)]
        if set(group) != set(POLICIES) or any(group[p]["order"] != i for i, p in enumerate(order, start=1)):
            raise ValueError(f"{path}: wrong policy sequence at step {step}")
        baseline = group["round_robin"]
        if any(record["prompt_sha256"] != baseline["prompt_sha256"] for record in group.values()):
            raise ValueError(f"{path}: mismatched prompts at step {step}")
        if step <= warmup:
            continue

        for policy, record in group.items():
            worker_tokens = record["worker_response_tokens"]
            finish = record["worker_finish_s"]
            generation_s = record["generation_s"]
            response_lengths = record.get("response_lengths")
            worker_longest = (
                [max(response_lengths[index] for index in chunk) for chunk in record["assignment"]]
                if response_lengths is not None
                else []
            )
            rows.append(
                {
                    "seed": seed,
                    "step": step,
                    "policy": policy,
                    "order": record["order"],
                    "prompt_sha256": record["prompt_sha256"],
                    "response_sha256": record["response_sha256"],
                    "generation_s": generation_s,
                    "generation_ms_vs_round_robin": 1000 * (generation_s - baseline["generation_s"]),
                    "generation_ms_vs_history": 1000 * (generation_s - group["history"]["generation_s"]),
                    "response_tokens": sum(worker_tokens),
                    "rollout_tokens_s": sum(worker_tokens) / generation_s,
                    "max_worker_response_tokens": max(worker_tokens),
                    "worker_finish_gap_s": max(finish) - min(finish),
                    "schedule_ms": 1000 * record["schedule_s"],
                    "matches_round_robin_assignment": record["assignment"] == baseline["assignment"],
                    "matches_history_assignment": record["assignment"] == group["history"]["assignment"],
                    "matches_round_robin_response": record["response_sha256"] == baseline["response_sha256"],
                    **{f"worker_{i}_response_tokens": total for i, total in enumerate(worker_tokens)},
                    **{f"worker_{i}_longest_response": length for i, length in enumerate(worker_longest)},
                    **{f"worker_{i}_generation_s": elapsed for i, elapsed in enumerate(record["worker_generation_s"])},
                }
            )
    return rows


def summarize(rows: list[dict]) -> list[dict]:
    runs = defaultdict(list)
    for row in rows:
        runs[(row["seed"], row["policy"])].append(row)
    fields = (
        "generation_s",
        "generation_ms_vs_round_robin",
        "generation_ms_vs_history",
        "response_tokens",
        "rollout_tokens_s",
        "max_worker_response_tokens",
        "worker_finish_gap_s",
        "schedule_ms",
    )
    summary = []
    for (seed, policy), batch in sorted(runs.items()):
        row = {"seed": seed, "policy": policy, "measured_steps": len(batch)}
        row.update({f"{key}_mean": mean([r[key] for r in batch]) for key in fields})
        row["generation_s_p95"] = percentile([r["generation_s"] for r in batch], 0.95)
        row["faster_than_round_robin_steps"] = sum(r["generation_ms_vs_round_robin"] < 0 for r in batch)
        for key in ("matches_round_robin_assignment", "matches_history_assignment", "matches_round_robin_response"):
            row[f"{key}_steps"] = sum(r[key] for r in batch)
        summary.append(row)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup-steps", type=int, default=6)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.warmup_steps < args.steps:
        parser.error("Warmup must leave at least one measured step")
    rows = [row for path in args.logs for row in read_comparison(path, args.steps, args.warmup_steps)]
    if len({(r["seed"], r["step"], r["policy"]) for r in rows}) != len(rows):
        parser.error("Pass only one comparison log per seed")
    write_rows(args.output_dir / "comparison-steps.csv", rows)
    write_rows(args.output_dir / "comparison-summary.csv", summarize(rows))


if __name__ == "__main__":
    main()
