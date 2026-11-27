#!/usr/bin/env python3
"""Measure oracle and causal rollout-scheduling headroom.

The completion-time replays in this script are counterfactual model estimates,
not measured generation times. Latency models are evaluated by leaving out one
complete live seed, and each seed's scheduling replay uses a model fitted only
on the other seed. Causal response-length predictors observe only earlier
rollout steps.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from analyze_midterm import mean, percentile, write_rows
from rollout_scheduling import assign_by_cost
from summarize_scheduler import read_benchmark_records

WORKERS = 4
REQUESTS_PER_BATCH = 24
LIVE_REQUESTS_PER_WORKER = REQUESTS_PER_BATCH // WORKERS
WARMUP_STEPS = 6
TOTAL_STEPS = 30
RESPONSE_CAP = 512
ORACLE_RANDOM_RESTARTS = 20

LATENCY_FEATURE_SETS = {
    "prompt_sum": ("prompt_tokens",),
    "response_sum": ("response_tokens",),
    "longest_response": ("longest_response",),
    "prompt_response_sum": ("prompt_tokens", "response_tokens"),
    "sum_and_longest": ("prompt_tokens", "response_tokens", "longest_response"),
    "sum_longest_cap": (
        "prompt_tokens",
        "response_tokens",
        "longest_response",
        "response_cap_requests",
    ),
}


def finite(values: list[float]) -> list[float]:
    return [value for value in values if math.isfinite(value)]


def population_cv(values: list[float]) -> float:
    values = finite(values)
    average = mean(values)
    if not values or average == 0:
        return math.nan
    return statistics.pstdev(values) / average


def correlation(left: list[float], right: list[float]) -> float:
    if len(left) < 2 or statistics.pstdev(left) == 0 or statistics.pstdev(right) == 0:
        return math.nan
    return float(np.corrcoef(left, right)[0, 1])


def rmse(actual: list[float], predicted: list[float]) -> float:
    return math.sqrt(mean([(estimate - target) ** 2 for target, estimate in zip(actual, predicted, strict=True)]))


def r_squared(actual: list[float], predicted: list[float]) -> float:
    average = mean(actual)
    denominator = sum((target - average) ** 2 for target in actual)
    if denominator == 0:
        return math.nan
    numerator = sum((target - estimate) ** 2 for target, estimate in zip(actual, predicted, strict=True))
    return 1 - numerator / denominator


@dataclass(frozen=True)
class LinearTimeModel:
    name: str
    features: tuple[str, ...]
    intercept: float
    coefficients: dict[str, float]

    def predict(self, values: dict[str, float]) -> float:
        prediction = self.intercept + sum(self.coefficients[feature] * values[feature] for feature in self.features)
        return max(0.0, prediction)


def fit_linear_model(name: str, features: tuple[str, ...], rows: list[dict[str, float]]) -> LinearTimeModel:
    matrix = np.array([[row[feature] for feature in features] for row in rows], dtype=float)
    target = np.array([row["worker_generation_s"] for row in rows], dtype=float)
    centers = matrix.mean(axis=0)
    scales = matrix.std(axis=0)
    scales[scales == 0] = 1.0
    design = np.column_stack([np.ones(len(matrix)), (matrix - centers) / scales])
    standardized, *_ = np.linalg.lstsq(design, target, rcond=None)
    coefficients = standardized[1:] / scales
    intercept = float(standardized[0] - np.dot(coefficients, centers))
    return LinearTimeModel(
        name=name,
        features=features,
        intercept=intercept,
        coefficients={feature: float(value) for feature, value in zip(features, coefficients, strict=True)},
    )


def load_worker_rows(path: Path) -> list[dict[str, float | int | str]]:
    output = []
    with path.open(newline="") as stream:
        for raw in csv.DictReader(stream):
            if raw["experiment"] != "four_gpu_matched":
                continue
            output.append(
                {
                    "policy": raw["policy"],
                    "seed": int(raw["seed"]),
                    "step": int(raw["step"]),
                    "worker": int(raw["worker"]),
                    "order": int(raw["order"]),
                    "request_count": int(raw["request_count"]),
                    "prompt_tokens": float(raw["prompt_tokens"]),
                    "response_tokens": float(raw["response_tokens"]),
                    "total_tokens": float(raw["total_tokens"]),
                    "longest_prompt": float(raw["longest_prompt"]),
                    "longest_response": float(raw["longest_response"]),
                    "response_cap_requests": float(raw["response_cap_requests"]),
                    "worker_generation_s": float(raw["worker_generation_s"]),
                }
            )
    expected = 2 * (TOTAL_STEPS - WARMUP_STEPS) * 3 * WORKERS
    if len(output) != expected:
        raise ValueError(f"Expected {expected} four-GPU worker observations, found {len(output)}")
    request_counts = {int(row["request_count"]) for row in output}
    if request_counts != {LIVE_REQUESTS_PER_WORKER}:
        raise ValueError(
            f"Latency model requires live request count {LIVE_REQUESTS_PER_WORKER}, "
            f"found {request_counts}"
        )
    return output


def evaluate_latency_models(
    rows: list[dict[str, float | int | str]],
) -> tuple[list[dict[str, object]], list[dict[str, object]], str, dict[int, LinearTimeModel]]:
    fold_rows = []
    models_by_name_and_seed: dict[tuple[str, int], LinearTimeModel] = {}
    for name, features in LATENCY_FEATURE_SETS.items():
        for test_seed in (0, 1):
            train = [row for row in rows if row["seed"] != test_seed]
            test = [row for row in rows if row["seed"] == test_seed]
            train_seeds = sorted({int(row["seed"]) for row in train})
            if train_seeds != [1 - test_seed]:
                raise ValueError(f"Fold {test_seed} has unexpected training seeds: {train_seeds}")
            model = fit_linear_model(name, features, train)
            models_by_name_and_seed[(name, test_seed)] = model
            actual = [float(row["worker_generation_s"]) for row in test]
            predicted = [model.predict(row) for row in test]
            fold_rows.append(
                {
                    "model": name,
                    "features": "+".join(features),
                    "test_seed": test_seed,
                    "train_seeds": "+".join(str(seed) for seed in train_seeds),
                    "train_rows": len(train),
                    "test_rows": len(test),
                    "mae_s": mean([abs(target - estimate) for target, estimate in zip(actual, predicted, strict=True)]),
                    "rmse_s": rmse(actual, predicted),
                    "r_squared": r_squared(actual, predicted),
                    "pearson_r": correlation(actual, predicted),
                    "intercept": model.intercept,
                    **{f"coefficient_{feature}": model.coefficients.get(feature, "") for feature in features},
                }
            )

    summary = []
    for name, features in LATENCY_FEATURE_SETS.items():
        folds = [row for row in fold_rows if row["model"] == name]
        summary.append(
            {
                "model": name,
                "features": "+".join(features),
                "folds": len(folds),
                "mae_s_mean": mean([float(row["mae_s"]) for row in folds]),
                "rmse_s_mean": mean([float(row["rmse_s"]) for row in folds]),
                "r_squared_mean": mean([float(row["r_squared"]) for row in folds]),
                "pearson_r_mean": mean([float(row["pearson_r"]) for row in folds]),
            }
        )
    selected = min(summary, key=lambda row: float(row["rmse_s_mean"]))["model"]
    selected_models = {seed: models_by_name_and_seed[(str(selected), seed)] for seed in (0, 1)}
    return fold_rows, summary, str(selected), selected_models


def load_round_robin_batches(log_dir: Path) -> dict[int, list[dict[str, object]]]:
    output: dict[int, list[dict[str, object]]] = defaultdict(list)
    paths = sorted(log_dir.glob("scheduler-g4-b8-n3-compare-seed*-steps30.log"))
    if len(paths) != 2:
        raise ValueError(f"Expected two complete comparison logs, found {len(paths)}")
    for path in paths:
        records = [record for record in read_benchmark_records(path) if record["policy"] == "round_robin"]
        if len(records) != TOTAL_STEPS:
            raise ValueError(f"{path}: expected {TOTAL_STEPS} round-robin records")
        seed_values = {int(record["seed"]) for record in records}
        if len(seed_values) != 1:
            raise ValueError(f"{path}: expected one seed")
        seed = seed_values.pop()
        if {int(record["step"]) for record in records} != set(range(1, TOTAL_STEPS + 1)):
            raise ValueError(f"{path}: incomplete step sequence")
        for record in sorted(records, key=lambda item: int(item["step"])):
            if len(record["prompt_lengths"]) != REQUESTS_PER_BATCH:
                raise ValueError(f"{path}: unexpected request count at step {record['step']}")
            output[seed].append(record)
    if set(output) != {0, 1}:
        raise ValueError(f"Expected seeds 0 and 1, found {sorted(output)}")
    return output


class OnlineLengthHistory:
    def __init__(self, bucket_size: int = 16, shrinkage: float = 16.0, ewma_alpha: float = 0.25):
        self.bucket_size = bucket_size
        self.shrinkage = shrinkage
        self.ewma_alpha = ewma_alpha
        self.prompts: list[int] = []
        self.responses: list[int] = []
        self.by_bucket: dict[int, list[int]] = defaultdict(list)
        self.global_ewma: float | None = None
        self.bucket_ewma: dict[int, float] = {}

    def predict_batch(self, prompt_lengths: list[int]) -> list[dict[str, float]]:
        global_mean = mean(self.responses) if self.responses else 0.0
        global_p90 = percentile(self.responses, 0.90) if self.responses else 0.0
        global_cap_probability = (
            mean([response >= RESPONSE_CAP for response in self.responses]) if self.responses else 0.0
        )
        linear_intercept, linear_slope = self._linear_fit(global_mean)
        predictions = []
        for prompt in prompt_lengths:
            bucket = prompt // self.bucket_size
            values = self.by_bucket.get(bucket, [])
            bucket_mean = mean(values) if values else global_mean
            shrunk_mean = (
                (sum(values) + self.shrinkage * global_mean) / (len(values) + self.shrinkage)
                if values
                else global_mean
            )
            bucket_p90 = percentile(values, 0.90) if len(values) >= 8 else global_p90
            cap_hits = sum(value >= RESPONSE_CAP for value in values)
            bucket_cap_probability = (
                (cap_hits + self.shrinkage * global_cap_probability) / (len(values) + self.shrinkage)
                if values
                else global_cap_probability
            )
            prompt_linear = linear_intercept + linear_slope * prompt
            predictions.append(
                {
                    "global_mean": self._clip(global_mean),
                    "bucket_mean": self._clip(bucket_mean),
                    "shrunk_bucket_mean": self._clip(shrunk_mean),
                    "ewma_bucket_mean": self._clip(
                        self.bucket_ewma.get(bucket, self.global_ewma if self.global_ewma is not None else global_mean)
                    ),
                    "prompt_linear": self._clip(prompt_linear),
                    "global_p90": self._clip(global_p90),
                    "bucket_p90": self._clip(bucket_p90),
                    "global_cap_probability": min(1.0, max(0.0, global_cap_probability)),
                    "bucket_cap_probability": min(1.0, max(0.0, bucket_cap_probability)),
                }
            )
        return predictions

    def observe_batch(self, prompt_lengths: list[int], response_lengths: list[int]) -> None:
        grouped: dict[int, list[int]] = defaultdict(list)
        for prompt, response in zip(prompt_lengths, response_lengths, strict=True):
            self.prompts.append(prompt)
            self.responses.append(response)
            bucket = prompt // self.bucket_size
            self.by_bucket[bucket].append(response)
            grouped[bucket].append(response)
        batch_mean = mean(response_lengths)
        self.global_ewma = self._ewma(self.global_ewma, batch_mean)
        for bucket, values in grouped.items():
            self.bucket_ewma[bucket] = self._ewma(self.bucket_ewma.get(bucket), mean(values))

    def _linear_fit(self, fallback: float) -> tuple[float, float]:
        if len(self.prompts) < 2 or statistics.pstdev(self.prompts) == 0:
            return fallback, 0.0
        matrix = np.column_stack([np.ones(len(self.prompts)), np.array(self.prompts, dtype=float)])
        target = np.array(self.responses, dtype=float)
        coefficients, *_ = np.linalg.lstsq(matrix, target, rcond=None)
        return float(coefficients[0]), float(coefficients[1])

    def _ewma(self, previous: float | None, observation: float) -> float:
        if previous is None:
            return observation
        return self.ewma_alpha * observation + (1 - self.ewma_alpha) * previous

    @staticmethod
    def _clip(value: float) -> float:
        return min(float(RESPONSE_CAP), max(0.0, float(value)))


def build_request_predictions(batches: dict[int, list[dict[str, object]]]) -> list[dict[str, object]]:
    rows = []
    for seed, records in sorted(batches.items()):
        history = OnlineLengthHistory()
        for record in records:
            prompts = [int(value) for value in record["prompt_lengths"]]
            responses = [int(value) for value in record["response_lengths"]]
            predictions = history.predict_batch(prompts)
            step = int(record["step"])
            history_requests = len(history.responses)
            if step > WARMUP_STEPS:
                for request, (prompt, response, predicted) in enumerate(
                    zip(prompts, responses, predictions, strict=True)
                ):
                    rows.append(
                        {
                            "seed": seed,
                            "step": step,
                            "request": request,
                            "history_requests": history_requests,
                            "prompt_tokens": prompt,
                            "response_tokens": response,
                            "is_capped": response >= RESPONSE_CAP,
                            **predicted,
                        }
                    )
            history.observe_batch(prompts, responses)
    expected = 2 * (TOTAL_STEPS - WARMUP_STEPS) * REQUESTS_PER_BATCH
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} causal request predictions, found {len(rows)}")
    return rows


def evaluate_predictors(predictions: list[dict[str, object]]) -> list[dict[str, object]]:
    mean_predictors = (
        "global_mean",
        "bucket_mean",
        "shrunk_bucket_mean",
        "ewma_bucket_mean",
        "prompt_linear",
    )
    quantile_predictors = ("global_p90", "bucket_p90")
    cap_predictors = ("global_cap_probability", "bucket_cap_probability")
    output = []
    scopes: list[tuple[str, int | str, list[dict[str, object]]]] = [
        ("aggregate", "all", predictions),
        *[("seed", seed, [row for row in predictions if row["seed"] == seed]) for seed in (0, 1)],
    ]
    for scope, seed, rows in scopes:
        actual = [float(row["response_tokens"]) for row in rows]
        for predictor in mean_predictors:
            estimates = [float(row[predictor]) for row in rows]
            output.append(
                {
                    "scope": scope,
                    "seed": seed,
                    "target": "response_mean",
                    "predictor": predictor,
                    "requests": len(rows),
                    "mae_tokens": mean([abs(a - p) for a, p in zip(actual, estimates, strict=True)]),
                    "rmse_tokens": rmse(actual, estimates),
                    "bias_tokens": mean([p - a for a, p in zip(actual, estimates, strict=True)]),
                    "r_squared": r_squared(actual, estimates),
                    "pearson_r": correlation(actual, estimates),
                }
            )
        for predictor in quantile_predictors:
            estimates = [float(row[predictor]) for row in rows]
            losses = []
            for target, estimate in zip(actual, estimates, strict=True):
                residual = target - estimate
                losses.append(0.90 * residual if residual >= 0 else -0.10 * residual)
            output.append(
                {
                    "scope": scope,
                    "seed": seed,
                    "target": "response_p90",
                    "predictor": predictor,
                    "requests": len(rows),
                    "pinball_loss": mean(losses),
                    "empirical_coverage": mean([target <= estimate for target, estimate in zip(actual, estimates, strict=True)]),
                    "mean_prediction": mean(estimates),
                }
            )
        cap_actual = [float(row["is_capped"]) for row in rows]
        for predictor in cap_predictors:
            estimates = [float(row[predictor]) for row in rows]
            output.append(
                {
                    "scope": scope,
                    "seed": seed,
                    "target": "cap_probability",
                    "predictor": predictor,
                    "requests": len(rows),
                    "brier_score": mean([(target - estimate) ** 2 for target, estimate in zip(cap_actual, estimates, strict=True)]),
                    "actual_cap_fraction": mean(cap_actual),
                    "mean_prediction": mean(estimates),
                }
            )
    return output


def round_robin_partition(count: int, workers: int = WORKERS) -> list[list[int]]:
    return [list(range(worker, count, workers)) for worker in range(workers)]


def variable_cost_partition(costs: list[float], workers: int = WORKERS) -> list[list[int]]:
    partitions = [[] for _ in range(workers)]
    loads = [0.0] * workers
    for index in sorted(range(len(costs)), key=costs.__getitem__, reverse=True):
        worker = min(range(workers), key=lambda rank: (loads[rank], len(partitions[rank]), rank))
        partitions[worker].append(index)
        loads[worker] += costs[index]
    return [sorted(group) for group in partitions]


def token_budget_partition(
    costs: list[float], budget_factor: float, workers: int = WORKERS, max_requests: int = 12
) -> tuple[list[list[int]], float, int]:
    budget = budget_factor * sum(costs) / workers
    partitions = [[] for _ in range(workers)]
    loads = [0.0] * workers
    for index in sorted(range(len(costs)), key=costs.__getitem__, reverse=True):
        eligible = [
            worker
            for worker in range(workers)
            if len(partitions[worker]) < max_requests and loads[worker] + costs[index] <= budget
        ]
        if not eligible:
            eligible = [worker for worker in range(workers) if len(partitions[worker]) < max_requests]
        worker = min(eligible, key=lambda rank: (loads[rank], len(partitions[rank]), rank))
        partitions[worker].append(index)
        loads[worker] += costs[index]
    over_budget = sum(load > budget for load in loads)
    return [sorted(group) for group in partitions], budget, over_budget


def partition_features(
    indices: list[int], prompts: list[int], responses: list[float], cap_probabilities: list[float]
) -> dict[str, float]:
    if not indices:
        return {
            "request_count": 0.0,
            "prompt_tokens": 0.0,
            "response_tokens": 0.0,
            "longest_response": 0.0,
            "response_cap_requests": 0.0,
        }
    return {
        "request_count": float(len(indices)),
        "prompt_tokens": float(sum(prompts[index] for index in indices)),
        "response_tokens": float(sum(responses[index] for index in indices)),
        "longest_response": float(max(responses[index] for index in indices)),
        "response_cap_requests": float(sum(cap_probabilities[index] for index in indices)),
    }


def partition_makespan(
    partitions: list[list[int]],
    prompts: list[int],
    responses: list[float],
    cap_probabilities: list[float],
    model: LinearTimeModel,
) -> float:
    return max(
        model.predict(partition_features(group, prompts, responses, cap_probabilities))
        for group in partitions
    )


def improve_equal_count_partition(
    partitions: list[list[int]],
    prompts: list[int],
    responses: list[float],
    cap_probabilities: list[float],
    model: LinearTimeModel,
) -> list[list[int]]:
    """Deterministically improve a greedy partition with pairwise swaps."""
    improved = [list(group) for group in partitions]
    current = partition_makespan(improved, prompts, responses, cap_probabilities, model)
    while True:
        best = current
        best_swap: tuple[int, int, int, int] | None = None
        for left_worker in range(len(improved)):
            for right_worker in range(left_worker + 1, len(improved)):
                for left_position in range(len(improved[left_worker])):
                    for right_position in range(len(improved[right_worker])):
                        candidate = [list(group) for group in improved]
                        candidate[left_worker][left_position], candidate[right_worker][right_position] = (
                            candidate[right_worker][right_position],
                            candidate[left_worker][left_position],
                        )
                        score = partition_makespan(
                            candidate, prompts, responses, cap_probabilities, model
                        )
                        if score < best - 1e-12:
                            best = score
                            best_swap = (
                                left_worker,
                                right_worker,
                                left_position,
                                right_position,
                            )
        if best_swap is None:
            return [sorted(group) for group in improved]
        left_worker, right_worker, left_position, right_position = best_swap
        improved[left_worker][left_position], improved[right_worker][right_position] = (
            improved[right_worker][right_position],
            improved[left_worker][left_position],
        )
        current = best


def latency_partition(
    prompts: list[int],
    responses: list[float],
    cap_probabilities: list[float],
    model: LinearTimeModel,
    *,
    equal_count: bool,
    workers: int = WORKERS,
    max_requests: int = 12,
    random_restarts: int = 0,
    random_seed: int = 0,
) -> list[list[int]]:
    partitions: list[list[int]] = [[] for _ in range(workers)]
    per_worker = len(prompts) // workers
    standalone = [
        model.predict(partition_features([index], prompts, responses, cap_probabilities))
        for index in range(len(prompts))
    ]
    for index in sorted(range(len(prompts)), key=standalone.__getitem__, reverse=True):
        available = [
            worker
            for worker in range(workers)
            if len(partitions[worker]) < (per_worker if equal_count else max_requests)
        ]
        empty = [worker for worker in available if not partitions[worker]]
        if empty:
            available = empty
        worker = min(
            available,
            key=lambda rank: (
                model.predict(
                    partition_features(partitions[rank] + [index], prompts, responses, cap_probabilities)
                ),
                len(partitions[rank]),
                rank,
            ),
        )
        partitions[worker].append(index)
    if equal_count:
        best = improve_equal_count_partition(
            partitions, prompts, responses, cap_probabilities, model
        )
        best_score = partition_makespan(best, prompts, responses, cap_probabilities, model)
        generator = random.Random(random_seed)
        for _ in range(random_restarts):
            indices = list(range(len(prompts)))
            generator.shuffle(indices)
            candidate = [
                indices[worker * per_worker : (worker + 1) * per_worker]
                for worker in range(workers)
            ]
            candidate = improve_equal_count_partition(
                candidate, prompts, responses, cap_probabilities, model
            )
            score = partition_makespan(candidate, prompts, responses, cap_probabilities, model)
            if score < best_score - 1e-12:
                best = candidate
                best_score = score
        return best
    return [sorted(group) for group in partitions]


def validate_partition(partitions: list[list[int]], request_count: int) -> None:
    indices = [index for group in partitions for index in group]
    if len(partitions) != WORKERS or sorted(indices) != list(range(request_count)):
        raise ValueError("Scheduling replay produced an invalid partition")
    if any(not group for group in partitions):
        raise ValueError("Scheduling replay produced an empty worker")


def evaluate_partition(
    category: str,
    policy: str,
    seed: int,
    step: int,
    partitions: list[list[int]],
    prompts: list[int],
    responses: list[int],
    model: LinearTimeModel,
    budget: float = math.nan,
    workers_over_budget: int = 0,
) -> dict[str, object]:
    validate_partition(partitions, len(prompts))
    cap_indicators = [float(response >= RESPONSE_CAP) for response in responses]
    features = [partition_features(group, prompts, responses, cap_indicators) for group in partitions]
    worker_times = [model.predict(values) for values in features]
    counts = [len(group) for group in partitions]
    count_regime = "equal" if policy == "round_robin" or policy.endswith("_equal") else "adaptive"
    return {
        "category": category,
        "policy": policy,
        "seed": seed,
        "step": step,
        "assignment": json.dumps(partitions, separators=(",", ":")),
        "selected_latency_model": model.name,
        "count_regime": count_regime,
        "latency_model_support": (
            "in_distribution" if count_regime == "equal" else "out_of_distribution"
        ),
        "modeled_makespan_s": max(worker_times),
        "modeled_worker_time_cv": population_cv(worker_times),
        "max_worker_response_tokens": max(values["response_tokens"] for values in features),
        "max_worker_longest_response": max(values["longest_response"] for values in features),
        "worker_request_count_min": min(counts),
        "worker_request_count_max": max(counts),
        "worker_request_count_range": max(counts) - min(counts),
        "token_budget": budget,
        "workers_over_token_budget": workers_over_budget,
    }


def predictions_by_batch(rows: list[dict[str, object]]) -> dict[tuple[int, int], list[dict[str, object]]]:
    output: dict[tuple[int, int], list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        output[(int(row["seed"]), int(row["step"]))].append(row)
    for key in output:
        output[key].sort(key=lambda row: int(row["request"]))
    return output


def scheduling_replays(
    batches: dict[int, list[dict[str, object]]],
    request_predictions: list[dict[str, object]],
    models: dict[int, LinearTimeModel],
    oracle_random_restarts: int,
) -> list[dict[str, object]]:
    prediction_batches = predictions_by_batch(request_predictions)
    output = []
    for seed, records in sorted(batches.items()):
        model = models[seed]
        for record in records:
            step = int(record["step"])
            if step <= WARMUP_STEPS:
                continue
            prompts = [int(value) for value in record["prompt_lengths"]]
            responses = [int(value) for value in record["response_lengths"]]
            cap_actual = [float(value >= RESPONSE_CAP) for value in responses]
            request_rows = prediction_batches[(seed, step)]
            if len(request_rows) != len(prompts):
                raise ValueError(f"Missing causal predictions for seed {seed} step {step}")
            prediction = {
                field: [float(row[field]) for row in request_rows]
                for field in (
                    "bucket_mean",
                    "shrunk_bucket_mean",
                    "ewma_bucket_mean",
                    "prompt_linear",
                    "bucket_p90",
                    "bucket_cap_probability",
                )
            }

            oracle_policies: dict[str, tuple[list[list[int]], float, int]] = {
                "round_robin": (round_robin_partition(len(prompts)), math.nan, 0),
                "oracle_token_equal": (assign_by_cost([p + r for p, r in zip(prompts, responses, strict=True)], WORKERS), math.nan, 0),
                "oracle_tail_equal": (
                    assign_by_cost(
                        [p + r for p, r in zip(prompts, responses, strict=True)],
                        WORKERS,
                        response_estimates=responses,
                    ),
                    math.nan,
                    0,
                ),
                "oracle_completion_equal": (
                    latency_partition(
                        prompts,
                        responses,
                        cap_actual,
                        model,
                        equal_count=True,
                        random_restarts=oracle_random_restarts,
                        random_seed=100_000 * seed + step,
                    ),
                    math.nan,
                    0,
                ),
                "oracle_token_variable": (
                    variable_cost_partition([p + r for p, r in zip(prompts, responses, strict=True)]),
                    math.nan,
                    0,
                ),
                "oracle_completion_variable": (
                    latency_partition(prompts, responses, cap_actual, model, equal_count=False),
                    math.nan,
                    0,
                ),
            }
            for factor in (1.0, 1.1, 1.25):
                partition, budget, overflow = token_budget_partition(
                    [p + r for p, r in zip(prompts, responses, strict=True)], factor
                )
                oracle_policies[f"oracle_token_budget_{factor:.2f}"] = (partition, budget, overflow)

            causal_policies: dict[str, tuple[list[list[int]], float, int]] = {
                "round_robin": (round_robin_partition(len(prompts)), math.nan, 0),
                "prompt_only_equal": (assign_by_cost(prompts, WORKERS), math.nan, 0),
                "linear_mean_equal": (
                    assign_by_cost(
                        [p + r for p, r in zip(prompts, prediction["prompt_linear"], strict=True)],
                        WORKERS,
                    ),
                    math.nan,
                    0,
                ),
                "history_mean_equal": (
                    assign_by_cost(
                        [p + r for p, r in zip(prompts, prediction["bucket_mean"], strict=True)], WORKERS
                    ),
                    math.nan,
                    0,
                ),
                "shrunk_mean_equal": (
                    assign_by_cost(
                        [p + r for p, r in zip(prompts, prediction["shrunk_bucket_mean"], strict=True)],
                        WORKERS,
                    ),
                    math.nan,
                    0,
                ),
                "ewma_mean_equal": (
                    assign_by_cost(
                        [p + r for p, r in zip(prompts, prediction["ewma_bucket_mean"], strict=True)], WORKERS
                    ),
                    math.nan,
                    0,
                ),
                "p90_equal": (
                    assign_by_cost(
                        [p + r for p, r in zip(prompts, prediction["bucket_p90"], strict=True)], WORKERS
                    ),
                    math.nan,
                    0,
                ),
                "completion_mean_equal": (
                    latency_partition(
                        prompts,
                        prediction["bucket_mean"],
                        prediction["bucket_cap_probability"],
                        model,
                        equal_count=True,
                    ),
                    math.nan,
                    0,
                ),
                "completion_shrunk_equal": (
                    latency_partition(
                        prompts,
                        prediction["shrunk_bucket_mean"],
                        prediction["bucket_cap_probability"],
                        model,
                        equal_count=True,
                    ),
                    math.nan,
                    0,
                ),
                "completion_linear_equal": (
                    latency_partition(
                        prompts,
                        prediction["prompt_linear"],
                        prediction["bucket_cap_probability"],
                        model,
                        equal_count=True,
                    ),
                    math.nan,
                    0,
                ),
                "completion_p90_equal": (
                    latency_partition(
                        prompts,
                        prediction["bucket_p90"],
                        prediction["bucket_cap_probability"],
                        model,
                        equal_count=True,
                    ),
                    math.nan,
                    0,
                ),
                "completion_mean_variable": (
                    latency_partition(
                        prompts,
                        prediction["bucket_mean"],
                        prediction["bucket_cap_probability"],
                        model,
                        equal_count=False,
                    ),
                    math.nan,
                    0,
                ),
                "completion_p90_variable": (
                    latency_partition(
                        prompts,
                        prediction["bucket_p90"],
                        prediction["bucket_cap_probability"],
                        model,
                        equal_count=False,
                    ),
                    math.nan,
                    0,
                ),
            }
            for factor in (1.0, 1.1, 1.25):
                partition, budget, overflow = token_budget_partition(
                    [p + r for p, r in zip(prompts, prediction["bucket_mean"], strict=True)], factor
                )
                causal_policies[f"token_budget_mean_{factor:.2f}"] = (partition, budget, overflow)

            for category, policies in (("oracle", oracle_policies), ("causal", causal_policies)):
                for policy, (partition, budget, overflow) in policies.items():
                    output.append(
                        evaluate_partition(
                            category,
                            policy,
                            seed,
                            step,
                            partition,
                            prompts,
                            responses,
                            model,
                            budget,
                            overflow,
                        )
                    )
    return output


def validate_analysis_rows(
    request_predictions: list[dict[str, object]], replay_rows: list[dict[str, object]]
) -> None:
    expected_batches = {
        (seed, step)
        for seed in (0, 1)
        for step in range(WARMUP_STEPS + 1, TOTAL_STEPS + 1)
    }
    prediction_counts: dict[tuple[int, int], int] = defaultdict(int)
    for row in request_predictions:
        seed = int(row["seed"])
        step = int(row["step"])
        prediction_counts[(seed, step)] += 1
        expected_history = (step - 1) * REQUESTS_PER_BATCH
        if int(row["history_requests"]) != expected_history:
            raise ValueError(
                f"Seed {seed} step {step} predictor saw {row['history_requests']} requests; "
                f"expected {expected_history} from earlier steps"
            )
    if set(prediction_counts) != expected_batches or set(prediction_counts.values()) != {
        REQUESTS_PER_BATCH
    }:
        raise ValueError("Causal prediction rows do not cover every held-out batch exactly once")

    policy_batches: dict[tuple[str, str], set[tuple[int, int]]] = defaultdict(set)
    replay_keys = set()
    for row in replay_rows:
        key = (
            str(row["category"]),
            str(row["policy"]),
            int(row["seed"]),
            int(row["step"]),
        )
        if key in replay_keys:
            raise ValueError(f"Duplicate replay row: {key}")
        replay_keys.add(key)
        policy_batches[key[:2]].add(key[2:])
        partitions = json.loads(str(row["assignment"]))
        validate_partition(partitions, REQUESTS_PER_BATCH)
        if row["latency_model_support"] == "in_distribution":
            if row["count_regime"] != "equal" or any(
                len(group) != LIVE_REQUESTS_PER_WORKER for group in partitions
            ):
                raise ValueError(f"Supported replay changes the live request count: {key}")
        elif row["count_regime"] != "adaptive":
            raise ValueError(f"Unexpected replay support metadata: {key}")
    if not policy_batches or any(batches != expected_batches for batches in policy_batches.values()):
        raise ValueError("A scheduling policy is missing one or more replay batches")


def hierarchical_bootstrap_ci(values_by_seed: dict[int, list[float]], label: str, trials: int) -> tuple[float, float]:
    generator = random.Random(int(hashlib.sha256(label.encode()).hexdigest()[:16], 16))
    seeds = list(values_by_seed)
    estimates = []
    for _ in range(trials):
        values = []
        for selected_seed in generator.choices(seeds, k=len(seeds)):
            batch = values_by_seed[selected_seed]
            values.extend(generator.choices(batch, k=len(batch)))
        estimates.append(mean(values))
    return percentile(estimates, 0.025), percentile(estimates, 0.975)


def summarize_replays(rows: list[dict[str, object]], bootstrap_trials: int) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    baselines: dict[tuple[str, int, int], dict[str, object]] = {}
    for row in rows:
        category = str(row["category"])
        policy = str(row["policy"])
        groups[(category, policy)].append(row)
        if policy == "round_robin":
            baselines[(category, int(row["seed"]), int(row["step"]))] = row
    output = []
    for (category, policy), batch in sorted(groups.items()):
        deltas_by_seed: dict[int, list[float]] = defaultdict(list)
        relative = []
        better = []
        for row in batch:
            baseline = baselines[(category, int(row["seed"]), int(row["step"]))]
            delta = float(row["modeled_makespan_s"]) - float(baseline["modeled_makespan_s"])
            deltas_by_seed[int(row["seed"])].append(delta)
            relative.append(100 * delta / float(baseline["modeled_makespan_s"]))
            better.append(delta < 0)
        ci_low, ci_high = hierarchical_bootstrap_ci(
            deltas_by_seed, f"{category}:{policy}:modeled_makespan", bootstrap_trials
        )
        for scope, seed, selected in [
            ("aggregate", "all", batch),
            *[("seed", seed, [row for row in batch if row["seed"] == seed]) for seed in (0, 1)],
        ]:
            selected_relative = []
            selected_better = []
            for row in selected:
                baseline = baselines[(category, int(row["seed"]), int(row["step"]))]
                delta = float(row["modeled_makespan_s"]) - float(baseline["modeled_makespan_s"])
                selected_relative.append(100 * delta / float(baseline["modeled_makespan_s"]))
                selected_better.append(delta < 0)
            result = {
                "category": category,
                "scope": scope,
                "seed": seed,
                "policy": policy,
                "count_regime": selected[0]["count_regime"],
                "latency_model_support": selected[0]["latency_model_support"],
                "batches": len(selected),
                "modeled_makespan_s_mean": mean([float(row["modeled_makespan_s"]) for row in selected]),
                "modeled_makespan_s_p95": percentile(
                    [float(row["modeled_makespan_s"]) for row in selected], 0.95
                ),
                "modeled_makespan_delta_pct_vs_round_robin_mean": mean(selected_relative),
                "modeled_makespan_better_fraction": mean(selected_better),
                "max_worker_response_tokens_mean": mean(
                    [float(row["max_worker_response_tokens"]) for row in selected]
                ),
                "max_worker_longest_response_mean": mean(
                    [float(row["max_worker_longest_response"]) for row in selected]
                ),
                "worker_request_count_range_mean": mean(
                    [float(row["worker_request_count_range"]) for row in selected]
                ),
                "workers_over_token_budget_mean": mean(
                    [float(row["workers_over_token_budget"]) for row in selected]
                ),
            }
            if scope == "aggregate":
                result["modeled_makespan_delta_s_hierarchical_ci95_low"] = ci_low
                result["modeled_makespan_delta_s_hierarchical_ci95_high"] = ci_high
            output.append(result)
    return output


def write_decision(
    path: Path,
    latency_summary: list[dict[str, object]],
    predictor_summary: list[dict[str, object]],
    replay_summary: list[dict[str, object]],
    selected_model: str,
) -> None:
    aggregate_latency = {str(row["model"]): row for row in latency_summary}
    mean_predictors = [
        row for row in predictor_summary if row["scope"] == "aggregate" and row["target"] == "response_mean"
    ]
    best_predictor = min(mean_predictors, key=lambda row: float(row["rmse_tokens"]))
    aggregate_replays = [row for row in replay_summary if row["scope"] == "aggregate"]
    oracle = [
        row
        for row in aggregate_replays
        if row["category"] == "oracle" and row["policy"] != "round_robin"
    ]
    causal = [
        row
        for row in aggregate_replays
        if row["category"] == "causal" and row["policy"] != "round_robin"
    ]
    supported_oracle = [row for row in oracle if row["latency_model_support"] == "in_distribution"]
    supported_causal = [row for row in causal if row["latency_model_support"] == "in_distribution"]
    adaptive_oracle = [row for row in oracle if row["latency_model_support"] == "out_of_distribution"]
    adaptive_causal = [row for row in causal if row["latency_model_support"] == "out_of_distribution"]
    best_oracle = min(
        supported_oracle,
        key=lambda row: float(row["modeled_makespan_delta_pct_vs_round_robin_mean"]),
    )
    best_causal = min(
        supported_causal,
        key=lambda row: float(row["modeled_makespan_delta_pct_vs_round_robin_mean"]),
    )
    best_adaptive_oracle = min(
        adaptive_oracle,
        key=lambda row: float(row["modeled_makespan_delta_pct_vs_round_robin_mean"]),
    )
    best_adaptive_causal = min(
        adaptive_causal,
        key=lambda row: float(row["modeled_makespan_delta_pct_vs_round_robin_mean"]),
    )
    current_history = next(row for row in causal if row["policy"] == "history_mean_equal")
    seed_rows = [
        row
        for row in replay_summary
        if row["scope"] == "seed"
        and row["category"] == "causal"
        and row["policy"] == best_causal["policy"]
    ]
    consistent = all(float(row["modeled_makespan_delta_pct_vs_round_robin_mean"]) < 0 for row in seed_rows)
    causal_gain = -float(best_causal["modeled_makespan_delta_pct_vs_round_robin_mean"])
    gate = "GO" if causal_gain >= 2.0 and consistent else "NO-GO"
    selected_latency = aggregate_latency[selected_model]
    path.write_text(
        "\n".join(
            [
                "# Phase 2 scheduling ceiling",
                "",
                "All counterfactual completion times below are predictions from a latency model evaluated",
                "on a held-out live seed. They are useful for screening policies and are not live speedups.",
                "",
                f"- Selected latency model: `{selected_model}`",
                f"- Held-out worker-time RMSE: {float(selected_latency['rmse_s_mean']):.4f} s",
                f"- Held-out worker-time R-squared: {float(selected_latency['r_squared_mean']):.4f}",
                f"- Best causal response predictor: `{best_predictor['predictor']}`",
                f"- Best predictor RMSE: {float(best_predictor['rmse_tokens']):.2f} tokens",
                f"- Current bucket-mean modeled change: {float(current_history['modeled_makespan_delta_pct_vs_round_robin_mean']):+.2f}%",
                f"- Best supported oracle policy: `{best_oracle['policy']}`",
                f"- Supported oracle modeled change: {float(best_oracle['modeled_makespan_delta_pct_vs_round_robin_mean']):+.2f}%",
                f"- Best supported causal policy: `{best_causal['policy']}`",
                f"- Supported causal modeled change: {float(best_causal['modeled_makespan_delta_pct_vs_round_robin_mean']):+.2f}%",
                f"- Best causal direction consistent across seeds: {consistent}",
                f"- Phase 3 live-policy gate: **{gate}**",
                "",
                "Supported policies retain the six requests per GPU observed in every live run.",
                f"The exploratory adaptive oracle (`{best_adaptive_oracle['policy']}`) changes the",
                f"modeled makespan by {float(best_adaptive_oracle['modeled_makespan_delta_pct_vs_round_robin_mean']):+.2f}%,",
                f"and the best adaptive causal policy (`{best_adaptive_causal['policy']}`) changes it by",
                f"{float(best_adaptive_causal['modeled_makespan_delta_pct_vs_round_robin_mean']):+.2f}%.",
                "Those adaptive-batch estimates are excluded from the gate because request counts fall",
                "outside the latency model's live training distribution.",
                "",
                "The gate requires at least a 2% modeled causal improvement with the same direction on both",
                "held-out seeds. A no-go result redirects GPU time toward evaluation completeness and leaves",
                "request-level online dispatch as the higher-upside future direction.",
                "",
            ]
        )
    )


def write_report_readme(
    output_dir: Path,
    worker_rows: list[dict[str, object]],
    request_predictions: list[dict[str, object]],
    replay_rows: list[dict[str, object]],
    oracle_random_restarts: int,
) -> None:
    output_dir.joinpath("README.md").write_text(
        "\n".join(
            [
                "# Scheduler-ceiling analysis",
                "",
                "This directory is generated by",
                "`local/grpo_baseline/analyze_scheduler_ceiling.py`. It screens scheduler ideas",
                "offline and does not contain measured counterfactual speedups.",
                "",
                f"- Cross-validation worker observations: {len(worker_rows)}",
                f"- Causal request predictions: {len(request_predictions)}",
                f"- Counterfactual policy-step replays: {len(replay_rows)}",
                f"- Live latency-model request count: {LIVE_REQUESTS_PER_WORKER} requests per GPU",
                f"- Oracle equal-count random restarts per batch: {oracle_random_restarts}",
                "- Response cap: 512 tokens",
                "",
                "## Files",
                "",
                "- `latency-model-folds.csv` contains leave-one-seed-out model results and coefficients.",
                "- `latency-model-summary.csv` aggregates the two held-out folds.",
                "- `request-predictions.csv` preserves past-only predictions for every request.",
                "- `predictor-summary.csv` reports mean, quantile, and cap-probability accuracy.",
                "- `scheduling-replay-steps.csv` stores every assignment and modeled outcome.",
                "- `oracle-scheduling-summary.csv` reports policies with realized response lengths.",
                "- `causal-scheduling-summary.csv` reports policies using only available predictors.",
                "- `token-budget-summary.csv` isolates adaptive token-budget experiments.",
                "- `decision.md` applies the predeclared 2% same-direction live-test gate.",
                "- `artifact-manifest.sha256` verifies the analysis inputs, source, and outputs.",
                "",
                "## Interpretation limits",
                "",
                "Each held-out seed is replayed with a latency model fitted only on the other live",
                "seed. Causal length predictors observe only completed earlier steps of the same",
                "seed. Equal-count completion policies use deterministic greedy placement followed",
                "by pairwise-swap local search.",
                "",
                "All live worker observations contain six requests. Policies marked",
                "`out_of_distribution` allow adaptive request counts, so their modeled makespans",
                "cannot establish a speedup and are excluded from the Phase 3 gate. Bootstrap",
                "intervals are descriptive because only two independent seeds are available.",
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


def write_manifest(repo_root: Path, storage_dir: Path, phase1_dir: Path, output_dir: Path) -> None:
    source_dir = repo_root / "local" / "grpo_baseline"
    paths = {
        source_dir / "analyze_scheduler_ceiling.py",
        source_dir / "analyze_midterm.py",
        source_dir / "rollout_scheduling.py",
        source_dir / "summarize_scheduler.py",
        phase1_dir / "worker-step-metrics.csv",
        phase1_dir / "artifact-manifest.sha256",
        storage_dir / "packages.txt",
        *set((storage_dir / "logs").glob("scheduler-g4-b8-n3-compare-seed*-steps30.log")),
        *set(path for path in output_dir.iterdir() if path.is_file()),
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
        "--output-dir", type=Path, default=Path("outputs/grpo-aws/results/scheduler-ceiling")
    )
    parser.add_argument("--bootstrap-trials", type=int, default=10_000)
    parser.add_argument(
        "--oracle-random-restarts", type=int, default=ORACLE_RANDOM_RESTARTS
    )
    args = parser.parse_args()
    if args.oracle_random_restarts < 0:
        parser.error("--oracle-random-restarts must be nonnegative")
    repo_root = Path(__file__).resolve().parents[2]
    storage_dir = args.storage_dir.resolve()
    phase1_dir = args.phase1_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    worker_rows = load_worker_rows(phase1_dir / "worker-step-metrics.csv")
    latency_folds, latency_summary, selected_model, models = evaluate_latency_models(worker_rows)
    batches = load_round_robin_batches(storage_dir / "logs")
    request_predictions = build_request_predictions(batches)
    predictor_summary = evaluate_predictors(request_predictions)
    replay_rows = scheduling_replays(
        batches, request_predictions, models, args.oracle_random_restarts
    )
    validate_analysis_rows(request_predictions, replay_rows)
    replay_summary = summarize_replays(replay_rows, args.bootstrap_trials)

    write_rows(output_dir / "latency-model-folds.csv", latency_folds)
    write_rows(output_dir / "latency-model-summary.csv", latency_summary)
    write_rows(output_dir / "request-predictions.csv", request_predictions)
    write_rows(output_dir / "predictor-summary.csv", predictor_summary)
    write_rows(output_dir / "scheduling-replay-steps.csv", replay_rows)
    write_rows(
        output_dir / "oracle-scheduling-summary.csv",
        [row for row in replay_summary if row["category"] == "oracle"],
    )
    write_rows(
        output_dir / "causal-scheduling-summary.csv",
        [row for row in replay_summary if row["category"] == "causal"],
    )
    write_rows(
        output_dir / "token-budget-summary.csv",
        [row for row in replay_summary if "budget" in str(row["policy"])],
    )
    write_decision(
        output_dir / "decision.md",
        latency_summary,
        predictor_summary,
        replay_summary,
        selected_model,
    )
    write_report_readme(
        output_dir,
        worker_rows,
        request_predictions,
        replay_rows,
        args.oracle_random_restarts,
    )
    write_manifest(repo_root, storage_dir, phase1_dir, output_dir)


if __name__ == "__main__":
    main()
