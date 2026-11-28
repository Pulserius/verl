"""Route synchronous GRPO rollouts while preserving their prompt groups."""

from collections.abc import Callable
from hashlib import sha256
from itertools import permutations
from time import perf_counter

import numpy as np
import ray
import torch

from verl import DataProto
from verl.utils.rollout_scheduling import ResponseLengthHistory, assign_by_cost

COMPARISON_ORDERS = tuple(permutations(("round_robin", "history", "tail")))
DYNAMIC_COMPARISON_ORDERS = tuple(permutations(("round_robin", "dynamic")))


@ray.remote(num_cpus=0)
class DynamicRolloutQueue:
    """Serve prompt-group jobs to whichever rollout worker becomes idle first."""

    def __init__(self):
        self.jobs = []
        self.cursor = 0

    def reset(self, jobs: list[tuple[int, DataProto]]) -> None:
        if self.cursor != len(self.jobs):
            raise RuntimeError("Cannot reset a dynamic rollout queue before it is drained")
        self.jobs = jobs
        self.cursor = 0

    def pop(self) -> tuple[int, DataProto] | None:
        if self.cursor == len(self.jobs):
            return None
        job = self.jobs[self.cursor]
        self.cursor += 1
        return job


class RolloutDispatch:
    """Integrate equal-count assignment with veRL's contiguous worker dispatch."""

    def __init__(self, policy: str, workers: int, seed: int, dynamic_group_size: int = 1):
        if policy not in {"static", "round_robin", "history", "tail", "dynamic"}:
            raise ValueError(f"Unknown rollout policy {policy!r}")
        if dynamic_group_size < 1:
            raise ValueError("dynamic_group_size must be positive")
        self.policy = policy
        self.workers = workers
        self.seed = seed
        self.dynamic_group_size = dynamic_group_size
        self.history = ResponseLengthHistory()
        self.dynamic_queue = DynamicRolloutQueue.remote() if policy == "dynamic" else None

    def _partition(self, prompt_lengths: list[int]) -> list[list[int]]:
        count = len(prompt_lengths)
        if count == 0 or count % self.workers:
            raise ValueError("Rollout batches must split evenly across workers")
        if self.policy == "dynamic":
            raise RuntimeError("Dynamic rollout jobs are assigned at execution time")
        chunk_size = count // self.workers
        if self.policy == "static":
            return [list(range(start, start + chunk_size)) for start in range(0, count, chunk_size)]
        if self.policy == "round_robin":
            return [list(range(worker, count, self.workers)) for worker in range(self.workers)]
        responses = [self.history.predict(tokens) for tokens in prompt_lengths]
        estimates = [tokens + response for tokens, response in zip(prompt_lengths, responses, strict=True)]
        return assign_by_cost(estimates, self.workers, response_estimates=responses if self.policy == "tail" else None)

    def _generate_dynamic(
        self,
        batch: DataProto,
        generate_sequences: Callable[[list[object]], list[DataProto]],
        step: int,
    ) -> tuple[DataProto, dict]:
        started_at = perf_counter()
        prompt_lengths = batch.batch["attention_mask"].sum(dim=-1).tolist()
        response_estimates = [self.history.predict(tokens) for tokens in prompt_lengths]
        cost_estimates = [
            prompt + response
            for prompt, response in zip(prompt_lengths, response_estimates, strict=True)
        ]
        queue_order = sorted(range(len(batch)), key=cost_estimates.__getitem__, reverse=True)
        groups = [
            queue_order[start : start + self.dynamic_group_size]
            for start in range(0, len(queue_order), self.dynamic_group_size)
        ]
        if len(groups) < self.workers:
            raise ValueError("Dynamic rollout queue needs at least one prompt group per worker")

        rng = np.random.default_rng([self.seed, step])
        seeds = rng.integers(0, 2**63 - 1, size=len(batch))
        jobs = []
        for job_index, group in enumerate(groups):
            indices = np.array(group, dtype=np.int64)
            job = batch.select_idxs(indices)
            job.non_tensor_batch["rollout_request_index"] = indices.astype(object)
            job.non_tensor_batch["rollout_request_seed"] = seeds[indices].astype(object)
            jobs.append((job_index, job))
        ray.get(self.dynamic_queue.reset.remote(jobs))
        dispatched_at = perf_counter()

        worker_outputs = generate_sequences([self.dynamic_queue] * self.workers)
        received_at = perf_counter()
        if len(worker_outputs) != self.workers:
            raise RuntimeError("Dynamic rollout did not return one output per worker")
        output = DataProto.concat(worker_outputs)
        indices = output.non_tensor_batch.pop("rollout_request_index").astype(np.int64)
        worker_ranks = output.non_tensor_batch.pop("rollout_worker_rank").astype(np.int64)
        job_indices = output.non_tensor_batch.pop("rollout_job_index").astype(np.int64)
        worker_started = output.non_tensor_batch.pop("rollout_worker_started_at")
        worker_finished = output.non_tensor_batch.pop("rollout_worker_finished_at")
        if sorted(indices.tolist()) != list(range(len(batch))):
            raise RuntimeError("Dynamic rollout workers did not return every request exactly once")

        partitions = [[] for _ in range(self.workers)]
        worker_jobs = [set() for _ in range(self.workers)]
        worker_generation = []
        worker_finish = []
        for index, worker, job_index in zip(indices, worker_ranks, job_indices, strict=True):
            partitions[int(worker)].append(int(index))
            worker_jobs[int(worker)].add(int(job_index))
        for worker in range(self.workers):
            positions = np.flatnonzero(worker_ranks == worker)
            if not len(positions):
                raise RuntimeError(f"Dynamic rollout worker {worker} received no jobs")
            starts = [float(worker_started[position]) for position in positions]
            finishes = [float(worker_finished[position]) for position in positions]
            worker_generation.append(max(finishes) - min(starts))
            worker_finish.append(max(finishes) - dispatched_at)

        output.reorder(torch.from_numpy(np.argsort(indices)))
        if not torch.equal(output.batch["prompts"], batch.batch["input_ids"]):
            raise RuntimeError("Dynamic rollout outputs did not match the original prompt order")
        responses = output.batch["responses"]
        response_lengths = output.batch["attention_mask"][:, -responses.shape[1] :].sum(dim=-1).tolist()
        self.history.observe(prompt_lengths, response_lengths)
        schedule_s = dispatched_at - started_at + perf_counter() - received_at
        record = {
            "policy": self.policy,
            "seed": self.seed,
            "step": step,
            "assignment": partitions,
            "queue_groups": groups,
            "worker_job_count": [len(jobs) for jobs in worker_jobs],
            "dynamic_group_size": self.dynamic_group_size,
            "prompt_sha256": sha256(batch.batch["input_ids"].numpy().tobytes()).hexdigest(),
            "response_sha256": sha256(responses.numpy().tobytes()).hexdigest(),
            "prompt_lengths": prompt_lengths,
            "response_lengths": response_lengths,
            "worker_response_tokens": [sum(response_lengths[index] for index in group) for group in partitions],
            "worker_generation_s": worker_generation,
            "worker_finish_s": worker_finish,
            "schedule_s": schedule_s,
        }
        return output, record

    def generate(
        self,
        batch: DataProto,
        generate_sequences: Callable[[DataProto], DataProto],
        step: int,
        dynamic_generate_sequences: Callable[[list[object]], list[DataProto]] | None = None,
    ) -> tuple[DataProto, dict]:
        if self.policy == "dynamic":
            if dynamic_generate_sequences is None:
                raise ValueError("Dynamic rollout policy requires the queue worker method")
            return self._generate_dynamic(batch, dynamic_generate_sequences, step)
        started_at = perf_counter()
        prompt_lengths = batch.batch["attention_mask"].sum(dim=-1).tolist()
        partitions = self._partition(prompt_lengths)
        permutation = np.array([index for partition in partitions for index in partition], dtype=np.int64)
        scheduled = batch.select_idxs(permutation)
        # Draw the seeds before reordering so each logical request keeps the same seed.
        rng = np.random.default_rng([self.seed, step])
        seeds = rng.integers(0, 2**63 - 1, size=len(batch))
        scheduled.non_tensor_batch["rollout_request_index"] = permutation.astype(object)
        scheduled.non_tensor_batch["rollout_request_seed"] = seeds[permutation].astype(object)
        dispatched_at = perf_counter()

        output = generate_sequences(scheduled)

        received_at = perf_counter()
        indices = output.non_tensor_batch.pop("rollout_request_index").astype(np.int64)
        if not np.array_equal(indices, permutation):
            raise RuntimeError("Rollout workers returned a different request order than dispatched")
        worker_started = output.non_tensor_batch.pop("rollout_worker_started_at")
        worker_finished = output.non_tensor_batch.pop("rollout_worker_finished_at")
        chunk_size = len(batch) // self.workers
        worker_generation = [
            float(finish - start)
            for start, finish in zip(worker_started[::chunk_size], worker_finished[::chunk_size], strict=True)
        ]
        worker_finish = [float(finish - dispatched_at) for finish in worker_finished[::chunk_size]]

        output.reorder(torch.from_numpy(np.argsort(indices)))
        if not torch.equal(output.batch["prompts"], batch.batch["input_ids"]):
            raise RuntimeError("Rollout outputs did not match the original prompt order")
        responses = output.batch["responses"]
        response_lengths = output.batch["attention_mask"][:, -responses.shape[1] :].sum(dim=-1).tolist()
        if self.policy in {"history", "tail"}:
            self.history.observe(prompt_lengths, response_lengths)
        schedule_s = dispatched_at - started_at + perf_counter() - received_at

        record = {
            "policy": self.policy,
            "seed": self.seed,
            "step": step,
            "assignment": partitions,
            "prompt_sha256": sha256(batch.batch["input_ids"].numpy().tobytes()).hexdigest(),
            "response_sha256": sha256(responses.numpy().tobytes()).hexdigest(),
            "prompt_lengths": prompt_lengths,
            "response_lengths": response_lengths,
            "worker_response_tokens": [sum(response_lengths[index] for index in group) for group in partitions],
            "worker_generation_s": worker_generation,
            "worker_finish_s": worker_finish,
            "schedule_s": schedule_s,
        }
        return output, record


def compare_rollouts(
    dispatchers: dict[str, RolloutDispatch],
    batch: DataProto,
    generate: Callable[[DataProto], DataProto],
    step: int,
    dynamic_generate: Callable[[list[object]], list[DataProto]] | None = None,
) -> tuple[DataProto, list[dict]]:
    """Time each policy on the same frozen step and return round-robin's training data."""
    policies = tuple(dispatchers)
    if policies == ("round_robin", "history", "tail"):
        orders = COMPARISON_ORDERS
    elif policies == ("round_robin", "dynamic"):
        orders = DYNAMIC_COMPARISON_ORDERS
    else:
        raise ValueError(f"Unsupported rollout comparison set: {policies}")
    order = orders[(step - 1) % len(orders)]
    records = []
    training_output = None
    for position, policy in enumerate(order, start=1):
        start = perf_counter()
        output, record = dispatchers[policy].generate(batch, generate, step, dynamic_generate)
        record["generation_s"] = perf_counter() - start
        record["order"] = position
        records.append(record)
        if policy == "round_robin":
            training_output = output
    assert training_output is not None
    return training_output, records
