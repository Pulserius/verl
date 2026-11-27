"""Equal-count rollout assignment shared by live dispatch and trace replay."""

from collections import defaultdict
from collections.abc import Sequence


def assign_by_cost(
    estimates: Sequence[float], workers: int, *, response_estimates: Sequence[float] | None = None
) -> list[list[int]]:
    """Assign largest costs first, optionally accounting for the longest response on each worker."""
    if workers < 1:
        raise ValueError("workers must be positive")
    if response_estimates is not None and len(response_estimates) != len(estimates):
        raise ValueError("Every request must have one estimated response length")
    batch_size, extra = divmod(len(estimates), workers)
    remaining = [batch_size + (worker < extra) for worker in range(workers)]
    predicted_load = [0.0] * workers
    longest_response = [0.0] * workers
    partitions: list[list[int]] = [[] for _ in range(workers)]
    for index in sorted(range(len(estimates)), key=estimates.__getitem__, reverse=True):
        available = (worker for worker in range(workers) if remaining[worker])
        if response_estimates is None:
            worker = min(available, key=predicted_load.__getitem__)
        else:
            response = response_estimates[index]
            # With six requests per GPU, this makes the longest answer comparable to the total load.
            worker = min(
                available,
                key=lambda rank, cost=estimates[index], response=response: (
                    predicted_load[rank] + cost + 4.0 * max(longest_response[rank], response)
                ),
            )
            longest_response[worker] = max(longest_response[worker], response)
        predicted_load[worker] += estimates[index]
        partitions[worker].append(index)
        remaining[worker] -= 1
    # Keep the original order within each worker's chunk.
    return [sorted(partition) for partition in partitions]


class ResponseLengthHistory:
    """Estimate response tokens from completed batches in 16-token prompt buckets."""

    def __init__(self) -> None:
        self._tokens_by_bucket: dict[int, int] = defaultdict(int)
        self._count_by_bucket: dict[int, int] = defaultdict(int)
        self._tokens = 0
        self._count = 0

    def predict(self, prompt_tokens: int) -> float:
        bucket = prompt_tokens // 16
        count = self._count_by_bucket.get(bucket, 0)
        if count:
            return self._tokens_by_bucket[bucket] / count
        return self._tokens / self._count if self._count else 0.0

    def observe(self, prompts: list[int], responses: list[int]) -> None:
        for prompt_tokens, response_tokens in zip(prompts, responses, strict=True):
            bucket = prompt_tokens // 16
            self._tokens_by_bucket[bucket] += response_tokens
            self._count_by_bucket[bucket] += 1
            self._tokens += response_tokens
            self._count += 1
