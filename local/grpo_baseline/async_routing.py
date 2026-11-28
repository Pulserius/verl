"""Pressure-aware routing state for the asynchronous rollout prototype.

The implementation is deliberately independent of Ray and vLLM so its state
transitions can be unit-tested and explained without a GPU runtime.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

ROUTING_POLICIES = ("least_requests", "predicted_work")


@dataclass
class ServerPressure:
    """Mutable pressure and feedback state for one async server."""

    server_index: int
    active_requests: int = 0
    total_assigned: int = 0
    outstanding_seconds: float = 0.0
    calibration: float = 1.0


@dataclass(frozen=True)
class RouteDecision:
    """Accounting token returned when one generation call is admitted."""

    server_index: int
    prompt_tokens: int
    response_budget: int
    base_seconds: float
    predicted_seconds: float
    pre_active_requests: int
    pre_total_assigned: int
    pre_outstanding_seconds: float
    pre_calibration: float


class AsyncRoutingState:
    """Choose a server and track its predicted outstanding completion work.

    ``least_requests`` reproduces the upstream cumulative-assignment objective.
    ``predicted_work`` minimizes projected outstanding service time. The initial
    service-time estimate uses the mean held-out Phase 2 ``sum_and_longest``
    coefficients. A bounded EWMA of observed/requested time calibrates each
    server independently across subsequent requests and steps.
    """

    # Mean of the two held-out Phase 2 sum-and-longest folds. For one request,
    # response_tokens and longest_response are the same quantity.
    PROMPT_SECONDS_PER_TOKEN = 0.0003532859
    RESPONSE_SECONDS_PER_TOKEN = 0.0135882005
    MIN_BASE_SECONDS = 0.001
    MIN_CALIBRATION = 0.25
    MAX_CALIBRATION = 4.0

    def __init__(self, server_count: int, policy: str, feedback_alpha: float = 0.2):
        if server_count < 1:
            raise ValueError("server_count must be positive")
        if policy not in ROUTING_POLICIES:
            raise ValueError(f"Unknown async routing policy: {policy!r}")
        if not 0.0 <= feedback_alpha <= 1.0:
            raise ValueError("feedback_alpha must be in [0, 1]")
        self.policy = policy
        self.feedback_alpha = feedback_alpha
        self.servers = [ServerPressure(server_index=index) for index in range(server_count)]

    @classmethod
    def estimate_base_seconds(cls, prompt_tokens: int, response_budget: int) -> float:
        if prompt_tokens < 0:
            raise ValueError("prompt_tokens must be nonnegative")
        if response_budget < 1:
            raise ValueError("response_budget must be positive")
        return max(
            cls.MIN_BASE_SECONDS,
            cls.PROMPT_SECONDS_PER_TOKEN * prompt_tokens + cls.RESPONSE_SECONDS_PER_TOKEN * response_budget,
        )

    def assign(
        self,
        prompt_tokens: int,
        response_budget: int,
        sticky_server_index: int | None = None,
    ) -> RouteDecision:
        """Admit one request and add its predicted service time to a server."""

        base_seconds = self.estimate_base_seconds(prompt_tokens, response_budget)
        if sticky_server_index is not None:
            if not 0 <= sticky_server_index < len(self.servers):
                raise ValueError("sticky_server_index is out of range")
            server = self.servers[sticky_server_index]
        elif self.policy == "least_requests":
            server = min(self.servers, key=lambda item: (item.total_assigned, item.server_index))
        else:
            server = min(
                self.servers,
                key=lambda item: (
                    item.outstanding_seconds + base_seconds * item.calibration,
                    item.active_requests,
                    item.server_index,
                ),
            )

        predicted_seconds = base_seconds * server.calibration
        decision = RouteDecision(
            server_index=server.server_index,
            prompt_tokens=prompt_tokens,
            response_budget=response_budget,
            base_seconds=base_seconds,
            predicted_seconds=predicted_seconds,
            pre_active_requests=server.active_requests,
            pre_total_assigned=server.total_assigned,
            pre_outstanding_seconds=server.outstanding_seconds,
            pre_calibration=server.calibration,
        )
        server.active_requests += 1
        server.total_assigned += 1
        server.outstanding_seconds += predicted_seconds
        return decision

    def complete(
        self,
        decision: RouteDecision,
        elapsed_seconds: float,
        response_tokens: int,
        success: bool = True,
    ) -> dict[str, float | int | bool]:
        """Release one request and update the server's feedback calibration."""

        if elapsed_seconds < 0:
            raise ValueError("elapsed_seconds must be nonnegative")
        server = self.servers[decision.server_index]
        if server.active_requests < 1:
            raise RuntimeError("Cannot complete a request that is not active")

        server.active_requests -= 1
        server.outstanding_seconds = max(0.0, server.outstanding_seconds - decision.predicted_seconds)
        if success and self.feedback_alpha > 0.0:
            observed_calibration = elapsed_seconds / decision.base_seconds
            observed_calibration = min(
                self.MAX_CALIBRATION,
                max(self.MIN_CALIBRATION, observed_calibration),
            )
            server.calibration = (
                1.0 - self.feedback_alpha
            ) * server.calibration + self.feedback_alpha * observed_calibration

        record = asdict(decision)
        record.update(
            {
                "elapsed_seconds": elapsed_seconds,
                "response_tokens": response_tokens,
                "success": success,
                "post_active_requests": server.active_requests,
                "post_outstanding_seconds": server.outstanding_seconds,
                "post_calibration": server.calibration,
            }
        )
        return record

    def snapshot(self) -> list[dict[str, float | int]]:
        """Return a JSON-serializable copy of all server pressure state."""

        return [asdict(server) for server in self.servers]
