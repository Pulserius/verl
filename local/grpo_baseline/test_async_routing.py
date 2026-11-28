import unittest

from async_routing import AsyncRoutingState


class AsyncRoutingStateTest(unittest.TestCase):
    def test_least_requests_matches_cumulative_assignment(self):
        state = AsyncRoutingState(4, "least_requests")
        assignments = [state.assign(100, budget).server_index for budget in (512, 32, 32, 32, 32, 32, 32, 32)]
        self.assertEqual(assignments, [0, 1, 2, 3, 0, 1, 2, 3])

    def test_predicted_work_reduces_skew_for_mixed_budgets(self):
        budgets = (512, 32, 32, 32)
        least = AsyncRoutingState(2, "least_requests")
        predicted = AsyncRoutingState(2, "predicted_work")
        for budget in budgets:
            least.assign(100, budget)
            predicted.assign(100, budget)

        least_loads = [item["outstanding_seconds"] for item in least.snapshot()]
        predicted_loads = [item["outstanding_seconds"] for item in predicted.snapshot()]
        self.assertLess(max(predicted_loads) - min(predicted_loads), max(least_loads) - min(least_loads))

    def test_completion_releases_pressure_and_updates_feedback(self):
        state = AsyncRoutingState(1, "predicted_work", feedback_alpha=0.5)
        decision = state.assign(80, 64)
        record = state.complete(decision, elapsed_seconds=decision.base_seconds * 2, response_tokens=64)
        snapshot = state.snapshot()[0]
        self.assertEqual(snapshot["active_requests"], 0)
        self.assertAlmostEqual(snapshot["outstanding_seconds"], 0.0)
        self.assertAlmostEqual(snapshot["calibration"], 1.5)
        self.assertEqual(record["response_tokens"], 64)

    def test_sticky_request_can_force_existing_server(self):
        state = AsyncRoutingState(2, "predicted_work")
        decision = state.assign(100, 32, sticky_server_index=1)
        self.assertEqual(decision.server_index, 1)

    def test_invalid_configuration_fails_closed(self):
        with self.assertRaises(ValueError):
            AsyncRoutingState(0, "predicted_work")
        with self.assertRaises(ValueError):
            AsyncRoutingState(2, "unknown")
        with self.assertRaises(ValueError):
            AsyncRoutingState(2, "predicted_work", feedback_alpha=1.1)


if __name__ == "__main__":
    unittest.main()
