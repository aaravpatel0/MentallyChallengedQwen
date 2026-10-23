from __future__ import annotations

import unittest

from cognitive_weight_lab.event_gate import (
    calibrate_reuse_threshold, periodic_policy, simulate_cache, threshold_policy,
)
from scripts.evaluate_event_gate import evaluate


def episodes(prefix: str, count: int) -> list[dict]:
    return [{"episode_id": f"{prefix}-{index}", "frames": [
        {"action": "0", "score": 0.1, "pixel_score": 0.2},
        {"action": "0", "score": 0.1, "pixel_score": 0.9},
        {"action": "1", "score": 0.9, "pixel_score": 0.2},
        {"action": "1", "score": 0.1, "pixel_score": 0.9},
    ]} for index in range(count)]


class EventGateTests(unittest.TestCase):
    def test_calibration_is_conservative_when_few_events(self) -> None:
        scarce = calibrate_reuse_threshold([0.7, 0.8], 0.05)
        self.assertEqual(scarce["threshold"], float("-inf"))
        enough = calibrate_reuse_threshold([0.8] * 19 + [0.9], 0.05)
        self.assertEqual(enough["threshold"], 0.8)
        self.assertLessEqual(enough["exchangeable_marginal_miss_bound"], 0.05)

    def test_cache_replay_counts_missed_action_change(self) -> None:
        data = episodes("a", 1)
        gated = simulate_cache(data, threshold_policy(0.8))
        self.assertEqual(gated["queries"], 2)
        self.assertEqual(gated["missed_critical_events"], 0)
        periodic = simulate_cache(data, periodic_policy(4))
        self.assertEqual(periodic["missed_critical_events"], 1)
        self.assertEqual(periodic["wrong_cached_frames"], 2)

    def test_eval_requires_disjoint_episodes(self) -> None:
        with self.assertRaises(ValueError):
            evaluate(episodes("same", 20), episodes("same", 2), 0.05)

    def test_gate_vs_periodic_on_controlled_events(self) -> None:
        result = evaluate(episodes("dev", 20), episodes("test", 5), 0.05)
        self.assertEqual(result["gate"]["missed_critical_events"], 0)
        self.assertLess(result["gate"]["query_rate"], 1)
        self.assertEqual(result["pixel_difference"]["query_rate"], 1)


if __name__ == "__main__":
    unittest.main()
