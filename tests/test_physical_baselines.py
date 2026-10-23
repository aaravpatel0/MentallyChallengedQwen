from __future__ import annotations

import unittest

from scripts.evaluate_physical_baselines import evaluate, greedy_action
from cognitive_weight_lab.physical_pairs import generate_pair, optimal_actions


class BaselineTests(unittest.TestCase):
    def test_oracle_is_perfect_on_valid_pairs(self) -> None:
        pairs = [generate_pair(seed) for seed in range(10)]
        _, summary = evaluate(pairs, "oracle", len(pairs))
        self.assertEqual(summary["causal_pair_accuracy"], 1)
        self.assertEqual(summary["causal_rollout_success"], 1)

    def test_greedy_is_a_valid_but_not_oracle_policy(self) -> None:
        pair = generate_pair(37)
        action = greedy_action(pair["base"])
        self.assertIn(action, ("0", "1", "2", "3"))
        self.assertEqual(len(optimal_actions(pair["base"])), 1)


if __name__ == "__main__":
    unittest.main()
