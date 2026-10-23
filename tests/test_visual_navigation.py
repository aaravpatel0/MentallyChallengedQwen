from __future__ import annotations

import unittest

from cognitive_weight_lab.physical_pairs import generate_pair
from cognitive_weight_lab.visual_navigation import (
    observe, parse_map, perception_planner, render_map, run_episode,
)


class VisualNavigationTests(unittest.TestCase):
    def test_partial_observation_and_palette_roundtrip(self) -> None:
        pair = generate_pair(4, size=9, obstacle_rate=0.2)
        scene = pair["base"]
        observation = observe(scene, [scene["start"]], radius=1)
        self.assertTrue(any("?" in row for row in observation))
        for palette in ("day", "dusk"):
            image = render_map(observation, palette)
            self.assertEqual(parse_map(image), observation)
            self.assertEqual(perception_planner(image, scene["goal"]),
                             perception_planner(render_map(observation, "day"),
                                                scene["goal"]))

    def test_closed_loop_planner(self) -> None:
        for seed in range(10):
            pair = generate_pair(seed, size=9, obstacle_rate=0.2)
            for kind in ("base", "causal"):
                result = run_episode(pair[kind], perception_planner, "dusk")
                self.assertTrue(result["success"])
                self.assertEqual(result["collisions"], 0)


if __name__ == "__main__":
    unittest.main()
