from __future__ import annotations

import json
import unittest

from PIL import Image

from cognitive_weight_lab.nurisk_probe import parse_viewer_row, split_composite
from scripts.prepare_nurisk_event_probe import select_balanced


class NuRiskProbeTests(unittest.TestCase):
    def test_parses_proximity_transition(self) -> None:
        item = {"row_idx": 3, "row": {"scenario": "scenario-a",
                "image": {"src": "https://example.org/image", "width": 50, "height": 10},
                "answer": json.dumps({"agent_id": "obstacle-1",
                    "per_timestep_distances": [
                        {"frame": index + 1, "longitudinal": distance, "lateral": 0}
                        for index, distance in enumerate((10, 9, 7, 6, 5))
                    ]})}}
        row = parse_viewer_row(item, 8)
        self.assertEqual(row["states"], ["far", "far", "near", "near", "near"])
        self.assertTrue(row["has_transition"])

    def test_composite_split(self) -> None:
        image = Image.new("RGB", (50, 10), "blue")
        self.assertEqual(len(split_composite(image, 8)), 5)
        self.assertEqual(len(split_composite(Image.new("RGB", (45, 10)), 8)), 5)
        with self.assertRaises(ValueError):
            split_composite(Image.new("RGB", (49, 10)))

    def test_balanced_selection_is_scenario_distinct(self) -> None:
        rows = [{"scenario": name, "row_idx": index, "has_transition": changing}
                for index, (name, changing) in enumerate((
                    ("a", True), ("a", False), ("b", True),
                    ("c", False), ("d", False),
                ))]
        chosen = select_balanced(rows, 2, 1)
        self.assertEqual(len({row["scenario"] for row in chosen}), 3)
        self.assertEqual(sum(row["has_transition"] for row in chosen), 2)


if __name__ == "__main__":
    unittest.main()
