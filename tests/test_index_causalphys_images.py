from __future__ import annotations

import json
import unittest

from scripts.index_causalphys_images import SUBSET, index_subset


class CausalPhysIndexTests(unittest.TestCase):
    def test_indexes_only_available_images(self) -> None:
        files = [
            f"{SUBSET}/annotations/001.json", f"{SUBSET}/data/one.png",
            f"{SUBSET}/annotations/002.json", f"{SUBSET}/data/two.mp4",
            f"{SUBSET}/annotations/003.json",
        ]
        annotations = {
            f"{SUBSET}/annotations/001.json": {"id": "001", "path": "one.png",
                "question": "Where?", "ground_truth_answer": "A"},
            f"{SUBSET}/annotations/002.json": {"id": "002", "paths": ["two.mp4"],
                "question": "When?", "ground_truth_answer": "B"},
            f"{SUBSET}/annotations/003.json": {"id": "003", "path": "missing.png",
                "question": "Who?", "ground_truth_answer": "C"},
        }
        rows = index_subset(files, lambda path: json.dumps(annotations[path]).encode(), 3)
        self.assertEqual([row["id"] for row in rows], ["001"])
        self.assertEqual(rows[0]["image_path"], f"{SUBSET}/data/one.png")


if __name__ == "__main__":
    unittest.main()
