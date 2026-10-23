from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.compare_physical_runs import compare


class CompareTests(unittest.TestCase):
    def test_paired_difference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            paths = []
            for name, values in (("baseline", [False, True, False, True]),
                                 ("candidate", [True, True, True, True])):
                path = Path(temporary) / name
                path.mkdir()
                (path / "summary.json").write_text(json.dumps({
                    "data_sha256": "same", "model": "test-model", "model_commit": "abc",
                }))
                rows = [{"pair_id": f"p{i}", "causal_pair_correct": value}
                        for i, value in enumerate(values)]
                (path / "predictions.jsonl").write_text(
                    "".join(json.dumps(row) + "\n" for row in rows))
                paths.append(path)
            result = compare(*paths, "causal_pair_correct", bootstraps=200, seed=3)
            self.assertEqual(result["candidate_minus_baseline"], 0.5)
            self.assertEqual(result["scenario_count"], 4)
            self.assertLessEqual(result["scenario_bootstrap_ci95"][0], 0.5)


if __name__ == "__main__":
    unittest.main()
