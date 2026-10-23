from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.select_physical_modules import select_probe


class SelectionTests(unittest.TestCase):
    def test_budget_and_guardrails(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            paths = []
            for name, params, score, nuisance in (
                ("a", 200, 0.7, 0.8), ("b", 100, 0.6, 0.9),
                ("c", 50, 0.9, 0.4),
            ):
                path = Path(temporary) / name
                path.mkdir()
                run = {"base_model": "tiny", "mode": "iasa", "steps": 10,
                       "seed": 1, "train_sha256": "train", "groups": [name],
                       "trainable_parameters": params}
                summary = {"data_sha256": "dev", "base_accuracy": 0.8,
                           "nuisance_accuracy": nuisance,
                           "causal_pair_accuracy": score}
                (path / "research_run.json").write_text(json.dumps(run))
                (path / "summary.json").write_text(json.dumps(summary))
                paths.append(path)
            result = select_probe(paths, max_params=150, min_base=0.7,
                                  min_nuisance=0.7, primary="causal_pair_accuracy")
            self.assertEqual(result["groups"], ["b"])

    def test_mismatched_data_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            paths = []
            for index in range(2):
                path = Path(temporary) / str(index)
                path.mkdir()
                run = {"base_model": "tiny", "mode": "iasa", "steps": 10,
                       "seed": 1, "train_sha256": str(index), "groups": ["mlp"],
                       "trainable_parameters": 20}
                summary = {"data_sha256": "dev", "base_accuracy": 1.0,
                           "nuisance_accuracy": 1.0,
                           "causal_pair_accuracy": 1.0}
                (path / "research_run.json").write_text(json.dumps(run))
                (path / "summary.json").write_text(json.dumps(summary))
                paths.append(path)
            with self.assertRaises(ValueError):
                select_probe(paths, 50, 0, 0, "causal_pair_accuracy")


if __name__ == "__main__":
    unittest.main()
