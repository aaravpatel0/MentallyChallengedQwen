from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from cognitive_weight_lab.physical_model import pair_loss, selected_modules
from cognitive_weight_lab.physical_pairs import (
    first_action, generate_pair, optimal_actions, read_pairs, rollout, validate_pair,
    write_splits,
)


class PhysicalPairsTests(unittest.TestCase):
    def test_generated_pairs_have_verified_interventions(self) -> None:
        for seed in range(100, 150):
            pair = generate_pair(seed)
            validate_pair(pair)
            self.assertNotEqual(pair["labels"]["base"], pair["labels"]["causal"])
            self.assertEqual(pair["labels"]["base"], pair["labels"]["nuisance"])
            self.assertEqual(optimal_actions(pair["base"]), [pair["labels"]["base"]])
            self.assertEqual(optimal_actions(pair["causal"]), [pair["labels"]["causal"]])
            for kind in ("base", "causal", "nuisance"):
                result = rollout(pair[kind], first_action)
                self.assertTrue(result["success"])
                self.assertEqual(result["invalid_actions"], 0)

    def test_tied_shortest_steps_are_not_unique(self) -> None:
        scene = {"size": 5, "start": [0, 0], "goal": [1, 1],
                 "blocked": [], "marker_color": "blue"}
        self.assertEqual(optimal_actions(scene), ["1", "2"])

    def test_split_files_are_disjoint_and_reproducible(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            write_splits(output, {"train": 5, "dev": 3, "test": 4}, seed=42)
            first = {name: (output / f"{name}.jsonl").read_bytes()
                     for name in ("train", "dev", "test")}
            ids = [pair["pair_id"] for name in first
                   for pair in read_pairs(output / f"{name}.jsonl")]
            self.assertEqual(len(ids), len(set(ids)))
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["splits"]["test"]["size"], 9)
            write_splits(output, {"train": 5, "dev": 3, "test": 4}, seed=42)
            self.assertEqual(first, {name: (output / f"{name}.jsonl").read_bytes()
                                     for name in first})

    def test_invalid_label_is_rejected(self) -> None:
        pair = generate_pair(40)
        pair["labels"]["causal"] = pair["labels"]["base"]
        with self.assertRaises(ValueError):
            validate_pair(pair)

    def test_pair_loss_and_module_selection(self) -> None:
        logits = torch.randn(3, 4, requires_grad=True)
        labels = {"base": "0", "causal": "1", "nuisance": "0"}
        for mode in ("ordinary", "iasa"):
            loss = pair_loss(logits, labels, mode)
            self.assertTrue(torch.isfinite(loss))
            loss.backward(retain_graph=True)
        self.assertIsNotNone(logits.grad)
        model = torch.nn.Module()
        model.q_proj = torch.nn.Linear(2, 2)
        model.k_proj = torch.nn.Linear(2, 2)
        self.assertEqual(selected_modules(model, ["attention_qk"]), ["k_proj", "q_proj"])
        with self.assertRaises(ValueError):
            selected_modules(model, ["mlp"])


if __name__ == "__main__":
    unittest.main()
