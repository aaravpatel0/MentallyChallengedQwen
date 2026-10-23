from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from cognitive_weight_lab.event_features import (
    fit_linear_gate, image_pair_features, predict_gate,
)


class EventFeatureTests(unittest.TestCase):
    def test_image_difference_features(self) -> None:
        black = Image.new("RGB", (40, 40), "black")
        white = Image.new("RGB", (40, 40), "white")
        same = image_pair_features(black, black)
        changed = image_pair_features(black, white)
        self.assertEqual(len(same), 8)
        self.assertEqual(same[0], 0)
        self.assertGreater(changed[0], 0.9)

    def test_linear_gate_separates_simple_events(self) -> None:
        features = np.array([[0, 0], [0.1, 0.1], [0.2, 0],
                             [0.8, 1], [0.9, 0.9], [1, 0.8]])
        labels = np.array([0, 0, 0, 1, 1, 1])
        model = fit_linear_gate(features, labels, steps=500)
        scores = predict_gate(model, features)
        self.assertGreater(scores[3:].min(), scores[:3].max())


if __name__ == "__main__":
    unittest.main()
