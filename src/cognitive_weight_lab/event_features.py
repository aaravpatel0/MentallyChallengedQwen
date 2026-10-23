"""Small image-difference gate for offline event-trigger experiments."""

from __future__ import annotations

import numpy as np
from PIL import Image


def image_pair_features(before: Image.Image, after: Image.Image) -> np.ndarray:
    """Eight inexpensive global/spatial features from two downsampled frames."""
    a = np.asarray(before.convert("RGB").resize((64, 64)), dtype=np.float32) / 255
    b = np.asarray(after.convert("RGB").resize((64, 64)), dtype=np.float32) / 255
    diff = np.abs(a - b)
    gray_a = a.mean(axis=2)
    gray_b = b.mean(axis=2)
    gray_diff = np.abs(gray_a - gray_b)
    blocks = diff.reshape(4, 16, 4, 16, 3).mean(axis=(1, 3, 4))
    hist_a = np.histogram(gray_a, bins=16, range=(0, 1), density=True)[0]
    hist_b = np.histogram(gray_b, bins=16, range=(0, 1), density=True)[0]
    return np.array([
        diff.mean(), np.quantile(diff, 0.95),
        np.abs(np.diff(gray_a, axis=0) - np.diff(gray_b, axis=0)).mean(),
        np.abs(np.diff(gray_a, axis=1) - np.diff(gray_b, axis=1)).mean(),
        blocks.max(), gray_diff[16:48, 16:48].mean(),
        np.abs(hist_a - hist_b).sum() / 32,
        abs(gray_a.mean() - gray_b.mean()),
    ], dtype=np.float64)


def fit_linear_gate(features: np.ndarray, labels: np.ndarray,
                    steps: int = 2000, learning_rate: float = 0.1,
                    l2: float = 0.01) -> dict:
    """Fit a class-balanced logistic gate using only training transitions."""
    features = np.asarray(features, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    if features.ndim != 2 or len(features) != len(labels) or len(features) < 2:
        raise ValueError("features must be an NxD matrix aligned with labels")
    positives = int(labels.sum())
    if positives == 0 or positives == len(labels) or not np.isin(labels, [0, 1]).all():
        raise ValueError("training needs both binary classes")
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1
    x = (features - mean) / scale
    weights = np.zeros(x.shape[1], dtype=np.float64)
    bias = 0.0
    sample_weight = np.where(labels == 1, len(labels) / (2 * positives),
                             len(labels) / (2 * (len(labels) - positives)))
    for _ in range(steps):
        logits = np.clip(x @ weights + bias, -30, 30)
        probability = 1 / (1 + np.exp(-logits))
        error = sample_weight * (probability - labels)
        weights -= learning_rate * (x.T @ error / len(labels) + l2 * weights)
        bias -= learning_rate * error.mean()
    return {"mean": mean.tolist(), "scale": scale.tolist(),
            "weights": weights.tolist(), "bias": bias,
            "positive_training_transitions": positives,
            "negative_training_transitions": len(labels) - positives}


def predict_gate(model: dict, features: np.ndarray) -> np.ndarray:
    x = (np.asarray(features, dtype=np.float64) - model["mean"]) / model["scale"]
    logits = np.clip(x @ model["weights"] + model["bias"], -30, 30)
    return 1 / (1 + np.exp(-logits))
