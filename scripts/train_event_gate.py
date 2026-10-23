"""Train a tiny image-change gate and evaluate on held-out NuRisk proxy episodes."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

from cognitive_weight_lab.event_features import (
    fit_linear_gate, image_pair_features, predict_gate,
)
try:
    from scripts.evaluate_event_gate import evaluate
except ModuleNotFoundError:  # Direct execution: Python puts scripts/ on sys.path.
    from evaluate_event_gate import evaluate


def read_source(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def stratified_dev_split(rows: list[dict], seed: int,
                         fraction: float = 1 / 3) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    fit, dev = [], []
    for changing in (True, False):
        group = [row for row in rows if row["has_transition"] == changing]
        rng.shuffle(group)
        count = max(1, round(len(group) * fraction))
        dev.extend(group[:count])
        fit.extend(group[count:])
    if {row["scenario"] for row in fit} & {row["scenario"] for row in dev}:
        raise ValueError("fit and calibration scenarios overlap")
    return fit, dev


def featurize(rows: list[dict], source_root: Path) -> tuple[list[dict], np.ndarray, np.ndarray]:
    episodes = []
    all_features = []
    all_labels = []
    for row in rows:
        if len(row.get("frame_paths", [])) != 5:
            raise ValueError(f"missing images for {row['episode_id']}; rerun with --download-images")
        images = []
        for relative in row["frame_paths"]:
            with Image.open(source_root / relative) as image:
                images.append(image.copy())
        frames = [{"action": row["states"][0], "features": None, "pixel_score": 0.0}]
        for index in range(1, 5):
            features = image_pair_features(images[index - 1], images[index])
            all_features.append(features)
            all_labels.append(int(row["states"][index] != row["states"][index - 1]))
            frames.append({"action": row["states"][index], "features": features,
                           "pixel_score": float(features[0])})
        episodes.append({"episode_id": row["episode_id"], "scenario": row["scenario"],
                         "frames": frames})
    return episodes, np.asarray(all_features), np.asarray(all_labels)


def add_scores(episodes: list[dict], model: dict) -> list[dict]:
    result = []
    for episode in episodes:
        frames = []
        for frame in episode["frames"]:
            score = (float(predict_gate(model, frame["features"][None, :])[0])
                     if frame["features"] is not None else 1.0)
            frames.append({"action": frame["action"], "score": score,
                           "pixel_score": frame["pixel_score"]})
        result.append({"episode_id": episode["episode_id"], "frames": frames})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        default=Path("results/external/nurisk-proximity-v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    source_manifest = json.loads((args.source / "manifest.json").read_text(encoding="utf-8"))
    if not source_manifest["images_downloaded"]:
        parser.error("source images were not downloaded")
    train_rows = read_source(args.source / "train.jsonl")
    validation_rows = read_source(args.source / "validation.jsonl")
    fit_rows, dev_rows = stratified_dev_split(train_rows, args.seed)
    if {row["scenario"] for row in train_rows} & {row["scenario"] for row in validation_rows}:
        parser.error("train and validation scenarios overlap")
    started = time.monotonic()
    fit_episodes, fit_features, fit_labels = featurize(fit_rows, args.source)
    dev_episodes, _, _ = featurize(dev_rows, args.source)
    test_episodes, _, _ = featurize(validation_rows, args.source)
    model = fit_linear_gate(fit_features, fit_labels)
    dev_scored = add_scores(dev_episodes, model)
    test_scored = add_scores(test_episodes, model)
    results = evaluate(dev_scored, test_scored, args.alpha)
    report = {
        "source_commit": source_manifest["source_commit"],
        "proxy_definition": source_manifest["proxy_definition"],
        "fit_episodes": len(fit_rows), "calibration_episodes": len(dev_rows),
        "held_out_episodes": len(validation_rows),
        "fit_positive_transitions": int(fit_labels.sum()),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "results": results,
        "scope": "Preliminary geometric proximity proxy; not real action-change prediction.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "model.json").write_text(json.dumps(model, indent=2) + "\n",
                                             encoding="utf-8")
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n",
                                              encoding="utf-8")
    for name, episodes in (("calibration", dev_scored), ("held_out", test_scored)):
        (args.output / f"{name}.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in episodes),
            encoding="utf-8",
        )
    for name in ("gate", "pixel_difference", "periodic",
                 "periodic_safety_matched", "always_query"):
        values = results[name]
        print(f"{name}: queries={values['queries']}/{values['frames']} "
              f"critical_misses={values['missed_critical_events']}/"
              f"{values['critical_events']} "
              f"wrong_cached_frames={values['wrong_cached_frames']}")
    print(f"report: {args.output / 'report.json'}")


if __name__ == "__main__":
    main()
