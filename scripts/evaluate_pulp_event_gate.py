"""Evaluate a cheap image gate on real drone sequences with location-held-out splits."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from cognitive_weight_lab.event_features import (
    fit_linear_gate, image_pair_features, predict_gate,
)
from cognitive_weight_lab.event_gate import periodic_policy, threshold_policy
from cognitive_weight_lab.pulp_dronet_probe import load_acquisitions
try:
    from scripts.evaluate_event_gate import evaluate
except ModuleNotFoundError:  # Direct execution: Python puts scripts/ on sys.path.
    from evaluate_event_gate import evaluate

# Declared from location metadata before evaluating held-out image scores.
DEV_LOCATIONS = {"almalabor", "almalabor_outdoor", "gallery"}
TEST_LOCATIONS = {"risorgimento", "risorgimento_outdoor", "micrel"}
EXPECTED_MD5 = "3aefdd526ab291aaa2ac01c0b4c0be47"


def split_acquisitions(episodes: list[dict]) -> dict[str, list[dict]]:
    split = {"fit": [], "calibration": [], "held_out": []}
    for episode in episodes:
        location = episode["location"]
        target = ("held_out" if location in TEST_LOCATIONS else
                  "calibration" if location in DEV_LOCATIONS else "fit")
        split[target].append(episode)
    if any(not group for group in split.values()):
        raise ValueError("each split needs episodes")
    locations = [{episode["location"] for episode in group} for group in split.values()]
    if any(locations[i] & locations[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("location split leaks")
    return split


def featurize(source: zipfile.ZipFile, episodes: list[dict]) -> tuple[list[dict], np.ndarray, np.ndarray]:
    output = []
    features = []
    labels = []
    for episode in episodes:
        scored_frames = []
        previous_image = None
        previous_frame = None
        for frame in episode["frames"]:
            with Image.open(io.BytesIO(source.read(frame["image_zip_path"]))) as raw:
                image = raw.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
            if previous_image is None:
                scored_frames.append({"action": frame["action"],
                                      "collision": frame["collision"],
                                      "features": None, "pixel_score": 0.0})
            else:
                vector = image_pair_features(previous_image, image)
                features.append(vector)
                labels.append(int(frame["action"] != previous_frame["action"]))
                scored_frames.append({"action": frame["action"],
                                      "collision": frame["collision"],
                                      "features": vector,
                                      "pixel_score": float(vector[0])})
            previous_image = image
            previous_frame = frame
        output.append({"episode_id": episode["episode_id"],
                       "location": episode["location"], "frames": scored_frames})
    return output, np.asarray(features), np.asarray(labels)


def score_episodes(episodes: list[dict], model: dict) -> list[dict]:
    result = []
    for episode in episodes:
        frames = []
        for frame in episode["frames"]:
            score = (float(predict_gate(model, frame["features"][None, :])[0])
                     if frame["features"] is not None else 1.0)
            frames.append({"action": frame["action"], "collision": frame["collision"],
                           "score": score, "pixel_score": frame["pixel_score"]})
        result.append({"episode_id": episode["episode_id"],
                       "location": episode["location"], "frames": frames})
    return result


def hazard_onsets(episodes: list[dict], policy) -> dict:
    total = missed = 0
    for episode in episodes:
        frames = episode["frames"]
        for index, (previous, frame) in enumerate(zip(frames, frames[1:]), start=1):
            if previous["collision"] == 0 and frame["collision"] == 1:
                total += 1
                missed += not policy(index, frame)
    return {"onsets": total, "missed": missed,
            "miss_rate": missed / total if total else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    started = time.monotonic()
    checksum = hashlib.md5()
    with args.archive.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            checksum.update(chunk)
    if checksum.hexdigest() != EXPECTED_MD5:
        parser.error("archive MD5 does not match the published Zenodo checksum")
    groups = split_acquisitions(load_acquisitions(args.archive))
    with zipfile.ZipFile(args.archive) as source:
        fit_episodes, fit_features, fit_labels = featurize(source, groups["fit"])
        dev_episodes, _, _ = featurize(source, groups["calibration"])
        test_episodes, _, _ = featurize(source, groups["held_out"])
    model = fit_linear_gate(fit_features, fit_labels)
    dev = score_episodes(dev_episodes, model)
    test = score_episodes(test_episodes, model)
    results = evaluate(dev, test, args.alpha)
    policies = {
        "gate": threshold_policy(results["calibration"]["threshold"]),
        "pixel_difference": threshold_policy(
            results["pixel_calibration"]["threshold"], "pixel_score"),
        "periodic": periodic_policy(results["periodic_baseline_period_selected_on_dev"]),
        "periodic_safety_matched": periodic_policy(
            results["safety_matched_period_selected_on_dev"]),
        "always_query": periodic_policy(1),
    }
    report = {
        "source": "https://zenodo.org/records/13348430",
        "source_archive_md5": checksum.hexdigest(),
        "license": "CC-BY-NC-SA-4.0",
        "split_rule": {"calibration_locations": sorted(DEV_LOCATIONS),
                       "held_out_locations": sorted(TEST_LOCATIONS),
                       "fit_locations": sorted({row["location"] for row in groups["fit"]})},
        "split_episodes": {name: len(group) for name, group in groups.items()},
        "fit_transitions": int(fit_labels.sum()),
        "alpha": args.alpha,
        "results": results,
        "collision_onsets": {name: hazard_onsets(test, policy)
                             for name, policy in policies.items()},
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "limitations": "Offline pilot-command proxy with oracle refresh; not VLM or flight safety.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "model.json").write_text(json.dumps(model, indent=2) + "\n",
                                             encoding="utf-8")
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n",
                                              encoding="utf-8")
    for name, episodes in (("calibration", dev), ("held_out", test)):
        with (args.output / f"{name}.jsonl").open("w", encoding="utf-8") as output:
            for episode in episodes:
                output.write(json.dumps(episode) + "\n")
    for name in policies:
        row = results[name]
        onset = report["collision_onsets"][name]
        print(f"{name}: queries={row['queries']}/{row['frames']}, "
              f"action_misses={row['missed_critical_events']}/{row['critical_events']}, "
              f"hazard_misses={onset['missed']}/{onset['onsets']}")
    print(f"report: {args.output / 'report.json'}")


if __name__ == "__main__":
    main()
