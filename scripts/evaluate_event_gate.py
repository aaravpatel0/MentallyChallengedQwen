"""Calibrate an action-change gate on development episodes and replay held-out episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cognitive_weight_lab.event_gate import (
    calibrate_reuse_threshold, periodic_policy, simulate_cache, threshold_policy,
)


def read_episodes(path: Path) -> list[dict]:
    episodes = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    ids = [episode["episode_id"] for episode in episodes]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"episode IDs must be present and unique in {path}")
    for episode in episodes:
        frames = episode["frames"]
        if not frames or any("action" not in frame or "score" not in frame
                             for frame in frames):
            raise ValueError(f"missing action or score in {episode['episode_id']}")
    return episodes


def event_scores(episodes: list[dict], field: str) -> list[float]:
    return [float(frame[field]) for episode in episodes
            for previous, frame in zip(episode["frames"], episode["frames"][1:])
            if frame["action"] != previous["action"]]


def evaluate(dev: list[dict], held_out: list[dict], alpha: float,
             max_period: int = 20) -> dict:
    dev_ids = {episode["episode_id"] for episode in dev}
    if dev_ids & {episode["episode_id"] for episode in held_out}:
        raise ValueError("development and held-out episodes overlap")
    if max_period < 1:
        raise ValueError("max_period must be positive")
    gate_cal = calibrate_reuse_threshold(event_scores(dev, "score"), alpha)
    gate_dev = simulate_cache(dev, threshold_policy(gate_cal["threshold"]))
    selected_period = min(range(1, max_period + 1), key=lambda period: (
        abs(simulate_cache(dev, periodic_policy(period))["query_rate"] -
            gate_dev["query_rate"]), period,
    ))
    safety_matched_period = min(
        (period for period in range(1, max_period + 1)
         if simulate_cache(dev, periodic_policy(period))["missed_critical_events"]
         <= gate_dev["missed_critical_events"]),
        key=lambda period: (simulate_cache(dev, periodic_policy(period))["query_rate"],
                            period),
    )
    results = {
        "calibration": gate_cal,
        "development_gate_query_rate": gate_dev["query_rate"],
        "periodic_baseline_period_selected_on_dev": selected_period,
        "safety_matched_period_selected_on_dev": safety_matched_period,
        "gate": simulate_cache(held_out, threshold_policy(gate_cal["threshold"])),
        "periodic": simulate_cache(held_out, periodic_policy(selected_period)),
        "periodic_safety_matched": simulate_cache(
            held_out, periodic_policy(safety_matched_period)),
        "always_query": simulate_cache(held_out, periodic_policy(1)),
    }
    if all("pixel_score" in frame for episode in dev + held_out
           for frame in episode["frames"]):
        pixel_cal = calibrate_reuse_threshold(event_scores(dev, "pixel_score"), alpha)
        results["pixel_calibration"] = pixel_cal
        results["pixel_difference"] = simulate_cache(
            held_out, threshold_policy(pixel_cal["threshold"], "pixel_score"),
        )
    results["limitations"] = (
        "Oracle refresh isolates gating. Calibration assumes exchangeable positive events; "
        "temporal dependence, distribution shift, and VLM errors are not covered."
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--held-out", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--max-period", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(read_episodes(args.dev), read_episodes(args.held_out),
                      args.alpha, args.max_period)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ("gate", "periodic", "periodic_safety_matched",
                                     "always_query", "pixel_difference")},
                     indent=2))
    for key in ("gate", "periodic", "periodic_safety_matched",
                "pixel_difference", "always_query"):
        if key in result:
            row = result[key]
            print(f"{key}: query_rate={row['query_rate']:.3f}, "
                  f"critical_miss_rate={row['critical_miss_rate']}, "
                  f"wrong_cached_frame_rate={row['wrong_cached_frame_rate']:.3f}")


if __name__ == "__main__":
    main()
