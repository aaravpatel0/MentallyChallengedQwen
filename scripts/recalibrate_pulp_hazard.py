"""Recalibrate cached drone decisions against both action changes and hazard onsets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cognitive_weight_lab.event_gate import (
    calibrate_reuse_threshold, periodic_policy, simulate_cache, threshold_policy,
)
try:
    from scripts.evaluate_event_gate import event_scores
    from scripts.evaluate_pulp_event_gate import hazard_onsets
except ModuleNotFoundError:  # Direct execution from scripts/.
    from evaluate_event_gate import event_scores
    from evaluate_pulp_event_gate import hazard_onsets


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def onset_scores(episodes: list[dict], field: str) -> list[float]:
    return [float(frame[field]) for episode in episodes
            for previous, frame in zip(episode["frames"], episode["frames"][1:])
            if previous["collision"] == 0 and frame["collision"] == 1]


def evaluate_joint(dev: list[dict], test: list[dict], alpha: float) -> dict:
    if {row["location"] for row in dev} & {row["location"] for row in test}:
        raise ValueError("calibration and held-out locations overlap")
    result = {"alpha": alpha, "calibration": {}, "held_out": {}}
    for name, field in (("gate", "score"), ("pixel_difference", "pixel_score")):
        action_cal = calibrate_reuse_threshold(event_scores(dev, field), alpha)
        hazard_cal = calibrate_reuse_threshold(onset_scores(dev, field), alpha)
        threshold = min(action_cal["threshold"], hazard_cal["threshold"])
        policy = threshold_policy(threshold, field)
        result["calibration"][name] = {
            "action_change": action_cal, "collision_onset": hazard_cal,
            "joint_threshold": threshold,
            "development_queries": simulate_cache(dev, policy)["queries"],
        }
        result["held_out"][name] = {
            "cache": simulate_cache(test, policy),
            "collision_onsets": hazard_onsets(test, policy),
        }
    result["held_out"]["always_query"] = {
        "cache": simulate_cache(test, periodic_policy(1)),
        "collision_onsets": hazard_onsets(test, periodic_policy(1)),
    }
    result["limitations"] = (
        "Two marginal event-type bounds require exchangeability within each type. "
        "Location shift, temporal dependence, and VLM errors invalidate a safety guarantee. "
        "This is an optimistic oracle-cache offline proxy."
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    dev = read_rows(args.source / "calibration.jsonl")
    test = read_rows(args.source / "held_out.jsonl")
    report = evaluate_joint(dev, test, args.alpha)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, row in report["held_out"].items():
        cache = row["cache"]
        hazard = row["collision_onsets"]
        print(f"{name}: queries={cache['queries']}/{cache['frames']}, "
              f"action_misses={cache['missed_critical_events']}/"
              f"{cache['critical_events']}, "
              f"hazard_misses={hazard['missed']}/{hazard['onsets']}")


if __name__ == "__main__":
    main()
