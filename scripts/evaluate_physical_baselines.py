"""Evaluate deterministic non-LLM policies on the physical-pair dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from cognitive_weight_lab.physical_pairs import (
    ACTION_DELTAS, first_action, read_pairs, rollout, step,
)


def greedy_action(scene: dict) -> str:
    """Choose a valid move minimizing Manhattan distance, without path search."""
    goal_x, goal_y = scene["goal"]
    options = []
    for action in ACTION_DELTAS:
        next_scene, valid = step(scene, action)
        if valid:
            x, y = next_scene["start"]
            options.append((abs(x - goal_x) + abs(y - goal_y), action))
    return min(options)[1] if options else "0"


POLICIES = {"oracle": first_action, "greedy": greedy_action}


def evaluate(pairs: list[dict], policy_name: str, rollout_count: int) -> tuple[list[dict], dict]:
    if policy_name not in POLICIES:
        raise ValueError(f"unknown policy: {policy_name}")
    if rollout_count < 0:
        raise ValueError("rollout_count must be non-negative")
    policy = POLICIES[policy_name]
    rows = []
    started = time.monotonic()
    for index, pair in enumerate(pairs):
        predicted = {kind: policy(pair[kind]) for kind in ("base", "causal", "nuisance")}
        correct = {kind: predicted[kind] == pair["labels"][kind]
                   for kind in predicted}
        row = {
            "pair_id": pair["pair_id"], "predicted": predicted,
            "labels": pair["labels"], "correct": correct,
            "causal_pair_correct": correct["base"] and correct["causal"],
            "causal_changed": predicted["base"] != predicted["causal"],
            "nuisance_stable": predicted["base"] == predicted["nuisance"],
        }
        if index < rollout_count:
            for kind in ("base", "causal"):
                row[f"{kind}_rollout"] = rollout(pair[kind], policy)
        rows.append(row)
    rolled = [row for row in rows if "base_rollout" in row]
    mean = lambda values: sum(values) / len(values) if values else None
    summary = {
        "model": f"non-llm/{policy_name}", "pairs": len(rows),
        "rollout_pairs": len(rolled),
        "base_accuracy": mean([row["correct"]["base"] for row in rows]),
        "causal_accuracy": mean([row["correct"]["causal"] for row in rows]),
        "nuisance_accuracy": mean([row["correct"]["nuisance"] for row in rows]),
        "causal_pair_accuracy": mean([row["causal_pair_correct"] for row in rows]),
        "causal_change_rate": mean([row["causal_changed"] for row in rows]),
        "nuisance_stability": mean([row["nuisance_stable"] for row in rows]),
        "base_rollout_success": mean([row["base_rollout"]["success"] for row in rolled]),
        "causal_rollout_success": mean([row["causal_rollout"]["success"] for row in rolled]),
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/physical_pairs_v2/test.jsonl"))
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--rollouts", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs = read_pairs(args.data)
    rows, summary = evaluate(pairs, args.policy, args.rollouts)
    summary["data"] = str(args.data)
    summary["data_sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8",
    )
    (args.output / "predictions.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
