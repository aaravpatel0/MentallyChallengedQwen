"""Evaluate image-parser plus frontier planner on partially observed episodes."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from cognitive_weight_lab.physical_pairs import read_pairs
from cognitive_weight_lab.visual_navigation import perception_planner, run_episode


def evaluate(pairs: list[dict], radius: int = 2) -> tuple[list[dict], dict]:
    if radius < 1:
        raise ValueError("radius must be at least one cell")
    started = time.monotonic()
    rows = []
    for pair in pairs:
        outcomes = {
            kind: run_episode(pair[kind], perception_planner,
                              "dusk" if kind == "nuisance" else "day", radius)
            for kind in ("base", "causal", "nuisance")
        }
        rows.append({
            "pair_id": pair["pair_id"], "outcomes": outcomes,
            "causal_first_action_changed": (
                outcomes["base"]["actions"][:1] != outcomes["causal"]["actions"][:1]
            ),
            "nuisance_first_action_stable": (
                outcomes["base"]["actions"][:1] == outcomes["nuisance"]["actions"][:1]
            ),
        })
    mean = lambda values: sum(values) / len(values) if values else None
    summary = {
        "policy": "legend-calibrated-image-parser+frontier-planner",
        "pairs": len(rows), "radius": radius,
        "base_success": mean([row["outcomes"]["base"]["success"] for row in rows]),
        "causal_success": mean([row["outcomes"]["causal"]["success"] for row in rows]),
        "nuisance_success": mean([row["outcomes"]["nuisance"]["success"] for row in rows]),
        "causal_first_action_change": mean([
            row["causal_first_action_changed"] for row in rows]),
        "nuisance_first_action_stability": mean([
            row["nuisance_first_action_stable"] for row in rows]),
        "collisions": sum(outcome["collisions"] for row in rows
                          for outcome in row["outcomes"].values()),
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/physical_pairs_v2/test.jsonl"))
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs = read_pairs(args.data)
    if args.limit:
        pairs = pairs[:args.limit]
    if not pairs:
        parser.error("data file is empty")
    rows, summary = evaluate(pairs, args.radius)
    summary["data"] = str(args.data)
    summary["data_sha256"] = hashlib.sha256(args.data.read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8",
    )
    (args.output / "episodes.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
