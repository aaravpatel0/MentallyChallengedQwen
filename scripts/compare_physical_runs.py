"""Paired per-scenario comparison of two physical-model evaluation runs."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


METRICS = {
    "causal_pair_correct": lambda row: row["causal_pair_correct"],
    "nuisance_correct": lambda row: row["correct"]["nuisance"],
    "base_rollout_success": lambda row: row["base_rollout"]["success"],
    "causal_rollout_success": lambda row: row["causal_rollout"]["success"],
}


def compare(baseline: Path, candidate: Path, metric: str,
            bootstraps: int = 2000, seed: int = 1234) -> dict:
    summaries = [json.loads((path / "summary.json").read_text(encoding="utf-8"))
                 for path in (baseline, candidate)]
    if summaries[0]["data_sha256"] != summaries[1]["data_sha256"]:
        raise ValueError("evaluation runs used different data files")
    if summaries[0]["model"] != summaries[1]["model"] or \
            summaries[0].get("model_commit") != summaries[1].get("model_commit"):
        raise ValueError("evaluation runs used different base models")
    data = []
    for path in (baseline, candidate):
        rows = [json.loads(line) for line in (path / "predictions.jsonl")
                .read_text(encoding="utf-8").splitlines() if line.strip()]
        data.append({row["pair_id"]: row for row in rows})
    if data[0].keys() != data[1].keys():
        raise ValueError("evaluation runs cover different scenario IDs")
    if bootstraps < 100:
        raise ValueError("bootstraps must be at least 100")
    extractor = METRICS[metric]
    differences = [int(extractor(data[1][pair_id])) - int(extractor(data[0][pair_id]))
                   for pair_id in sorted(data[0])]
    estimate = sum(differences) / len(differences)
    rng = random.Random(seed)
    draws = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences)
                   for _ in range(bootstraps))
    return {
        "metric": metric, "baseline": str(baseline), "candidate": str(candidate),
        "scenario_count": len(differences), "candidate_minus_baseline": estimate,
        "scenario_bootstrap_ci95": [draws[int(0.025 * bootstraps)],
                                    draws[min(bootstraps - 1, int(0.975 * bootstraps))]],
        "scope": "One model run per condition; this interval excludes training-seed variance.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--metric", choices=METRICS, default="causal_pair_correct")
    parser.add_argument("--bootstraps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare(args.baseline, args.candidate, args.metric,
                     args.bootstraps, args.seed)
    content = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
