"""Choose a predeclared module-group candidate from development-set probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def select_probe(paths: list[Path], max_params: int, min_base: float,
                 min_nuisance: float, primary: str) -> dict:
    if max_params <= 0:
        raise ValueError("max_params must be positive")
    candidates = []
    comparison_key = None
    for path in paths:
        run = json.loads((path / "research_run.json").read_text(encoding="utf-8"))
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        current_key = (
            run["base_model"], run.get("model_commit"), run["mode"],
            run["steps"], run["seed"], run["train_sha256"],
            run.get("rank"), run.get("grad_accum"), run.get("lr"),
            run.get("max_length"), summary["data_sha256"],
            summary.get("pairs"), summary.get("rollout_pairs"),
        )
        if comparison_key is None:
            comparison_key = current_key
        elif current_key != comparison_key:
            raise ValueError("probe runs have different model, recipe, seed, or data")
        if run["trainable_parameters"] > max_params:
            continue
        if summary["base_accuracy"] < min_base or summary["nuisance_accuracy"] < min_nuisance:
            continue
        value = summary[primary]
        if value is None:
            raise ValueError(f"{path} has no {primary}; evaluate with --rollouts")
        candidates.append({
            "path": str(path), "groups": run["groups"],
            "band": run.get("band", "all"),
            "trainable_parameters": run["trainable_parameters"],
            "primary_metric": primary, "primary_score": value,
            "base_accuracy": summary["base_accuracy"],
            "nuisance_accuracy": summary["nuisance_accuracy"],
        })
    if not candidates:
        raise ValueError("no probe meets the declared parameter and guardrail limits")
    return max(candidates, key=lambda row: (
        row["primary_score"], row["nuisance_accuracy"],
        -row["trainable_parameters"], row["path"],
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, action="append", required=True,
                        help="directory containing research_run.json and summary.json")
    parser.add_argument("--max-params", type=int, required=True)
    parser.add_argument("--min-base", type=float, default=0.0)
    parser.add_argument("--min-nuisance", type=float, default=0.0)
    parser.add_argument("--primary", choices=["causal_pair_accuracy",
                                              "causal_rollout_success"],
                        default="causal_pair_accuracy")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    chosen = select_probe(args.probe, args.max_params, args.min_base,
                          args.min_nuisance, args.primary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"selection": chosen, "candidates":
                                      [str(path) for path in args.probe]}, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(chosen, indent=2))


if __name__ == "__main__":
    main()
