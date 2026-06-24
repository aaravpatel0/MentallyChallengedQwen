from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare benchmark summaries against a baseline model.")
    parser.add_argument("--summary", required=True)
    parser.add_argument("--baseline", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--out", default="results/comparison.csv")
    args = parser.parse_args()

    rows = _read_csv(Path(args.summary))
    comparisons = compare(rows, args.baseline)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "suite",
                "category",
                "model",
                "passed",
                "total",
                "accuracy",
                "baseline_accuracy",
                "delta",
                "result",
            ],
        )
        writer.writeheader()
        writer.writerows(comparisons)

    for row in comparisons:
        if row["result"] == "win":
            print(
                f"WIN {row['suite']} / {row['category']}: {row['model']} "
                f"{row['accuracy']} vs baseline {row['baseline_accuracy']}"
            )
    print(f"Wrote comparison to: {out}")


def compare(rows: list[dict[str, str]], baseline: str) -> list[dict[str, object]]:
    baselines: dict[tuple[str, str], float] = {}
    for row in rows:
        if row["model"] == baseline:
            baselines[(row["suite"], row["category"])] = float(row["accuracy"])

    comparisons: list[dict[str, object]] = []
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["suite"], row["category"])].append(row)

    for (suite, category), group in sorted(grouped.items()):
        baseline_accuracy = baselines.get((suite, category))
        if baseline_accuracy is None:
            continue
        for row in sorted(group, key=lambda value: (-float(value["accuracy"]), value["model"])):
            if row["model"] == baseline:
                continue
            accuracy = float(row["accuracy"])
            delta = accuracy - baseline_accuracy
            comparisons.append(
                {
                    "suite": suite,
                    "category": category,
                    "model": row["model"],
                    "passed": row["passed"],
                    "total": row["total"],
                    "accuracy": f"{accuracy:.3f}",
                    "baseline_accuracy": f"{baseline_accuracy:.3f}",
                    "delta": f"{delta:+.3f}",
                    "result": "win" if delta > 0 else "tie" if delta == 0 else "loss",
                }
            )
    return comparisons


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


if __name__ == "__main__":
    main()
