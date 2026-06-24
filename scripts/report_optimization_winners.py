from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Report category winners from comparison CSV.")
    parser.add_argument("--comparison", required=True)
    parser.add_argument("--out", default="results/optimization-winners.csv")
    args = parser.parse_args()

    rows = _read_csv(Path(args.comparison))
    winners = _category_winners(rows)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "suite",
                "category",
                "model",
                "accuracy",
                "baseline_accuracy",
                "delta",
                "passed",
                "total",
            ],
        )
        writer.writeheader()
        writer.writerows(winners)

    for row in winners:
        print(
            f"{row['suite']} / {row['category']}: {row['model']} "
            f"{row['accuracy']} vs {row['baseline_accuracy']} ({row['delta']})"
        )
    print(f"Wrote winners to: {out}")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _category_winners(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["result"] == "win":
            grouped[(row["suite"], row["category"])].append(row)

    winners: list[dict[str, str]] = []
    for key, group in sorted(grouped.items()):
        best = max(group, key=lambda row: (float(row["delta"]), float(row["accuracy"])))
        winners.append(
            {
                "suite": key[0],
                "category": key[1],
                "model": best["model"],
                "accuracy": best["accuracy"],
                "baseline_accuracy": best["baseline_accuracy"],
                "delta": best["delta"],
                "passed": best["passed"],
                "total": best["total"],
            }
        )
    return winners


if __name__ == "__main__":
    main()
