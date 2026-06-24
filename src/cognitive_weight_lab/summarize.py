from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize benchmark JSONL files.")
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", default="results/summary.csv")
    args = parser.parse_args()

    rows = [row for path in args.inputs for row in _read_jsonl(Path(path))]
    summary_rows = _summarize(rows)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "model",
                "suite",
                "category",
                "passed",
                "total",
                "accuracy",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    for row in summary_rows:
        print(
            f"{row['model']} | {row['suite']} | {row['category']}: "
            f"{row['passed']}/{row['total']} ({row['accuracy']})"
        )
    print(f"Wrote summary to: {out}")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        model = _canonical_model(row.get("model_label", row["model"]))
        groups[(model, "all_suites", "all")].append(row)
        groups[(model, "all_suites", row.get("category", "unknown"))].append(row)
        groups[(model, row.get("suite", "unknown"), "all")].append(row)
        groups[(model, row.get("suite", "unknown"), row.get("category", "unknown"))].append(row)

    summary_rows: list[dict[str, object]] = []
    for (model, suite, category), group_rows in sorted(groups.items()):
        passed = sum(1 for row in group_rows if row["passed"])
        total = len(group_rows)
        summary_rows.append(
            {
                "model": model,
                "suite": suite,
                "category": category,
                "passed": passed,
                "total": total,
                "accuracy": f"{passed / total:.3f}",
            }
        )
    return summary_rows


def _canonical_model(model: str) -> str:
    path = Path(model)
    if not path.exists():
        return model.replace("\\", "/")
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


if __name__ == "__main__":
    main()
