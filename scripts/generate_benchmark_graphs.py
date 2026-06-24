from __future__ import annotations

import argparse
import csv
from pathlib import Path


PALETTE = {
    "baseline": "#3b4252",
    "win": "#2f855a",
    "loss": "#c53030",
    "tie": "#718096",
    "bar": "#4c78a8",
    "bar_alt": "#f58518",
    "grid": "#e2e8f0",
    "text": "#1a202c",
    "muted": "#4a5568",
    "bg": "#ffffff",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SVG benchmark graphs from summary CSVs.")
    parser.add_argument("--summary", default="results/disorder-summary-s2_0-all4.csv")
    parser.add_argument("--comparison", default="results/disorder-comparison-s2_0-all4.csv")
    parser.add_argument("--out-dir", default="docs/benchmark-graphs")
    args = parser.parse_args()

    summary = _read_csv(Path(args.summary))
    comparison = _read_csv(Path(args.comparison))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _write_overall_accuracy(summary, out_dir / "overall_accuracy.svg")
    _write_suite_accuracy(summary, out_dir / "suite_accuracy.svg")
    _write_category_heatmap(summary, out_dir / "category_heatmap.svg")
    _write_baseline_delta(comparison, out_dir / "baseline_delta.svg")
    _write_index(out_dir, Path(args.summary), Path(args.comparison))
    print(f"Wrote benchmark graphs to: {out_dir}")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_overall_accuracy(rows: list[dict[str, str]], path: Path) -> None:
    data = [
        (row["model"], float(row["accuracy"]))
        for row in rows
        if row["suite"] == "all_suites" and row["category"] == "all"
    ]
    data.sort(key=lambda item: (-item[1], item[0]))
    path.write_text(_bar_chart("Overall Accuracy Across Custom Suites", data), encoding="utf-8")


def _write_suite_accuracy(rows: list[dict[str, str]], path: Path) -> None:
    suites = sorted(
        {row["suite"] for row in rows if row["suite"] != "all_suites" and row["category"] == "all"}
    )
    models = _top_models(rows, limit=8)
    grouped: list[tuple[str, list[tuple[str, float]]]] = []
    for suite in suites:
        values = [
            (_short_model(row["model"]), float(row["accuracy"]))
            for row in rows
            if row["suite"] == suite and row["category"] == "all" and row["model"] in models
        ]
        values.sort(key=lambda item: item[0])
        grouped.append((suite, values))
    path.write_text(_grouped_bar_chart("Suite Accuracy By Top Models", grouped), encoding="utf-8")


def _write_category_heatmap(rows: list[dict[str, str]], path: Path) -> None:
    models = _top_models(rows, limit=10)
    categories = sorted(
        {
            row["category"]
            for row in rows
            if row["suite"] == "all_suites" and row["category"] != "all" and row["model"] in models
        }
    )
    values = {
        (row["model"], row["category"]): float(row["accuracy"])
        for row in rows
        if row["suite"] == "all_suites" and row["category"] != "all" and row["model"] in models
    }
    path.write_text(_heatmap("Category Accuracy Heatmap", models, categories, values), encoding="utf-8")


def _write_baseline_delta(rows: list[dict[str, str]], path: Path) -> None:
    data = [
        (f"{_short_model(row['model'])} / {row['category']}", float(row["delta"]))
        for row in rows
        if row["suite"] == "all_suites" and row["category"] != "all"
    ]
    data.sort(key=lambda item: abs(item[1]), reverse=True)
    path.write_text(_delta_chart("Largest Category Deltas Vs Baseline", data[:24]), encoding="utf-8")


def _write_index(out_dir: Path, summary_path: Path, comparison_path: Path) -> None:
    body = f"""# Benchmark Graphs

Generated from `{summary_path.as_posix()}` and
`{comparison_path.as_posix()}`.

- [Overall accuracy](overall_accuracy.svg)
- [Suite accuracy](suite_accuracy.svg)
- [Category heatmap](category_heatmap.svg)
- [Baseline deltas](baseline_delta.svg)
"""
    (out_dir / "README.md").write_text(body, encoding="utf-8")


def _top_models(rows: list[dict[str, str]], limit: int) -> list[str]:
    ranked = [
        (row["model"], float(row["accuracy"]))
        for row in rows
        if row["suite"] == "all_suites" and row["category"] == "all"
    ]
    ranked.sort(key=lambda item: (-item[1], item[0]))
    baseline = "Qwen/Qwen2.5-3B-Instruct"
    models = [model for model, _ in ranked[:limit]]
    if baseline not in models:
        models = [baseline, *models[:-1]]
    return models


def _bar_chart(title: str, data: list[tuple[str, float]]) -> str:
    width = 1100
    left = 310
    top = 70
    row_h = 34
    bar_w = 650
    height = top + row_h * len(data) + 40
    parts = [_svg_header(width, height), _title(title, width)]
    for idx, (label, value) in enumerate(data):
        y = top + idx * row_h
        color = PALETTE["baseline"] if label == "Qwen/Qwen2.5-3B-Instruct" else PALETTE["bar"]
        parts.append(_text(left - 12, y + 20, _short_model(label), anchor="end", size=13))
        parts.append(_rect(left, y + 6, bar_w * value, 20, color))
        parts.append(_text(left + bar_w * value + 8, y + 21, f"{value:.3f}", size=13))
    parts.append("</svg>")
    return "\n".join(parts)


def _grouped_bar_chart(title: str, groups: list[tuple[str, list[tuple[str, float]]]]) -> str:
    width = 1180
    left = 210
    top = 80
    bar_w = 570
    row_h = 25
    group_gap = 38
    height = top + sum(len(values) * row_h + group_gap for _, values in groups) + 30
    parts = [_svg_header(width, height), _title(title, width)]
    y = top
    for suite, values in groups:
        parts.append(_text(24, y + 17, suite, size=15, weight="700"))
        for label, value in values:
            color = PALETTE["baseline"] if label == "Qwen2.5-3B" else PALETTE["bar_alt"]
            parts.append(_text(left - 10, y + 17, label, anchor="end", size=12))
            parts.append(_rect(left, y + 5, bar_w * value, 15, color))
            parts.append(_text(left + bar_w * value + 8, y + 18, f"{value:.3f}", size=12))
            y += row_h
        y += group_gap
    parts.append("</svg>")
    return "\n".join(parts)


def _heatmap(
    title: str,
    models: list[str],
    categories: list[str],
    values: dict[tuple[str, str], float],
) -> str:
    cell_w = 74
    cell_h = 32
    left = 260
    top = 130
    width = left + cell_w * len(categories) + 30
    height = top + cell_h * len(models) + 50
    parts = [_svg_header(width, height), _title(title, width)]
    for c_idx, category in enumerate(categories):
        x = left + c_idx * cell_w + cell_w / 2
        parts.append(
            f'<text x="{x:.1f}" y="112" text-anchor="start" transform="rotate(-35 {x:.1f} 112)" '
            f'font-size="11" fill="{PALETTE["muted"]}">{_escape(category)}</text>'
        )
    for r_idx, model in enumerate(models):
        y = top + r_idx * cell_h
        parts.append(_text(left - 10, y + 21, _short_model(model), anchor="end", size=12))
        for c_idx, category in enumerate(categories):
            value = values.get((model, category), 0.0)
            color = _heat_color(value)
            x = left + c_idx * cell_w
            parts.append(_rect(x, y, cell_w - 2, cell_h - 2, color))
            parts.append(_text(x + cell_w / 2, y + 20, f"{value:.2f}", anchor="middle", size=11))
    parts.append("</svg>")
    return "\n".join(parts)


def _delta_chart(title: str, data: list[tuple[str, float]]) -> str:
    width = 1200
    left = 420
    center = 620
    top = 75
    row_h = 27
    scale = 1150
    height = top + row_h * len(data) + 40
    parts = [_svg_header(width, height), _title(title, width)]
    parts.append(_line(center, top - 10, center, height - 30, PALETTE["grid"]))
    for idx, (label, delta) in enumerate(data):
        y = top + idx * row_h
        x = center if delta >= 0 else center + delta * scale
        w = abs(delta) * scale
        color = PALETTE["win"] if delta > 0 else PALETTE["loss"] if delta < 0 else PALETTE["tie"]
        parts.append(_text(left - 12, y + 18, label, anchor="end", size=11))
        parts.append(_rect(x, y + 6, w, 16, color))
        label_x = center + (w + 8 if delta >= 0 else -w - 8)
        label_anchor = "start" if delta >= 0 else "end"
        parts.append(_text(label_x, y + 19, f"{delta:+.3f}", anchor=label_anchor, size=11))
    parts.append("</svg>")
    return "\n".join(parts)


def _svg_header(width: int, height: int) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
        f'<rect width="100%" height="100%" fill="{PALETTE["bg"]}"/>'
    )


def _title(title: str, width: int) -> str:
    return _text(width / 2, 34, title, anchor="middle", size=22, weight="700")


def _rect(x: float, y: float, width: float, height: float, fill: str) -> str:
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(0, width):.1f}" height="{height:.1f}" fill="{fill}"/>'


def _line(x1: float, y1: float, x2: float, y2: float, stroke: str) -> str:
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="2"/>'


def _text(
    x: float,
    y: float,
    value: str,
    *,
    anchor: str = "start",
    size: int = 12,
    weight: str = "400",
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
        f'font-family="Segoe UI, Arial, sans-serif" font-size="{size}" '
        f'font-weight="{weight}" fill="{PALETTE["text"]}">{_escape(value)}</text>'
    )


def _heat_color(value: float) -> str:
    red = int(245 - value * 120)
    green = int(247 - value * 35)
    blue = int(250 - value * 145)
    return f"#{red:02x}{green:02x}{blue:02x}"


def _short_model(model: str) -> str:
    if model == "Qwen/Qwen2.5-3B-Instruct":
        return "Qwen2.5-3B"
    name = model.replace("\\", "/").split("/")[-1]
    return (
        name.replace("qwen2.5-3b-", "")
        .replace("-like-s2_0", "")
        .replace("-like", "")
        .replace("_", "-")
    )


def _escape(value: str) -> str:
    return (
        value.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


if __name__ == "__main__":
    main()
