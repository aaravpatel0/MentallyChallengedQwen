"""Stage a small, scenario-disjoint NuRisk five-frame proximity-change probe."""

from __future__ import annotations

import argparse
import io
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfApi
from PIL import Image

from cognitive_weight_lab.nurisk_probe import parse_viewer_row, split_composite

REPO = "Yuan-avs/Nurisk"
EXPECTED_COMMIT = "a1f2eed8daacfa822644550475df631e91127a7f"
API = "https://datasets-server.huggingface.co/rows"


def fetch_candidates(split: str, row_limit: int, near_meters: float) -> tuple[list[dict], int]:
    candidates = []
    incomplete = 0
    for offset in range(0, row_limit, 100):
        query = urllib.parse.urlencode({"dataset": REPO, "config": "default",
                                        "split": split, "offset": offset,
                                        "length": min(100, row_limit - offset)})
        request = urllib.request.Request(f"{API}?{query}", headers={
            "User-Agent": "cognitive-weight-lab-research-probe/0.1",
        })
        with urllib.request.urlopen(request, timeout=60) as response:
            page = json.load(response)
        for item in page["rows"]:
            try:
                candidates.append(parse_viewer_row(item, near_meters))
            except ValueError as error:
                if str(error) != "expected five ordered NuRisk frame distances":
                    raise
                incomplete += 1
    return candidates, incomplete


def select_balanced(candidates: list[dict], positives: int, negatives: int,
                    forbidden_scenarios: set[str] | None = None) -> list[dict]:
    if positives < 1 or negatives < 1:
        raise ValueError("positive and negative targets must be positive")
    used = set(forbidden_scenarios or ())
    selected = []
    for label, target in ((True, positives), (False, negatives)):
        count = 0
        for candidate in candidates:
            if candidate["has_transition"] != label or candidate["scenario"] in used:
                continue
            selected.append(candidate)
            used.add(candidate["scenario"])
            count += 1
            if count == target:
                break
        if count < target:
            raise ValueError(f"only {count}/{target} scenario-distinct {label} episodes")
    return sorted(selected, key=lambda row: row["row_idx"])


def stage_image(item: dict, split: str, output: Path) -> list[str]:
    directory = output / "images" / split / str(item["row_idx"])
    paths = [directory / f"frame-{index}.jpg" for index in range(5)]
    if all(path.is_file() for path in paths):
        return [str(path.relative_to(output)) for path in paths]
    request = urllib.request.Request(item["image_url"], headers={
        "User-Agent": "cognitive-weight-lab-research-probe/0.1",
    })
    with urllib.request.urlopen(request, timeout=90) as response:
        content = response.read()
    frames = split_composite(Image.open(io.BytesIO(content)))
    directory.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames):
        frame.save(paths[index], quality=88)
    return [str(path.relative_to(output)) for path in paths]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-rows", type=int, default=500)
    parser.add_argument("--validation-rows", type=int, default=300)
    parser.add_argument("--train-positive", type=int, default=30)
    parser.add_argument("--train-negative", type=int, default=60)
    parser.add_argument("--validation-positive", type=int, default=15)
    parser.add_argument("--validation-negative", type=int, default=30)
    parser.add_argument("--near-meters", type=float, default=8.0)
    parser.add_argument("--download-images", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.train_rows < 1 or args.validation_rows < 1 or args.workers < 1:
        parser.error("row counts and workers must be positive")
    commit = HfApi().dataset_info(REPO).sha
    if commit != EXPECTED_COMMIT:
        parser.error(f"source commit changed: expected {EXPECTED_COMMIT}, got {commit}")
    train, train_incomplete = fetch_candidates("train", args.train_rows, args.near_meters)
    validation, validation_incomplete = fetch_candidates(
        "validation", args.validation_rows, args.near_meters,
    )
    if any(commit not in row["image_url"] for row in train + validation):
        parser.error("dataset viewer assets do not match the pinned dataset commit")
    held_out = select_balanced(validation, args.validation_positive,
                               args.validation_negative)
    fit_pool = select_balanced(train, args.train_positive, args.train_negative,
                               {row["scenario"] for row in held_out})
    args.output.mkdir(parents=True, exist_ok=True)
    selected = {"train": fit_pool, "validation": held_out}
    if args.download_images:
        for split, items in selected.items():
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                paths = list(executor.map(lambda item: stage_image(item, split, args.output),
                                          items))
            for item, item_paths in zip(items, paths):
                item["frame_paths"] = item_paths
    for split, items in selected.items():
        with (args.output / f"{split}.jsonl").open("w", encoding="utf-8") as output:
            for item in items:
                record = {key: value for key, value in item.items() if key != "image_url"}
                record["frames"] = [{"action": state} for state in item["states"]]
                record["split"] = split
                output.write(json.dumps(record, sort_keys=True) + "\n")
    manifest = {
        "source": f"https://huggingface.co/datasets/{REPO}",
        "source_commit": commit, "license": "mit", "near_meters": args.near_meters,
        "proxy_definition": "near iff Euclidean reported relative distance is below threshold",
        "train": {"scanned": args.train_rows, "complete": len(train),
                  "incomplete": train_incomplete, "selected": len(fit_pool),
                  "changing": sum(row["has_transition"] for row in fit_pool)},
        "validation": {"scanned": args.validation_rows,
                       "complete": len(validation), "incomplete": validation_incomplete,
                       "selected": len(held_out),
                       "changing": sum(row["has_transition"] for row in held_out)},
        "images_downloaded": args.download_images,
        "scope": "Proximity-change proxy, not true action labels or an official NuRisk metric.",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                                encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
