"""Index a pinned image-only CausalPhys subset without fetching the 6.9 GB corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


REPO = "haorentang/causalphys"
SUBSET = "Goal_orientation/behaviour_selection"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def index_subset(files: list[str], fetch_annotation, limit: int) -> list[dict]:
    """Select only annotations whose referenced image exists in the pinned repo."""
    if limit < 1:
        raise ValueError("limit must be positive")
    available = set(files)
    prefix = f"{SUBSET}/annotations/"
    records = []
    for annotation_path in sorted(path for path in files
                                  if path.startswith(prefix) and path.endswith(".json")):
        content = fetch_annotation(annotation_path)
        annotation = json.loads(content)
        media_names = ([annotation["path"]] if "path" in annotation else
                       annotation.get("paths", []))
        if len(media_names) != 1 or Path(media_names[0]).suffix.lower() not in IMAGE_SUFFIXES:
            continue
        image_path = f"{SUBSET}/data/{media_names[0]}"
        if image_path not in available:
            continue
        records.append({
            "id": annotation["id"], "annotation_path": annotation_path,
            "image_path": image_path, "question": annotation["question"],
            "answer": annotation["ground_truth_answer"],
            "category": annotation.get("category"),
            "sub_category": annotation.get("sub_category"),
            "annotation_sha256": hashlib.sha256(content).hexdigest(),
        })
        if len(records) == limit:
            break
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--revision", help="Exact dataset commit; default resolves current main")
    parser.add_argument("--download-images", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    api = HfApi()
    commit = api.dataset_info(REPO, revision=args.revision).sha
    files = api.list_repo_files(REPO, repo_type="dataset", revision=commit)

    def fetch_annotation(path: str) -> bytes:
        cached = hf_hub_download(REPO, path, repo_type="dataset", revision=commit)
        return Path(cached).read_bytes()

    rows = index_subset(files, fetch_annotation, args.limit)
    if len(rows) < args.limit:
        parser.error(f"found only {len(rows)} image-grounded records")
    if args.download_images:
        for row in rows:
            hf_hub_download(REPO, row["image_path"], repo_type="dataset",
                            revision=commit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
                           encoding="utf-8")
    metadata = {
        "source": f"https://huggingface.co/datasets/{REPO}",
        "license": "apache-2.0", "commit": commit, "subset": SUBSET,
        "count": len(rows), "images_cached": args.download_images,
        "scope": "Convenience index only; not a validated evaluation split.",
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
