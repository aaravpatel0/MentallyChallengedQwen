"""Read original PULP-Dronet v3 flight sequences without extracting the archive.

The yaw unit is unclear in the published materials and actual archive values.
Do not use labels_partitioned.csv: observed values differ from the original
labels, and its frame-level partitions leak an acquisition across splits.
"""

from __future__ import annotations

import csv
import io
import json
import math
import zipfile
from collections import defaultdict
from pathlib import Path


def action_label(yaw_raw: float, collision: int, deadband: float = 5.0) -> str:
    if not math.isfinite(yaw_raw) or collision not in (0, 1) or deadband < 0:
        raise ValueError("invalid original flight label")
    turn = "left" if yaw_raw > deadband else "right" if yaw_raw < -deadband else "straight"
    return f"collision:{collision}|turn:{turn}"


def canonical_location(value: str | None) -> str:
    """Treat all unknown locations as one group; normalize known spelling drift."""
    if not value:
        return "unknown"
    return value.strip().lower().replace("-", "_")


def load_acquisitions(archive: Path, deadband: float = 5.0) -> list[dict]:
    acquisitions = []
    with zipfile.ZipFile(archive) as source:
        names = set(source.namelist())
        for label_path in sorted(name for name in names if name.endswith("/labeled_images.csv")):
            prefix = label_path.removesuffix("labeled_images.csv")
            characteristics = json.loads(source.read(prefix + "characteristics.json"))[0]
            location = canonical_location(characteristics.get("place_ident"))
            rows = list(csv.DictReader(io.StringIO(source.read(label_path).decode("utf-8-sig"))))
            frames = []
            for row in rows:
                filename = row["filename"]
                if Path(filename).name != filename or Path(filename).suffix.lower() != ".jpeg":
                    raise ValueError(f"unexpected frame name: {filename}")
                image_path = prefix + "images/" + filename
                if image_path not in names:
                    raise ValueError(f"missing image in archive: {image_path}")
                yaw = float(row["label_yaw_rate"])
                collision = int(row["label_collision"])
                frames.append({"frame_id": int(Path(filename).stem),
                               "image_zip_path": image_path,
                               "yaw_raw": yaw, "collision": collision,
                               "action": action_label(yaw, collision, deadband)})
            frames.sort(key=lambda frame: frame["frame_id"])
            if len({frame["frame_id"] for frame in frames}) != len(frames):
                raise ValueError(f"duplicate frame IDs in {prefix}")
            if not frames:
                raise ValueError(f"empty acquisition: {prefix}")
            acquisitions.append({"episode_id": prefix.rstrip("/"), "location": location,
                                 "characteristics": characteristics, "frames": frames})
    return acquisitions


def location_summary(episodes: list[dict]) -> dict[str, dict]:
    summary: dict[str, dict] = defaultdict(lambda: {"episodes": 0, "frames": 0,
                                                   "action_changes": 0,
                                                   "collision_onsets": 0})
    for episode in episodes:
        row = summary[episode["location"]]
        frames = episode["frames"]
        row["episodes"] += 1
        row["frames"] += len(frames)
        row["action_changes"] += sum(a["action"] != b["action"]
                                     for a, b in zip(frames, frames[1:]))
        row["collision_onsets"] += sum(a["collision"] == 0 and b["collision"] == 1
                                        for a, b in zip(frames, frames[1:]))
    return dict(sorted(summary.items()))
