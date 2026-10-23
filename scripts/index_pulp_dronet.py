"""Audit original PULP-Dronet v3 acquisition labels and locations."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from cognitive_weight_lab.pulp_dronet_probe import load_acquisitions, location_summary

EXPECTED_MD5 = "3aefdd526ab291aaa2ac01c0b4c0be47"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deadband", type=float, default=5.0)
    args = parser.parse_args()
    checksum = hashlib.md5()
    with args.archive.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            checksum.update(chunk)
    if checksum.hexdigest() != EXPECTED_MD5:
        parser.error("archive MD5 does not match the published Zenodo checksum")
    episodes = load_acquisitions(args.archive, args.deadband)
    summary = location_summary(episodes)
    result = {
        "source": "https://zenodo.org/records/13348430",
        "archive_md5": checksum.hexdigest(),
        "license": "CC-BY-NC-SA-4.0",
        "labels": "original labeled_images.csv, not labels_partitioned.csv",
        "yaw_deadband_raw_units": args.deadband,
        "yaw_unit_caveat": "Published text says normalized [-1,1], but archive has values near +/-90; unit unresolved.",
        "episodes": len(episodes),
        "frames": sum(len(episode["frames"]) for episode in episodes),
        "action_changes": sum(row["action_changes"] for row in summary.values()),
        "collision_onsets": sum(row["collision_onsets"] for row in summary.values()),
        "locations": summary,
        "interpretation": "Human pilot commands and collision proxy, not verified optimal actions.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "locations"},
                     indent=2))
    print("locations:")
    for location, row in sorted(summary.items(), key=lambda item: -item[1]["frames"]):
        print(f"  {location}: {row}")


if __name__ == "__main__":
    main()
