from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from cognitive_weight_lab.pulp_dronet_probe import (
    action_label, canonical_location, load_acquisitions, location_summary,
)
from cognitive_weight_lab.event_gate import periodic_policy
from scripts.evaluate_pulp_event_gate import hazard_onsets, split_acquisitions
from scripts.smoke_pulp_qwen35 import choose_calibration_frames


class PulpDronetProbeTests(unittest.TestCase):
    def test_original_yaw_units_and_location(self) -> None:
        self.assertEqual(action_label(8.0, 0), "collision:0|turn:left")
        self.assertEqual(action_label(-8.0, 1), "collision:1|turn:right")
        self.assertEqual(action_label(4.9, 0), "collision:0|turn:straight")
        self.assertEqual(canonical_location("AAU-Z"), "aau_z")
        self.assertEqual(canonical_location(None), "unknown")

    def test_reads_original_sequence_in_capture_order(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.zip"
            prefix = "Dataset/root/acquisition1/"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr(prefix + "characteristics.json",
                                 json.dumps([{"place_ident": "Test-Place"}]))
                archive.writestr(prefix + "labeled_images.csv",
                                 "filename,label_yaw_rate,label_collision\n"
                                 "20.jpeg,9,1\n10.jpeg,0,0\n")
                archive.writestr(prefix + "images/10.jpeg", b"image")
                archive.writestr(prefix + "images/20.jpeg", b"image")
            episodes = load_acquisitions(path)
            self.assertEqual(len(episodes), 1)
            self.assertEqual([frame["frame_id"] for frame in episodes[0]["frames"]],
                             [10, 20])
            summary = location_summary(episodes)
            self.assertEqual(summary["test_place"]["action_changes"], 1)
            self.assertEqual(summary["test_place"]["collision_onsets"], 1)

    def test_location_split_and_onset_replay(self) -> None:
        episodes = [
            {"episode_id": "fit", "location": "eth", "frames": []},
            {"episode_id": "dev", "location": "gallery", "frames": []},
            {"episode_id": "test", "location": "micrel", "frames": []},
        ]
        split = split_acquisitions(episodes)
        self.assertEqual([row["episode_id"] for row in split["held_out"]], ["test"])
        trace = [{"episode_id": "x", "frames": [
            {"collision": 0}, {"collision": 1}, {"collision": 1},
            {"collision": 0}, {"collision": 1},
        ]}]
        self.assertEqual(hazard_onsets(trace, periodic_policy(2))["missed"], 1)

    def test_smoke_selection_excludes_held_out_location(self) -> None:
        episodes = [{"episode_id": name, "location": name,
                     "frames": [{"collision": 0}, {"collision": 1}]}
                    for name in ("almalabor", "gallery", "micrel")]
        chosen = choose_calibration_frames(episodes)
        self.assertEqual(len(chosen), 4)
        self.assertNotIn("micrel", {frame["location"] for frame in chosen})


if __name__ == "__main__":
    unittest.main()
