"""NuRisk five-frame proximity probe utilities.

The near/far label is our geometric proxy, not NuRisk's published risk label
or a safe driving action. This is a data/compute research fixture only.
"""

from __future__ import annotations

import json
import math

from PIL import Image


def parse_viewer_row(item: dict, near_meters: float = 8.0) -> dict:
    if near_meters <= 0:
        raise ValueError("near_meters must be positive")
    row = item["row"]
    answer = json.loads(row["answer"])
    distances = answer["per_timestep_distances"]
    if len(distances) != 5 or [point["frame"] for point in distances] != [1, 2, 3, 4, 5]:
        raise ValueError("expected five ordered NuRisk frame distances")
    states = ["near" if math.hypot(float(point["longitudinal"]),
                                   float(point["lateral"])) < near_meters else "far"
              for point in distances]
    return {
        "episode_id": f"{row['scenario']}:{answer['agent_id']}:{item['row_idx']}",
        "row_idx": item["row_idx"], "scenario": row["scenario"],
        "agent_id": answer["agent_id"], "states": states,
        "has_transition": any(a != b for a, b in zip(states, states[1:])),
        "image_url": row["image"]["src"],
        "image_width": row["image"]["width"],
        "image_height": row["image"]["height"],
        "near_meters": near_meters,
    }


def split_composite(image: Image.Image, size: int = 224) -> list[Image.Image]:
    """Split NuRisk's horizontal five-frame composite and resize each frame."""
    image = image.convert("RGB")
    if image.width % 5 or abs(image.width // 5 - image.height) > 1:
        raise ValueError("NuRisk composite must have five near-square frames")
    width = image.width // 5
    return [image.crop((index * width, 0, (index + 1) * width, image.height))
            .resize((size, size), Image.Resampling.LANCZOS)
            for index in range(5)]
