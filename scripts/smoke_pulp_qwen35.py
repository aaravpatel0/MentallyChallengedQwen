"""Tiny Qwen3.5 vision feasibility/latency probe on calibration-only drone frames."""

from __future__ import annotations

import argparse
import io
import json
import re
import time
import zipfile
from pathlib import Path

import torch
from PIL import Image

from cognitive_weight_lab.physical_model import resolve_model_revision
from cognitive_weight_lab.pulp_dronet_probe import load_acquisitions


def choose_calibration_frames(episodes: list[dict]) -> list[dict]:
    chosen = {}
    for episode in episodes:
        if episode["location"] not in {"gallery", "almalabor"}:
            continue
        for frame in episode["frames"]:
            key = (episode["location"], frame["collision"])
            chosen.setdefault(key, {**frame, "episode_id": episode["episode_id"],
                                    "location": episode["location"]})
    if len(chosen) != 4:
        raise ValueError("need clear/hazard examples in both calibration locations")
    return [chosen[key] for key in sorted(chosen)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--revision")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.limit <= 4:
        parser.error("limit must be between 1 and 4")
    frames = choose_calibration_frames(load_acquisitions(args.archive))[:args.limit]
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    commit = resolve_model_revision(args.model, args.revision)
    processor = AutoProcessor.from_pretrained(args.model, revision=commit)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, revision=commit, dtype=torch.float32,
    ).to(args.device)
    model.eval()
    rows = []
    with zipfile.ZipFile(args.archive) as archive, torch.inference_mode():
        for frame in frames:
            with Image.open(io.BytesIO(archive.read(frame["image_zip_path"]))) as raw:
                image = raw.convert("RGB")
            prompt = (
                "You see one grayscale forward-facing drone camera frame. "
                "Is there an obstacle directly in the flight path within about two meters? "
                "Answer only YES or NO."
            )
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image}, {"type": "text", "text": prompt},
            ]}]
            inputs = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt", enable_thinking=False,
            ).to(args.device)
            started = time.monotonic()
            output = model.generate(**inputs, max_new_tokens=16, do_sample=False)
            elapsed = time.monotonic() - started
            answer = processor.decode(output[0][inputs["input_ids"].shape[-1]:],
                                      skip_special_tokens=True).strip()
            match = re.search(r"\b(YES|NO)\b", answer, flags=re.IGNORECASE)
            row = {"episode_id": frame["episode_id"], "location": frame["location"],
                   "frame_id": frame["frame_id"], "dataset_collision_label": frame["collision"],
                   "answer": answer, "parsed": match.group(1).upper() if match else None,
                   "latency_seconds": round(elapsed, 3),
                   "input_tokens": int(inputs["input_ids"].shape[-1])}
            rows.append(row)
            print(json.dumps(row), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"model": args.model, "commit": commit,
                                       "device": args.device, "rows": rows,
                                       "scope": "Four calibration images only; no accuracy or safety claim."},
                                      indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
