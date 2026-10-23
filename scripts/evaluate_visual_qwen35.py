"""Static first-step Qwen3.5 visual probe on development pairs only."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from cognitive_weight_lab.physical_model import resolve_model_revision
from cognitive_weight_lab.physical_pairs import read_pairs
from cognitive_weight_lab.visual_navigation import (
    observe, perception_planner, render_map,
)


def prompt_for(goal: list[int], answer_vocab: str = "digits") -> str:
    answer_format = ("Reply with only one digit: 0 north, 1 east, 2 south, 3 west."
                     if answer_vocab == "digits" else
                     "Reply with only one direction word: north, east, south, or west.")
    return (
        "This is a partial map. The top row is a color legend: ? unknown, "
        ". open, # wall, S current position, G goal if visible. "
        f"The goal is at column {goal[0]}, row {goal[1]}; columns increase rightward "
        "and rows downward. Choose the next safe grid movement using visible cells "
        "and explore when needed. " + answer_format
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--revision")
    parser.add_argument("--data", type=Path, default=Path("data/physical_pairs_v2/dev.jsonl"))
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--assistant-prefix", default="",
                        help="Optional assistant text before scoring one action, e.g. 'Direction:'")
    parser.add_argument("--answer-vocab", choices=("digits", "words"), default="digits")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("limit must be positive")
    if args.data.stem == "test":
        parser.error("this exploratory probe must not use the locked test split")
    pairs = read_pairs(args.data)[:args.limit]
    if not pairs:
        parser.error("data file is empty")

    from transformers import AutoModelForMultimodalLM, AutoProcessor

    commit = resolve_model_revision(args.model, args.revision)
    processor = AutoProcessor.from_pretrained(args.model, revision=commit)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, revision=commit, dtype=getattr(torch, args.dtype),
    ).to(args.device)
    model.eval()
    answer_tokens = ("0", "1", "2", "3") if args.answer_vocab == "digits" else (
        " north", " east", " south", " west",
    )
    action_tokens = [processor.tokenizer.encode(action, add_special_tokens=False)
                     for action in answer_tokens]
    if any(len(ids) != 1 for ids in action_tokens):
        raise ValueError("action digits must each be one token")
    action_ids = [ids[0] for ids in action_tokens]
    started = time.monotonic()
    rows = []
    with torch.inference_mode():
        for pair in pairs:
            decisions = {}
            for kind in ("base", "causal", "nuisance"):
                scene = pair[kind]
                image = render_map(observe(scene, [scene["start"]]),
                                   "dusk" if kind == "nuisance" else "day")
                messages = [{"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt_for(scene["goal"], args.answer_vocab)},
                ]}]
                inputs = processor.apply_chat_template(
                    messages, add_generation_prompt=True, tokenize=True,
                    return_dict=True, return_tensors="pt",
                ).to(args.device)
                if args.assistant_prefix:
                    prefix_ids = processor.tokenizer.encode(
                        args.assistant_prefix, add_special_tokens=False,
                        return_tensors="pt",
                    ).to(args.device)
                    inputs["input_ids"] = torch.cat((inputs["input_ids"], prefix_ids), dim=1)
                    inputs["attention_mask"] = torch.cat((
                        inputs["attention_mask"],
                        torch.ones_like(prefix_ids, device=args.device),
                    ), dim=1)
                    if "mm_token_type_ids" in inputs:
                        inputs["mm_token_type_ids"] = torch.cat((
                            inputs["mm_token_type_ids"],
                            torch.zeros_like(prefix_ids, device=args.device),
                        ), dim=1)
                scores = model(**inputs).logits[0, -1, action_ids].float()
                action = str(int(scores.argmax().item()))
                decisions[kind] = {
                    "action": action,
                    "planner_action": perception_planner(image, scene["goal"]),
                    "oracle_full_map_action": pair["labels"][kind],
                    "relative_action_probability": torch.softmax(scores, dim=0).tolist(),
                }
            rows.append({
                "pair_id": pair["pair_id"], "decisions": decisions,
                "causal_changed": (decisions["base"]["action"] !=
                                   decisions["causal"]["action"]),
                "nuisance_stable": (decisions["base"]["action"] ==
                                    decisions["nuisance"]["action"]),
            })
            print(f"scored {len(rows)}/{len(pairs)} pairs", flush=True)
    mean = lambda values: sum(values) / len(values)
    summary = {
        "model": args.model, "commit": commit, "data": str(args.data),
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "pair_count": len(rows), "device": args.device, "dtype": args.dtype,
        "assistant_prefix": args.assistant_prefix,
        "answer_vocab": args.answer_vocab,
        "base_planner_agreement": mean([row["decisions"]["base"]["action"] ==
                                        row["decisions"]["base"]["planner_action"]
                                        for row in rows]),
        "causal_planner_agreement": mean([row["decisions"]["causal"]["action"] ==
                                          row["decisions"]["causal"]["planner_action"]
                                          for row in rows]),
        "nuisance_stability": mean([row["nuisance_stable"] for row in rows]),
        "causal_change_rate": mean([row["causal_changed"] for row in rows]),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "scope": "Static development first-step probe, not a closed-loop result.",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8",
    )
    (args.output / "predictions.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
