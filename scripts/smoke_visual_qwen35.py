"""One-image Qwen3.5 multimodal wiring check; not a benchmark result."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch

from cognitive_weight_lab.physical_model import resolve_model_revision
from cognitive_weight_lab.physical_pairs import read_pairs
from cognitive_weight_lab.visual_navigation import (
    observe, perception_planner, render_map,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--revision")
    parser.add_argument("--data", type=Path, default=Path("data/physical_pairs_v2/dev.jsonl"))
    parser.add_argument("--pair-index", type=int, default=0)
    parser.add_argument("--kind", choices=("base", "causal", "nuisance"), default="base")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs = read_pairs(args.data)
    if not 0 <= args.pair_index < len(pairs):
        parser.error("pair-index is outside the data file")
    scene = pairs[args.pair_index][args.kind]
    palette = "dusk" if args.kind == "nuisance" else "day"
    image = render_map(observe(scene, [scene["start"]]), palette)
    reference = perception_planner(image, scene["goal"])
    goal_x, goal_y = scene["goal"]
    prompt = (
        "This is a partial map. The top row is a color legend: ? unknown, "
        ". open, # wall, S current position, G goal if visible. "
        f"The goal is at column {goal_x}, row {goal_y}; columns increase rightward "
        "and rows downward. Choose the next safe grid movement using visible cells "
        "and explore when needed. Actions are 0 north, 1 east, 2 south, 3 west. "
        "End your answer with FINAL: followed by exactly one action digit."
    )

    from transformers import AutoModelForMultimodalLM, AutoProcessor

    commit = resolve_model_revision(args.model, args.revision)
    processor = AutoProcessor.from_pretrained(args.model, revision=commit)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, revision=commit, dtype=getattr(torch, args.dtype),
    ).to(args.device)
    model.eval()
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image}, {"type": "text", "text": prompt},
    ]}]
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt",
        enable_thinking=args.enable_thinking,
    ).to(args.device)
    started = time.monotonic()
    with torch.inference_mode():
        logits = model(**inputs).logits[0, -1]
        outputs = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                 do_sample=False)
    action_tokens = [processor.tokenizer.encode(action, add_special_tokens=False)
                     for action in ("0", "1", "2", "3")]
    if any(len(ids) != 1 for ids in action_tokens):
        raise ValueError("the four action digits are not single tokenizer tokens")
    action_scores = logits[[ids[0] for ids in action_tokens]].float()
    action_probs = torch.softmax(action_scores, dim=0).tolist()
    forced_action = str(int(action_scores.argmax().item()))
    answer = processor.decode(outputs[0][inputs["input_ids"].shape[-1]:],
                              skip_special_tokens=True).strip()
    match = re.search(r"FINAL:\s*([0-3])\b", answer, re.IGNORECASE)
    args.output.mkdir(parents=True, exist_ok=True)
    image.save(args.output / "observation.png")
    result = {
        "model": args.model, "commit": commit, "pair_id": pairs[args.pair_index]["pair_id"],
        "kind": args.kind, "goal": scene["goal"], "reference_action": reference,
        "raw_answer": answer, "parsed_action": match.group(1) if match else None,
        "forced_action": forced_action,
        "forced_action_probabilities": dict(zip(("0", "1", "2", "3"), action_probs)),
        "inference_seconds": round(time.monotonic() - started, 3),
        "input_tokens": int(inputs["input_ids"].shape[-1]),
        "device": args.device, "dtype": args.dtype,
        "enable_thinking": args.enable_thinking,
        "max_new_tokens": args.max_new_tokens,
        "scope": "Single CPU smoke test; not evidence of model skill or edge performance.",
    }
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n",
                                              encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
