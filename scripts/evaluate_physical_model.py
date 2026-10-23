"""Evaluate first-step decisions and optional closed-loop simulator rollouts."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from cognitive_weight_lab.physical_model import (
    action_token_ids, resolve_model_revision, score_pair, score_scenes,
)
from cognitive_weight_lab.physical_pairs import read_pairs, rollout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--revision", help="Exact Hugging Face model commit or revision")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/physical_pairs_v2/dev.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 means all pairs")
    parser.add_argument("--rollouts", type=int, default=0, help="0 skips closed-loop tests")
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"],
                        default="bfloat16")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.limit < 0 or args.rollouts < 0:
        parser.error("limit and rollouts must be non-negative")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    pairs = read_pairs(args.data)
    if args.limit:
        pairs = pairs[:args.limit]
    if not pairs:
        parser.error("data file is empty")
    run_manifest = None
    if args.adapter:
        manifest_path = args.adapter / "research_run.json"
        if manifest_path.exists():
            run_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if run_manifest["base_model"] != args.model:
                parser.error("adapter manifest model does not match --model")
    model_commit = resolve_model_revision(args.model, args.revision)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=model_commit)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    token_ids = action_token_ids(tokenizer, pairs[0]["base"])
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=model_commit, torch_dtype=getattr(torch, args.dtype),
    ).to(device)
    if run_manifest is not None and run_manifest.get("model_commit") != model_commit:
        parser.error("base model commit does not match the adapter manifest")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    rows = []
    started = time.monotonic()
    with torch.inference_mode():
        for index, pair in enumerate(pairs):
            predicted = score_pair(model, tokenizer, pair, token_ids, device, args.max_length)
            labels = pair["labels"]
            correct = {key: predicted[key] == labels[key]
                       for key in ("base", "causal", "nuisance")}
            row = {
                "pair_id": pair["pair_id"], "predicted": predicted, "labels": labels,
                "correct": correct,
                "causal_pair_correct": correct["base"] and correct["causal"],
                "causal_changed": predicted["base"] != predicted["causal"],
                "nuisance_stable": predicted["base"] == predicted["nuisance"],
            }
            if index < args.rollouts:
                for kind in ("base", "causal"):
                    scene = pair[kind]
                    def policy(state: dict) -> str:
                        logits = score_scenes(model, tokenizer, [state], token_ids,
                                              device, args.max_length)
                        return str(logits[0].argmax().item())
                    row[f"{kind}_rollout"] = rollout(scene, policy)
            rows.append(row)
            if (index + 1) % 25 == 0:
                print(f"evaluated {index + 1}/{len(pairs)} pairs", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    if run_manifest is not None:
        (args.output / "research_run.json").write_text(
            json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8",
        )
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, sort_keys=True) + "\n")
    mean = lambda values: sum(values) / len(values) if values else None
    rolled = [row for row in rows if "base_rollout" in row]
    summary = {
        "model": args.model, "revision": args.revision, "model_commit": model_commit,
        "adapter": str(args.adapter) if args.adapter else None,
        "data": str(args.data), "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "pairs": len(rows), "rollout_pairs": len(rolled),
        "base_accuracy": mean([row["correct"]["base"] for row in rows]),
        "causal_accuracy": mean([row["correct"]["causal"] for row in rows]),
        "nuisance_accuracy": mean([row["correct"]["nuisance"] for row in rows]),
        "causal_pair_accuracy": mean([row["causal_pair_correct"] for row in rows]),
        "causal_change_rate": mean([row["causal_changed"] for row in rows]),
        "nuisance_stability": mean([row["nuisance_stable"] for row in rows]),
        "base_rollout_success": mean([row["base_rollout"]["success"] for row in rolled]),
        "causal_rollout_success": mean([row["causal_rollout"]["success"] for row in rolled]),
        "invalid_actions": sum(row[kind + "_rollout"]["invalid_actions"]
                               for row in rolled for kind in ("base", "causal")),
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
