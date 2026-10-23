"""Train ordinary paired-data LoRA or the proposed IASA objective."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import random
import time
from pathlib import Path

import torch
from torch.optim import AdamW

from cognitive_weight_lab.physical_model import (
    action_token_ids, pair_loss, resolve_model_revision, score_scenes, selected_modules,
)
from cognitive_weight_lab.physical_pairs import read_pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--revision", help="Exact Hugging Face model commit or revision")
    parser.add_argument("--train", type=Path, default=Path("data/physical_pairs_v2/train.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["ordinary", "iasa"], default="ordinary")
    parser.add_argument("--groups", default="attention_qk,attention_vo")
    parser.add_argument("--band", choices=["all", "early", "middle", "late"],
                        default="all")
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"],
                        default="bfloat16")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.steps <= 0 or args.grad_accum <= 0 or args.rank <= 0:
        parser.error("steps, grad-accum, and rank must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error(f"output directory is not empty: {args.output}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; specify --device cpu for a tiny smoke test")

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    pairs = read_pairs(args.train)
    if not pairs:
        parser.error("training file is empty")
    model_commit = resolve_model_revision(args.model, args.revision)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=model_commit)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    token_ids = action_token_ids(tokenizer, pairs[0]["base"])
    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=model_commit, torch_dtype=dtype,
    ).to(device)
    model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    groups = [item.strip() for item in args.groups.split(",") if item.strip()]
    modules = selected_modules(model, groups, args.band)
    config = LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM", target_modules=modules,
    )
    model = get_peft_model(model, config)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.train()
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    optimizer = AdamW((param for param in model.parameters() if param.requires_grad), lr=args.lr)
    order = list(range(len(pairs)))
    random.shuffle(order)
    started = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    for step in range(args.steps):
        if step and step % len(order) == 0:
            random.shuffle(order)
        pair = pairs[order[step % len(order)]]
        scenes = [pair[key] for key in ("base", "causal", "nuisance")]
        scores = score_scenes(model, tokenizer, scenes, token_ids, device, args.max_length)
        loss = pair_loss(scores, pair["labels"], args.mode) / args.grad_accum
        loss.backward()
        if (step + 1) % args.grad_accum == 0 or step + 1 == args.steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if (step + 1) % 25 == 0 or step + 1 == args.steps:
            print(f"step={step + 1} scaled_loss={loss.item():.4f}", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    metadata = {
        "base_model": args.model, "mode": args.mode, "groups": groups,
        "band": args.band,
        "revision": args.revision, "model_commit": model_commit,
        "module_names": modules, "trainable_parameters": trainable,
        "rank": args.rank, "steps": args.steps, "grad_accum": args.grad_accum,
        "lr": args.lr, "seed": args.seed, "dtype": args.dtype,
        "max_length": args.max_length,
        "train_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "device": str(device), "gpu_name": torch.cuda.get_device_name(device)
        if device.type == "cuda" else None,
        "platform": platform.platform(),
        "package_versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "peft")
        },
    }
    (args.output / "research_run.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Saved adapter and manifest to {args.output}")


if __name__ == "__main__":
    main()
