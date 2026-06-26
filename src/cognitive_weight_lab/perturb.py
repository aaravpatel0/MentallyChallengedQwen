from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from cognitive_weight_lab.profiles import load_profile, scale_profile
from cognitive_weight_lab.weight_edit import apply_weight_profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply a weight perturbation profile to a model.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--profile", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--severity", type=float, default=1.0)
    parser.add_argument("--seed", type=int, help="Override the profile seed for replication runs.")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    args = parser.parse_args()

    dtype = _resolve_dtype(args.dtype)
    profile = scale_profile(load_profile(args.profile), args.severity)
    if args.seed is not None:
        profile = replace(profile, seed=args.seed)

    print(f"Loading model: {args.model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    print(f"Applying profile: {profile.name}")
    stats = apply_weight_profile(model, profile)
    print(
        "Edited "
        f"{stats.tensors_edited}/{stats.tensors_seen} tensors "
        f"({stats.parameters_edited:,} parameters touched)."
    )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    print(f"Saved modified model to: {output}")


def _resolve_dtype(name: str) -> torch.dtype | str:
    if name == "auto":
        return "auto"
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


if __name__ == "__main__":
    main()
