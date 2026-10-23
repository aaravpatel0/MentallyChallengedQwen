"""Shared scoring and losses for Qwen physical-decision experiments."""

from __future__ import annotations

import re
from pathlib import Path

import torch
import torch.nn.functional as functional

from cognitive_weight_lab.physical_pairs import ACTION_DELTAS, render_prompt

GROUP_SUFFIXES = {
    "attention_qk": ("q_proj", "k_proj"),
    "attention_vo": ("v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
}


def resolve_model_revision(model_name: str, revision: str | None) -> str | None:
    """Pin a Hub model to its commit; leave local model directories untouched."""
    if Path(model_name).exists():
        return revision
    from huggingface_hub import HfApi
    return HfApi().model_info(model_name, revision=revision).sha


def selected_modules(model: torch.nn.Module, groups: list[str],
                     band: str = "all") -> list[str]:
    """Select exact linear module names and fail if a requested group is absent."""
    unknown = set(groups) - set(GROUP_SUFFIXES)
    if unknown:
        raise ValueError(f"unknown module groups: {sorted(unknown)}")
    if band not in ("all", "early", "middle", "late"):
        raise ValueError(f"unknown layer band: {band}")
    layer_count = getattr(getattr(model, "config", None), "num_hidden_layers", None)
    if band != "all" and (not isinstance(layer_count, int) or layer_count < 3):
        raise ValueError("layer-band selection needs config.num_hidden_layers >= 3")

    def in_band(name: str) -> bool:
        if band == "all":
            return True
        match = re.search(r"\.layers\.(\d+)\.", f".{name}.")
        if match is None:
            return False
        index = int(match.group(1))
        lower = {"early": 0, "middle": layer_count // 3,
                 "late": 2 * layer_count // 3}[band]
        upper = {"early": layer_count // 3, "middle": 2 * layer_count // 3,
                 "late": layer_count}[band]
        return lower <= index < upper

    selected = []
    for group in groups:
        suffixes = GROUP_SUFFIXES[group]
        matches = [name for name, module in model.named_modules()
                   if isinstance(module, torch.nn.Linear)
                   and name.endswith(suffixes) and in_band(name)]
        if not matches:
            raise ValueError(f"no linear modules matched {group}; inspect this architecture")
        selected.extend(matches)
    return sorted(set(selected))


def prompt_text(tokenizer, scene: dict) -> str:
    user_text = render_prompt(scene)
    if getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": user_text}]
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
    return f"User: {user_text}\nAssistant: "


def action_token_ids(tokenizer, example_scene: dict) -> list[int]:
    """Verify that each digit is one token after the actual prompt prefix."""
    prompt = prompt_text(tokenizer, example_scene)
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    ids = []
    for action in ACTION_DELTAS:
        whole = tokenizer.encode(prompt + action, add_special_tokens=False)
        if whole[:-1] != prefix or len(whole) != len(prefix) + 1:
            raise ValueError(f"action {action} is not a single next token for this template")
        ids.append(whole[-1])
    if len(set(ids)) != len(ids):
        raise ValueError("action tokens are not distinct")
    return ids


def score_scenes(model, tokenizer, scenes: list[dict], token_ids: list[int],
                 device: torch.device, max_length: int = 512) -> torch.Tensor:
    prompts = [prompt_text(tokenizer, scene) for scene in scenes]
    batch = tokenizer(prompts, return_tensors="pt", padding=True,
                      truncation=True, max_length=max_length,
                      add_special_tokens=False)
    if min(batch["attention_mask"].sum(dim=1).tolist()) < 2:
        raise ValueError("scene prompt was truncated to fewer than two tokens")
    batch = {key: batch[key].to(device) for key in ("input_ids", "attention_mask")}
    output = model(**batch)
    last = batch["attention_mask"].sum(dim=1) - 1
    logits = output.logits[torch.arange(len(scenes), device=device), last]
    return logits[:, token_ids].float()


def pair_loss(scores: torch.Tensor, labels: dict[str, str], mode: str,
              nuisance_weight: float = 0.2, causal_weight: float = 0.2) -> torch.Tensor:
    """Supervise all three scenes; add intervention terms only in IASA mode."""
    if scores.shape != (3, len(ACTION_DELTAS)):
        raise ValueError(f"expected three scenes and four actions, got {scores.shape}")
    targets = torch.tensor([int(labels[key]) for key in ("base", "causal", "nuisance")],
                           device=scores.device)
    loss = functional.cross_entropy(scores, targets)
    if mode == "ordinary":
        return loss
    if mode != "iasa":
        raise ValueError(f"unknown training mode: {mode}")
    base_p = functional.softmax(scores[0], dim=-1)
    nuisance_p = functional.softmax(scores[2], dim=-1)
    midpoint = 0.5 * (base_p + nuisance_p)
    stability = 0.5 * (
        functional.kl_div(midpoint.log(), base_p, reduction="sum")
        + functional.kl_div(midpoint.log(), nuisance_p, reduction="sum")
    )
    base_action, causal_action = int(labels["base"]), int(labels["causal"])
    margin = functional.softplus(1 + scores[1, base_action] - scores[1, causal_action])
    margin += functional.softplus(1 + scores[0, causal_action] - scores[0, base_action])
    return loss + nuisance_weight * stability + causal_weight * margin


def score_pair(model, tokenizer, pair: dict, token_ids: list[int],
               device: torch.device, max_length: int = 512) -> dict[str, str]:
    scenes = [pair[key] for key in ("base", "causal", "nuisance")]
    scores = score_scenes(model, tokenizer, scenes, token_ids, device, max_length)
    return {key: str(scores[i].argmax().item())
            for i, key in enumerate(("base", "causal", "nuisance"))}
