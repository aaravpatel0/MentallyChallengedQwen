from __future__ import annotations

import re
from dataclasses import dataclass

import torch
from tqdm import tqdm

from cognitive_weight_lab.profiles import ModuleRule, PerturbationProfile


@dataclass
class EditStats:
    tensors_seen: int = 0
    tensors_edited: int = 0
    parameters_edited: int = 0


_LAYER_PATTERNS = (
    re.compile(r"\.layers\.(\d+)\."),
    re.compile(r"\.h\.(\d+)\."),
    re.compile(r"\.blocks\.(\d+)\."),
    re.compile(r"\.decoder\.layer\.(\d+)\."),
)


def apply_weight_profile(model: torch.nn.Module, profile: PerturbationProfile) -> EditStats:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(profile.seed)

    layer_count = _infer_layer_count(model)
    stats = EditStats()

    with torch.no_grad():
        for name, tensor in tqdm(
            list(model.named_parameters()),
            desc=f"Applying {profile.name}",
            unit="tensor",
        ):
            stats.tensors_seen += 1
            if not tensor.is_floating_point():
                continue

            rule = _matching_rule(name, profile, layer_count)
            layer_scale = _layer_decay_scale(name, layer_count, profile)
            effective_scale = layer_scale if rule is None else rule.scale * layer_scale
            noise_std = 0.0 if rule is None else rule.noise_std

            if effective_scale == 1.0 and noise_std == 0.0:
                continue

            tensor.mul_(effective_scale)
            if noise_std:
                tensor_std = tensor.detach().float().std().clamp_min(1e-8).item()
                noise = torch.randn(
                    tensor.shape,
                    generator=generator,
                    dtype=torch.float32,
                    device="cpu",
                ).to(device=tensor.device, dtype=tensor.dtype)
                tensor.add_(noise, alpha=noise_std * tensor_std)

            stats.tensors_edited += 1
            stats.parameters_edited += tensor.numel()

    return stats


def _matching_rule(name: str, profile: PerturbationProfile, layer_count: int) -> ModuleRule | None:
    lowered = name.lower()
    for rule in profile.target_modules.values():
        pattern_matches = any(pattern.lower() in lowered for pattern in rule.name_patterns)
        if pattern_matches and _rule_applies_to_layer(name, rule, layer_count):
            return rule
    return None


def _rule_applies_to_layer(name: str, rule: ModuleRule, layer_count: int) -> bool:
    layer_idx = _extract_layer_index(name)
    if layer_idx is None or layer_count <= 1:
        return True

    start_fraction = max(0.0, min(1.0, rule.layer_start_fraction))
    end_fraction = max(start_fraction, min(1.0, rule.layer_end_fraction))
    start = int(layer_count * start_fraction)
    end = layer_count if end_fraction >= 1.0 else max(start + 1, int(layer_count * end_fraction))
    return start <= layer_idx < end


def _infer_layer_count(model: torch.nn.Module) -> int:
    config = getattr(model, "config", None)
    for attr in ("num_hidden_layers", "n_layer", "num_layers"):
        value = getattr(config, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    return 0


def _layer_decay_scale(name: str, layer_count: int, profile: PerturbationProfile) -> float:
    decay = profile.layer_decay
    if not decay.enabled or layer_count <= 1:
        return 1.0

    layer_idx = _extract_layer_index(name)
    if layer_idx is None:
        return 1.0

    start = max(0, min(layer_count - 1, int(layer_count * decay.start_fraction)))
    if layer_idx < start:
        return 1.0

    span = max(1, layer_count - 1 - start)
    progress = (layer_idx - start) / span
    return 1.0 + progress * (decay.final_scale - 1.0)


def _extract_layer_index(name: str) -> int | None:
    for pattern in _LAYER_PATTERNS:
        match = pattern.search(f".{name}.")
        if match:
            return int(match.group(1))
    return None
