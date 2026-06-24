from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ModuleRule:
    name_patterns: tuple[str, ...]
    noise_std: float = 0.0
    scale: float = 1.0
    layer_start_fraction: float = 0.0
    layer_end_fraction: float = 1.0


@dataclass(frozen=True)
class LayerDecay:
    enabled: bool
    start_fraction: float
    final_scale: float


@dataclass(frozen=True)
class PerturbationProfile:
    name: str
    description: str
    seed: int
    expected_strengths: tuple[str, ...]
    expected_tradeoffs: tuple[str, ...]
    target_modules: dict[str, ModuleRule]
    layer_decay: LayerDecay


def load_profile(path: str | Path) -> PerturbationProfile:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    target_modules = {
        key: ModuleRule(
            name_patterns=tuple(value.get("name_patterns", ())),
            noise_std=float(value.get("noise_std", 0.0)),
            scale=float(value.get("scale", 1.0)),
            layer_start_fraction=float(value.get("layer_start_fraction", 0.0)),
            layer_end_fraction=float(value.get("layer_end_fraction", 1.0)),
        )
        for key, value in raw.get("target_modules", {}).items()
    }
    layer_decay_raw: dict[str, Any] = raw.get("layer_decay", {})
    return PerturbationProfile(
        name=str(raw["name"]),
        description=str(raw.get("description", "")),
        seed=int(raw.get("seed", 0)),
        expected_strengths=tuple(raw.get("expected_strengths", ())),
        expected_tradeoffs=tuple(raw.get("expected_tradeoffs", ())),
        target_modules=target_modules,
        layer_decay=LayerDecay(
            enabled=bool(layer_decay_raw.get("enabled", False)),
            start_fraction=float(layer_decay_raw.get("start_fraction", 1.0)),
            final_scale=float(layer_decay_raw.get("final_scale", 1.0)),
        ),
    )


def scale_profile(profile: PerturbationProfile, severity: float) -> PerturbationProfile:
    if severity <= 0:
        raise ValueError("severity must be greater than 0")

    return replace(
        profile,
        name=f"{profile.name}_severity_{severity:g}",
        target_modules={
            key: replace(
                rule,
                noise_std=rule.noise_std * severity,
                scale=1.0 + (rule.scale - 1.0) * severity,
            )
            for key, rule in profile.target_modules.items()
        },
        layer_decay=replace(
            profile.layer_decay,
            final_scale=1.0 + (profile.layer_decay.final_scale - 1.0) * severity,
        ),
    )
