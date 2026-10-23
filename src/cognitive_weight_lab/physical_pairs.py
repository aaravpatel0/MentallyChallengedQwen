"""Deterministic, simulator-verified counterfactual navigation pairs.

This is a research fixture for high-level decisions, not a flight controller.
"""

from __future__ import annotations

import json
import random
from collections import deque
from pathlib import Path
from typing import Callable

ACTION_DELTAS = {"0": (0, -1), "1": (1, 0), "2": (0, 1), "3": (-1, 0)}
ACTION_NAMES = {"0": "north", "1": "east", "2": "south", "3": "west"}


def optimal_actions(scene: dict) -> list[str]:
    """Return every first step on a shortest route, in fixed action order."""
    size = int(scene["size"])
    start = tuple(scene["start"])
    goal = tuple(scene["goal"])
    blocked = {tuple(point) for point in scene["blocked"]}
    if start == goal or start in blocked or goal in blocked:
        return []

    queue = deque([goal])
    distance = {goal: 0}
    while queue:
        point = queue.popleft()
        for dx, dy in ACTION_DELTAS.values():
            next_point = (point[0] + dx, point[1] + dy)
            if not (0 <= next_point[0] < size and 0 <= next_point[1] < size):
                continue
            if next_point in blocked or next_point in distance:
                continue
            distance[next_point] = distance[point] + 1
            queue.append(next_point)
    if start not in distance:
        return []
    return [action for action, (dx, dy) in ACTION_DELTAS.items()
            if (start[0] + dx, start[1] + dy) in distance
            and distance[(start[0] + dx, start[1] + dy)] == distance[start] - 1]


def first_action(scene: dict) -> str | None:
    """Return the first shortest-route action, with fixed tie-breaking."""
    actions = optimal_actions(scene)
    return actions[0] if actions else None


def step(scene: dict, action: str) -> tuple[dict, bool]:
    """Apply one cardinal action; invalid steps leave the scene unchanged."""
    if action not in ACTION_DELTAS:
        return scene, False
    dx, dy = ACTION_DELTAS[action]
    x, y = scene["start"]
    next_point = [x + dx, y + dy]
    size = int(scene["size"])
    if not (0 <= next_point[0] < size and 0 <= next_point[1] < size):
        return scene, False
    if next_point in scene["blocked"]:
        return scene, False
    next_scene = dict(scene)
    next_scene["start"] = next_point
    return next_scene, True


def rollout(scene: dict, policy: Callable[[dict], str], max_steps: int | None = None) -> dict:
    """Score a closed-loop policy on a single static navigation scene."""
    current = dict(scene)
    budget = max_steps if max_steps is not None else 4 * int(scene["size"]) ** 2
    invalid_actions = 0
    actions = []
    visited_decisions = set()
    for _ in range(budget):
        if current["start"] == current["goal"]:
            break
        action = policy(current)
        decision = (tuple(current["start"]), action)
        if decision in visited_decisions:
            break
        visited_decisions.add(decision)
        actions.append(action)
        current, valid = step(current, action)
        invalid_actions += not valid
    return {
        "success": current["start"] == current["goal"],
        "actions": actions,
        "invalid_actions": invalid_actions,
        "steps": len(actions),
    }


def render_prompt(scene: dict) -> str:
    """Describe a scene without leaking the simulator's optimal action."""
    size = int(scene["size"])
    blocked = {tuple(point) for point in scene["blocked"]}
    start = tuple(scene["start"])
    goal = tuple(scene["goal"])
    rows = []
    for y in range(size):
        rows.append("".join(
            "S" if (x, y) == start else "G" if (x, y) == goal else
            "#" if (x, y) in blocked else "." for x in range(size)
        ))
    return (
        "You are choosing one step on a grid. S is your position, G is the goal, "
        "# is blocked, and . is open. Choose a valid first step on a shortest route. "
        "The display marker color has no effect on movement. "
        "Reply with exactly one digit: 0=north, 1=east, 2=south, 3=west.\n"
        f"Marker color: {scene['marker_color']}\n" + "\n".join(rows)
    )


def generate_pair(seed: int, size: int = 7, obstacle_rate: float = 0.14) -> dict:
    """Make a valid causal/nuisance triplet from one deterministic seed."""
    if size < 5 or not 0 <= obstacle_rate < 0.5:
        raise ValueError("size must be >=5 and obstacle_rate must be in [0, 0.5)")
    rng = random.Random(seed)
    cells = [(x, y) for y in range(size) for x in range(size)]
    for _ in range(5000):
        start, goal = rng.sample(cells, 2)
        blocked = [list(point) for point in cells if point not in (start, goal)
                   and rng.random() < obstacle_rate]
        base = {"size": size, "start": list(start), "goal": list(goal),
                "blocked": sorted(blocked), "marker_color": "blue"}
        base_actions = optimal_actions(base)
        if len(base_actions) != 1:
            continue
        base_action = base_actions[0]
        dx, dy = ACTION_DELTAS[base_action]
        blocked_step = [start[0] + dx, start[1] + dy]
        if blocked_step == list(goal):
            continue
        causal = dict(base)
        causal["blocked"] = sorted([*blocked, blocked_step])
        causal_actions = optimal_actions(causal)
        if len(causal_actions) != 1 or causal_actions[0] == base_action:
            continue
        causal_action = causal_actions[0]
        nuisance = dict(base)
        nuisance["marker_color"] = "orange"
        return {
            "pair_id": f"scene-{seed}",
            "intervention": {"type": "blocked_first_step", "cell": blocked_step},
            "base": base,
            "causal": causal,
            "nuisance": nuisance,
            "labels": {"base": base_action, "causal": causal_action,
                       "nuisance": base_action},
        }
    raise RuntimeError(f"could not generate a valid pair for seed {seed}")


def validate_pair(pair: dict) -> None:
    """Raise when a stored pair or label disagrees with the simulator."""
    base, causal, nuisance = (pair[key] for key in ("base", "causal", "nuisance"))
    if any(first_action(scene) != pair["labels"][key]
           for key, scene in (("base", base), ("causal", causal),
                              ("nuisance", nuisance))):
        raise ValueError(f"oracle label mismatch in {pair['pair_id']}")
    if pair["labels"]["base"] == pair["labels"]["causal"]:
        raise ValueError(f"causal intervention did not change action in {pair['pair_id']}")
    if (optimal_actions(base) != [pair["labels"]["base"]] or
            optimal_actions(causal) != [pair["labels"]["causal"]]):
        raise ValueError(f"intervention does not force unique actions in {pair['pair_id']}")
    if pair["labels"]["base"] != pair["labels"]["nuisance"]:
        raise ValueError(f"nuisance intervention changed action in {pair['pair_id']}")
    if any(base[key] != nuisance[key] for key in ("size", "start", "goal", "blocked")):
        raise ValueError(f"nuisance intervention changed geometry in {pair['pair_id']}")
    if any(base[key] != causal[key] for key in ("size", "start", "goal", "marker_color")):
        raise ValueError(f"causal intervention changed unrelated fields in {pair['pair_id']}")
    expected_blocked = base["blocked"] + [pair["intervention"]["cell"]]
    if sorted(expected_blocked) != sorted(causal["blocked"]):
        raise ValueError(f"causal intervention mismatch in {pair['pair_id']}")


def write_splits(output: Path, counts: dict[str, int], seed: int = 1234) -> dict:
    """Generate disjoint, versioned JSONL files and a manifest."""
    output.mkdir(parents=True, exist_ok=True)
    seen_scenes = set()
    manifest = {"schema_version": 2, "generator_seed": seed, "splits": {}}
    for split, count in counts.items():
        size, rate = (9, 0.20) if split == "test" else (7, 0.14)
        pairs = []
        candidate = seed + {"train": 0, "dev": 1_000_000,
                            "test": 2_000_000}[split]
        while len(pairs) < count:
            pair = generate_pair(candidate, size, rate)
            candidate += 1
            signature = json.dumps(pair["base"], sort_keys=True)
            if signature in seen_scenes:
                continue
            seen_scenes.add(signature)
            pair["split"] = split
            validate_pair(pair)
            pairs.append(pair)
        path = output / f"{split}.jsonl"
        path.write_text("".join(json.dumps(pair, sort_keys=True) + "\n"
                                for pair in pairs), encoding="utf-8")
        manifest["splits"][split] = {"count": count, "size": size,
                                      "obstacle_rate": rate, "file": path.name}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                            encoding="utf-8")
    return manifest


def read_pairs(path: Path) -> list[dict]:
    pairs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    for pair in pairs:
        validate_pair(pair)
    return pairs
