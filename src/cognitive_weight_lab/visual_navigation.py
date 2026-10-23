"""Partially observed, image-rendered navigation research fixture.

This is a top-down symbolic sensor, not a realistic drone camera or flight stack.
"""

from __future__ import annotations

from collections import deque
from typing import Callable

from PIL import Image, ImageDraw

from cognitive_weight_lab.physical_pairs import ACTION_DELTAS, step

SYMBOLS = ("?", ".", "#", "S", "G")
PALETTES = {
    "day": {"?": (122, 128, 139), ".": (239, 235, 219),
            "#": (39, 53, 64), "S": (35, 139, 207), "G": (59, 167, 99)},
    "dusk": {"?": (103, 82, 123), ".": (211, 186, 163),
             "#": (42, 34, 70), "S": (230, 114, 67), "G": (160, 205, 75)},
}


def observe(scene: dict, visited: list[list[int]], radius: int = 2) -> list[list[str]]:
    """Reveal the union of square local-sensor windows around visited positions."""
    size = int(scene["size"])
    blocked = {tuple(point) for point in scene["blocked"]}
    visible = [["?" for _ in range(size)] for _ in range(size)]
    for center_x, center_y in visited:
        for y in range(max(0, center_y - radius), min(size, center_y + radius + 1)):
            for x in range(max(0, center_x - radius), min(size, center_x + radius + 1)):
                visible[y][x] = "#" if (x, y) in blocked else "."
    goal_x, goal_y = scene["goal"]
    if visible[goal_y][goal_x] != "?":
        visible[goal_y][goal_x] = "G"
    agent_x, agent_y = scene["start"]
    visible[agent_y][agent_x] = "S"
    return visible


def render_map(observation: list[list[str]], palette: str = "day",
               tile: int = 28) -> Image.Image:
    """Render a self-calibrating legend and the local occupancy observation."""
    if palette not in PALETTES:
        raise ValueError(f"unknown palette: {palette}")
    size = len(observation)
    if size < len(SYMBOLS) or any(len(row) != size for row in observation):
        raise ValueError("observation must be a square grid of at least five cells")
    image = Image.new("RGB", (size * tile, (size + 1) * tile), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    colors = PALETTES[palette]
    for index, symbol in enumerate(SYMBOLS):
        draw.rectangle((index * tile, 0, (index + 1) * tile - 1, tile - 1),
                       fill=colors[symbol])
        draw.text((index * tile + 2, 2), symbol, fill=(255, 255, 255))
    for y, row in enumerate(observation):
        for x, symbol in enumerate(row):
            if symbol not in colors:
                raise ValueError(f"unknown cell symbol: {symbol}")
            left, top = x * tile, (y + 1) * tile
            draw.rectangle((left, top, left + tile - 1, top + tile - 1),
                           fill=colors[symbol], outline=(15, 15, 15), width=1)
    return image


def parse_map(image: Image.Image, tile: int = 28) -> list[list[str]]:
    """Classify cell-center colors using the legend in the image itself."""
    image = image.convert("RGB")
    if image.width % tile or image.height % tile or image.width + tile != image.height:
        raise ValueError("image does not match the benchmark tile layout")
    size = image.width // tile
    colors = [image.getpixel((index * tile + tile // 2, tile // 2))
              for index in range(len(SYMBOLS))]

    def nearest(pixel: tuple[int, int, int]) -> str:
        index = min(range(len(SYMBOLS)), key=lambda i: sum(
            (pixel[channel] - colors[i][channel]) ** 2 for channel in range(3)
        ))
        return SYMBOLS[index]

    return [[nearest(image.getpixel((x * tile + tile // 2,
                                     (y + 1) * tile + tile // 2)))
             for x in range(size)] for y in range(size)]


def frontier_action(observation: list[list[str]], goal: list[int]) -> str | None:
    """Navigate known free cells toward the goal or a reachable frontier."""
    size = len(observation)
    starts = [(x, y) for y, row in enumerate(observation)
              for x, symbol in enumerate(row) if symbol == "S"]
    if len(starts) != 1:
        raise ValueError("observation must contain one agent")
    start = starts[0]
    known_free = {(x, y) for y, row in enumerate(observation)
                  for x, symbol in enumerate(row) if symbol in (".", "S", "G")}
    queue = deque([start])
    paths = {start: ""}
    while queue:
        x, y = queue.popleft()
        for action, (dx, dy) in ACTION_DELTAS.items():
            neighbor = (x + dx, y + dy)
            if neighbor in known_free and neighbor not in paths:
                paths[neighbor] = paths[(x, y)] + action
                queue.append(neighbor)
    target = tuple(goal)
    if target in paths and target != start:
        return paths[target][0]
    frontiers = []
    for (x, y), path in paths.items():
        if not path:
            continue
        if any(0 <= x + dx < size and 0 <= y + dy < size
               and observation[y + dy][x + dx] == "?"
               for dx, dy in ACTION_DELTAS.values()):
            score = (abs(x - goal[0]) + abs(y - goal[1]), len(path), y, x)
            frontiers.append((score, path[0]))
    return min(frontiers)[1] if frontiers else None


def run_episode(scene: dict, policy: Callable[[Image.Image, list[int]], str | None],
                palette: str = "day", radius: int = 2,
                max_steps: int | None = None) -> dict:
    """Roll out a policy that sees images and a goal coordinate, never hidden cells."""
    current = dict(scene)
    visited = [list(scene["start"])]
    actions = []
    collisions = 0
    budget = max_steps or 4 * int(scene["size"]) ** 2
    for _ in range(budget):
        if current["start"] == current["goal"]:
            break
        image = render_map(observe(current, visited, radius), palette)
        action = policy(image, current["goal"])
        if action is None:
            break
        actions.append(action)
        current, valid = step(current, action)
        if not valid:
            collisions += 1
        visited.append(list(current["start"]))
    return {"success": current["start"] == current["goal"],
            "steps": len(actions), "collisions": collisions,
            "actions": actions, "seen_cells": sum(
                symbol != "?" for row in observe(current, visited, radius)
                for symbol in row)}


def perception_planner(image: Image.Image, goal: list[int]) -> str | None:
    return frontier_action(parse_map(image), goal)
