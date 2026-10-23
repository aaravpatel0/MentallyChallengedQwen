"""Decision-cache simulator for an intervention-sensitive visual event gate.

The refresh action is an oracle here. This evaluates a gate's *potential* to save
VLM calls; it does not measure a real VLM's accuracy or physical safety.
"""

from __future__ import annotations

import math
from collections.abc import Callable


def calibrate_reuse_threshold(positive_scores: list[float], alpha: float) -> dict:
    """Set a conservative score threshold from action-changing events only.

    Reuse happens when score < threshold. If calibration and future positive
    scores are exchangeable, the marginal chance of reusing a changed action
    is at most floor((n+1)*alpha)/(n+1). This is not a per-episode safety bound.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    if not positive_scores or any(not math.isfinite(s) for s in positive_scores):
        raise ValueError("positive_scores must contain finite values")
    ordered = sorted(positive_scores)
    k = math.floor((len(ordered) + 1) * alpha)
    threshold = ordered[k - 1] if k > 0 else -math.inf
    return {
        "threshold": threshold,
        "alpha_requested": alpha,
        "positive_calibration_events": len(ordered),
        "rank": k,
        "exchangeable_marginal_miss_bound": k / (len(ordered) + 1),
        "guarantee_scope": "One future positive event under exchangeability; not safety certification.",
    }


def simulate_cache(episodes: list[dict], query: Callable[[int, dict], bool]) -> dict:
    """Replay cached decisions with perfect oracle refresh to isolate gate errors."""
    if not episodes:
        raise ValueError("episodes must not be empty")
    total_frames = queries = critical_events = missed_events = wrong_frames = 0
    per_episode = []
    for episode in episodes:
        frames = episode["frames"]
        if not frames:
            raise ValueError("episode has no frames")
        cached = None
        record = {"episode_id": episode["episode_id"], "frames": len(frames),
                  "queries": 0, "critical_events": 0,
                  "missed_critical_events": 0, "wrong_cached_frames": 0}
        for index, frame in enumerate(frames):
            truth = frame["action"]
            refresh = index == 0 or query(index, frame)
            if refresh:
                cached = truth
                queries += 1
                record["queries"] += 1
            if index > 0 and truth != frames[index - 1]["action"]:
                critical_events += 1
                record["critical_events"] += 1
                if not refresh:
                    missed_events += 1
                    record["missed_critical_events"] += 1
            if cached != truth:
                wrong_frames += 1
                record["wrong_cached_frames"] += 1
            total_frames += 1
        per_episode.append(record)
    return {
        "episodes": len(episodes), "frames": total_frames,
        "queries": queries, "query_rate": queries / total_frames,
        "critical_events": critical_events,
        "missed_critical_events": missed_events,
        "critical_miss_rate": (missed_events / critical_events
                               if critical_events else None),
        "wrong_cached_frames": wrong_frames,
        "wrong_cached_frame_rate": wrong_frames / total_frames,
        "per_episode": per_episode,
        "refresh_assumption": "Perfect oracle action at every query; optimistic gate-only bound.",
    }


def threshold_policy(threshold: float, field: str = "score") -> Callable[[int, dict], bool]:
    return lambda _index, frame: float(frame[field]) >= threshold


def periodic_policy(period: int) -> Callable[[int, dict], bool]:
    if period < 1:
        raise ValueError("period must be positive")
    return lambda index, _frame: index % period == 0
