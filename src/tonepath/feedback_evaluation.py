"""Replay one local player adjustment and measure the upcoming music, not its targets."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from math import isfinite
from statistics import fmean
from typing import Any

from tonepath.benchmark import load_benchmark_scenarios
from tonepath.db import TonepathStore
from tonepath.display import format_length, measure_path
from tonepath.models import CandidateScore, FeedbackType, PreferenceSnapshot, SessionPlan
from tonepath.planner import plan_session, request_constraints
from tonepath.selector import score_track, select_path
from tonepath.session import SessionRunner

FEEDBACK_ACTIONS: dict[str, FeedbackType] = {
    "quieter": "too-loud", "more-energy": "too-slow", "no-vocals": "no-vocals",
}


def _snapshot(
    store: TonepathStore, plan: SessionPlan, queue: list[CandidateScore], preferences: PreferenceSnapshot,
) -> dict[str, Any]:
    timing = measure_path(plan, queue)
    conflicts = []
    original_conflicts = []
    upcoming = []
    original = {phase.label: phase for phase in plan.phases}
    for item in queue[1:]:
        # A higher energy target can relax a guard. Check the original request too.
        phase = original[item.phase.label]
        if item.request_conflict:
            conflicts.append(item.track.id)
        original_item = item if item.phase == phase else score_track(
            store, item.track, phase, preferences=preferences, avoid_gloom=plan.request.avoid_gloom,
        )
        if original_item.request_conflict:
            original_conflicts.append(item.track.id)
        features = store.get_features(item.track.id)
        upcoming.append({
            "track_id": item.track.id, "phase": item.phase.label, "duration_sec": item.track.duration,
            "target_energy": item.phase.target_energy,
            "energy": features.energy if features else None,
            "vocalness": features.vocalness if features else None,
        })
    return {
        "queue": [item.track.id for item in queue], "upcoming": upcoming, "conflicts": conflicts,
        "original_conflicts": original_conflicts,
        "timing": asdict(timing), "timing_summary": timing.describe(plan.phases[-1].label),
    }


def _mean(rows: list[dict[str, Any]], metric: str) -> float | None:
    values = [row[metric] for row in rows]
    if not values or any(v is None or not isfinite(v) for v in values):
        return None
    return round(fmean(values), 4)


def _compare(before: float | None, after: float | None, *, higher: bool) -> dict[str, Any]:
    if before is None or after is None:
        direction = "unknown"
    elif before == after:
        direction = "unchanged"
    else:
        direction = "intended" if (after > before) == higher else "opposite"
    return {"before": before, "after": after, "direction": direction}


def evaluate_feedback(store: TonepathStore, prompt: str | None, action: str | None) -> list[dict[str, Any]]:
    """Start every action from the same queue and preferences, without persisting a session."""

    preferences = store.preference_snapshot()
    scenarios = load_benchmark_scenarios() if prompt is None else [{"id": "ad_hoc", "prompt": prompt}]
    reports = []
    for scenario in scenarios:
        plan = plan_session(scenario["prompt"])
        queue = select_path(store, plan, preferences=preferences)
        before = _snapshot(store, plan, queue, preferences)
        for name in ([action] if action else FEEDBACK_ACTIONS):
            metric = "vocalness" if name == "no-vocals" else "energy"
            report = {
                "scenario_id": scenario["id"], "prompt": plan.request.prompt, "action": name,
                "constraints": request_constraints(plan.request), "metric": metric, "before": before,
            }
            reports.append(report)
            if len(queue) < 2:
                report["status"] = "no_upcoming" if queue else "empty_path"
                continue
            if name == "no-vocals" and plan.request.no_vocals:
                report["status"] = "already_requested"
                continue

            runner = SessionRunner(
                store, plan.request.prompt, plan=plan, preferences=preferences,
                initial_queue=tuple(queue), save_history=False,
            )
            runner.apply_feedback(FEEDBACK_ACTIONS[name])
            after = _snapshot(store, plan, runner.queue, preferences)
            old_error = before["timing"]["difference_sec"]
            new_error = after["timing"]["difference_sec"]
            report.update(
                status="evaluated", after=after, next_changed=before["queue"][1:2] != after["queue"][1:2],
                new_conflicts=[i for i in after["conflicts"] if i not in before["conflicts"]],
                new_original_conflicts=[i for i in after["original_conflicts"] if i not in before["conflicts"]],
                error_change_sec=(
                    abs(new_error) - abs(old_error) if old_error is not None and new_error is not None else None
                ),
            )
            for window, size in (("next", 1), ("next_three", 3), ("remaining", None)):
                report[window] = _compare(
                    _mean(before["upcoming"][:size], metric), _mean(after["upcoming"][:size], metric),
                    higher=name == "more-energy",
                )
    return reports


def feedback_text(reports: list[dict[str, Any]], *, compact: bool) -> str:
    """Show direction separately from timing and conflicts, without claiming a listening win."""

    lines = ["On track 1 · Upcoming songs only · Estimated energy (+/-) or vocalness (v)"]
    for row in reports:
        label = row["scenario_id"] if compact else row["prompt"]
        title = f"{label} · {row['action']}"
        if row["status"] != "evaluated":
            lines.append(f"{title} · {row['status'].replace('_', ' ')}")
            continue
        lines.append(f"{title} · Next song {'changed' if row['next_changed'] else 'retained'}")
        windows = []
        for key, name in (("next", "Next"), ("next_three", "Next 3"), ("remaining", "Remaining")):
            data = row[key]
            if compact:
                windows.append(f"{name}: {data['direction']}")
            else:
                values = ["?" if data[k] is None else f"{data[k]:.4f}" for k in ("before", "after")]
                lines.append(f"  {name:<10} {values[0]} -> {values[1]}  {data['direction']}")
        if compact:
            lines.append("  " + " · ".join(windows))
        else:
            lines.append(f"  Before: {row['before']['timing_summary']}")
            lines.append(f"  After:  {row['after']['timing_summary']}")
        delta = row["error_change_sec"]
        if delta:
            lines.append(f"  Target error {'grew' if delta > 0 else 'shrank'} by {format_length(abs(delta))}")
        for field, label in (("new_conflicts", "adjusted"), ("new_original_conflicts", "original")):
            if row[field]:
                lines.append(f"  New conflicts with {label} request (track IDs): {row[field]}")
    if compact:
        for action in dict.fromkeys(r["action"] for r in reports):
            group = [r for r in reports if r["action"] == action]
            counts = Counter(
                r["remaining"]["direction"] if r["status"] == "evaluated" else r["status"] for r in group
            )
            lines.append(f"{action} · Remaining: " + ", ".join(f"{n} {k}" for k, n in counts.items()))
    return "\n".join(lines)
