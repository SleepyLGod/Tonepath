"""Read-only listening cues for the strongest sustained passage in each song."""

import json
from math import isfinite
from typing import Any

from tonepath.benchmark import load_benchmark_scenarios
from tonepath.db import TonepathStore
from tonepath.display import display_label
from tonepath.models import Track
from tonepath.planner import plan_session
from tonepath.selector import select_path


def _measure(store: TonepathStore, track: Track) -> tuple[str, dict[str, float]]:
    if track.duration is not None and track.duration < 45:
        return "too_short", {}
    record = next((
        r for r in store.list_enrichment(track.id)
        if r.tier == "features" and r.field == "sections:loudness" and r.source == "ffmpeg-ebur128"
    ), None)
    if record is None:
        return "missing", {}
    try:
        data = json.loads(record.value)
    except json.JSONDecodeError:
        return "invalid", {}
    fields = ("strongest_start_sec", "strongest_lufs", "integrated_lufs", "previous_lufs", "body_lufs", "opening_lufs")
    if not isinstance(data, dict) or not all(key in data for key in fields):
        return "incomplete", {}
    if any(type(data[k]) not in (int, float) or not isfinite(data[k]) for k in fields):
        return "invalid", {}
    start = data["strongest_start_sec"]
    if not isinstance(start, int) or start < 15 or (track.duration is not None and start + 30 > track.duration + 0.5):
        return "invalid", {}
    level = data["strongest_lufs"]
    return "measured", {
        **{key: data[key] for key in fields},
        "vs_track_lu": round(level - data["integrated_lufs"], 2),
        "vs_previous_lu": round(level - data["previous_lufs"], 2),
    }


def _review_reasons(evidence: dict[str, float]) -> list[str]:
    # Listening prompts, not penalties. A fade-in or a return to normal is not enough.
    reasons = []
    if evidence["vs_track_lu"] >= 6:
        reasons.append("above_track")
    # Keep the previous 15 seconds entirely outside the opening.
    if (evidence["strongest_start_sec"] >= 30
            and evidence["vs_previous_lu"] >= 6 and evidence["vs_track_lu"] >= 3):
        reasons.append("local_rise")
    return reasons


def evaluate_sections(store: TonepathStore, prompt: str | None) -> list[dict[str, Any]]:
    """Inspect normal local queues without reanalyzing files or changing selection."""

    preferences = store.preference_snapshot()
    scenarios = load_benchmark_scenarios() if prompt is None else [{"id": "ad_hoc", "prompt": prompt}]
    reports = []
    for scenario in scenarios:
        plan = plan_session(scenario["prompt"])
        quiet = plan.request.quiet or plan.request.target_state in {"calm", "focus"}
        rows = []
        for item in select_path(store, plan, preferences=preferences):
            status, evidence = _measure(store, item.track)
            rows.append({
                "track_id": item.track.id, "label": display_label(item.track), "phase": item.phase.label,
                "status": status, "evidence": evidence,
                "reasons": _review_reasons(evidence) if quiet and evidence else [],
            })
        reports.append({
            "scenario_id": scenario["id"], "prompt": plan.request.prompt, "low_stimulation": quiet,
            "measured": sum(row["status"] == "measured" for row in rows), "queue": rows,
        })
    return reports


def sections_text(reports: list[dict[str, Any]], *, compact: bool) -> str:
    """Show where to listen and distinguish missing evidence from unflagged passages."""

    lines = ["Strongest middle 15s · Listening cues only, not playback or ranking changes."]
    statuses = set()
    review_ids = []
    for report in reports:
        label = report["scenario_id"] if compact else report["prompt"]
        rows = report["queue"]
        if not rows:
            lines.append(f"{label} · No playable tracks")
            continue
        flagged = [row["track_id"] for row in rows if row["reasons"]]
        review_ids.extend(flagged)
        context = f"{len(flagged)} to review" if report["low_stimulation"] else "comparison only"
        if not report["measured"]:
            context = "insufficient evidence"
        lines.append(f"{label} · {report['measured']}/{len(rows)} measured · {context}")
        for rank, row in enumerate(rows, 1):
            statuses.add(row["status"])
            if compact and not row["reasons"]:
                continue
            lines.append(f"  {rank}. {row['label']} · {row['phase']}")
            data = row["evidence"]
            if not data:
                lines.append("     Not measured: " + row["status"].replace("_", " "))
                continue
            minute, second = divmod(data["strongest_start_sec"], 60)
            reasons = "".join(" · " + reason.replace("_", " ") for reason in row["reasons"])
            lines.append(
                f"     {minute}:{second:02} · {data['strongest_lufs']:.1f} LUFS · "
                f"{data['vs_track_lu']:+.1f} LU vs track · {data['vs_previous_lu']:+.1f} LU vs prior 15s{reasons}"
            )
    if compact and review_ids:
        lines.append(f"To review: {len(review_ids)} queue positions · {len(set(review_ids))} distinct tracks")
    if statuses & {"incomplete", "invalid"}:
        lines.append("Refresh section evidence: tonepath analyze --features sections --force")
    elif "missing" in statuses:
        lines.append("Missing evidence: tonepath analyze --features sections --only-missing")
    return "\n".join(lines)
