"""Read-only checks on the complete queue a new playback request would get."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, replace
from typing import Any

from tonepath.benchmark import (
    Scenario, aggregate_result, check_result, evaluate_benchmark_scenario, load_benchmark_scenarios,
    no_duplicate_candidates,
)
from tonepath.db import TonepathStore
from tonepath.display import format_length, measure_path, queue_seconds
from tonepath.evaluation import (
    annotate_red_flags, annotate_yellow_flags, candidate_to_eval_row, profile_reasons, request_intent_payload,
)
from tonepath.models import PreferenceSnapshot, SessionPlan
from tonepath.planner import plan_session
from tonepath.selector import empty_path_guidance, select_path


def _queue_checks(rows: list[dict[str, Any]]) -> list[dict[str, object]]:
    """Group identical findings by one-based rank, including tracks beyond the opening."""

    findings: dict[tuple[str, str], list[int]] = defaultdict(list)
    for rank, row in enumerate(rows, 1):
        for flag in row["red_flags"]:
            findings["fail", flag].append(rank)
        for flag in row["yellow_flags"]:
            findings["warn", flag].append(rank)
        if row["missing_evidence"]:
            findings["warn", "Missing: " + ", ".join(row["missing_evidence"])].append(rank)
        if row["reaction"] == "disliked":
            findings["fail", "Disliked track in queue"].append(rank)
    return [check_result("queue", status, message, ranks) for (status, message), ranks in findings.items()]


def evaluate_paths(
    store: TonepathStore, preferences: PreferenceSnapshot, plan: SessionPlan | None, *, parser: str = "local",
    compare_preferences: bool = False,
) -> list[dict[str, Any]]:
    """Use identical checks for a built-in request alone or in the local suite."""

    scenarios = load_benchmark_scenarios()
    if compare_preferences:
        baseline = replace(preferences, rules=(), reactions={
            key: state for key, state in preferences.reactions.items() if state == "disliked"
        })

    def evaluate(request: SessionPlan, scenario: Scenario | None) -> dict[str, Any]:
        personal = _evaluate_path(store, request, preferences, parser=parser, scenario=scenario)
        if not compare_preferences:
            return personal
        plain = _evaluate_path(store, request, baseline, parser=parser, scenario=scenario)
        return _compare_paths(plain, personal)

    if plan is not None:
        return [evaluate(plan, next((s for s in scenarios if s["prompt"] == plan.request.prompt), None))]
    return [evaluate(plan_session(str(s["prompt"])), s) for s in scenarios]


def _risks(report: dict[str, Any]) -> dict[tuple, dict[str, Any]]:
    """Key findings by the affected song, not its changing queue position."""

    risks = {}
    for check in report["checks"]:
        if check["status"] == "pass":
            continue
        for rank in check["affected_ranks"] or [None]:
            track = report["queue"][rank - 1]["track"] if rank else {}
            key = (check["type"], check["status"], check["message"], track.get("id"))
            risks[key] = {
                "type": check["type"], "status": check["status"], "message": check["message"],
                "rank": rank, "track_id": track.get("id"), "display_label": track.get("display_label"),
            }
    return risks


def _compare_paths(baseline: dict[str, Any], personalized: dict[str, Any]) -> dict[str, Any]:
    def positions(report: dict[str, Any]) -> dict[int, dict[str, Any]]:
        return {row["track"]["id"]: {"rank": rank, "phase": row["phase"]}
                for rank, row in enumerate(report["queue"], 1)}

    before, after = positions(baseline), positions(personalized)
    labels = {row["track"]["id"]: row["track"]["display_label"]
              for report in (baseline, personalized) for row in report["queue"]}
    old, new = _risks(baseline), _risks(personalized)
    return {
        "baseline": baseline,
        "personalized": personalized,
        "changes": [
            {"track_id": tid, "display_label": label, "before": before.get(tid), "after": after.get(tid)}
            for tid, label in labels.items() if before.get(tid) != after.get(tid)
        ],
        "new_risks": [risk for key, risk in new.items() if key not in old],
        "removed_risks": [risk for key, risk in old.items() if key not in new],
    }


def _evaluate_path(
    store: TonepathStore,
    plan: SessionPlan,
    preferences: PreferenceSnapshot,
    *,
    parser: str = "local",
    scenario: Scenario | None = None,
) -> dict[str, Any]:
    preferences = preferences.after_reset(store.preference_generation())
    queue = select_path(store, plan, preferences=preferences)
    timing = measure_path(plan, queue)
    phases = []
    checks = []
    for phase in plan.phases:
        segment = [item for item in queue if item.phase.label == phase.label]
        phases.append({"phase": phase.label, "tracks": len(segment), "duration_sec": queue_seconds(segment)})
        if queue and not segment:
            level = "fail" if phase == plan.phases[-1] else "warn"
            checks.append(check_result("phase_coverage", level, f"No tracks for {phase.label}.", []))

    rows: list[dict[str, Any]] = []
    for item in queue:
        row: dict[str, Any] = candidate_to_eval_row(store, item)
        duration = queue_seconds([item])
        features = row["features"]
        missing = [key for key in ("energy", "bpm", "loudness", "vocalness") if features[key] is None]
        if duration is None:
            missing.append("duration")
        rows.append({
            **row, "duration_sec": duration, "missing_evidence": missing,
            "reaction": preferences.reactions.get(item.track.id),
        })
    annotate_red_flags(rows, no_vocals=plan.request.no_vocals)
    annotate_yellow_flags(rows, no_vocals=plan.request.no_vocals)
    for row in rows:
        # The selector may also explain the same risk in sleep-specific language.
        row["yellow_flags"].extend(
            reason for reason in row["reasons"]
            if reason.startswith("semantic risk:") and reason.endswith("low-stimulation phase")
        )
    intent = request_intent_payload(plan)
    if not rows:
        checks.append(check_result("empty_path", "fail", empty_path_guidance(store), []))
    else:
        if scenario is not None:
            benchmark = evaluate_benchmark_scenario(scenario, intent, rows)
            checks.extend(benchmark["checks"])
        if not any(check["type"] == "no_duplicate_candidates" for check in checks):
            checks.append(no_duplicate_candidates({"type": "no_duplicate_candidates"}, rows))
        checks.extend(_queue_checks(rows))
    opening = [check for check in checks if any(rank <= 3 for rank in check["affected_ranks"])]
    return {
        "scenario_id": scenario["id"] if scenario else "ad_hoc",
        "prompt": plan.request.prompt,
        "parser": parser,
        "intent": {**intent, "duration_min": timing.target_sec // 60 if timing.target_sec is not None else None},
        "timing": asdict(timing),
        "timing_summary": timing.describe(plan.phases[-1].label),
        "phases": phases,
        "queue": rows,
        "first_three": aggregate_result(opening) if rows else None,
        "preferences": {
            "active_rules": len(preferences.rules),
            "rule_adjusted_tracks": sum(bool(profile_reasons(row)) for row in rows),
            "liked_tracks": sum(row["reaction"] == "liked" for row in rows),
        },
        "checks": checks,
        "result": aggregate_result(checks),
    }


def path_report_text(report: dict[str, Any], *, compact: bool = False) -> str:
    """Summarize a queue; retain rank-specific issues even in the compact suite."""

    rows = report["queue"]
    heading = report["scenario_id"] if compact else report["prompt"]
    lines = [
        f"{report['result']} · {heading} · parser: {report['parser']}",
        report["timing_summary"],
        f"{len(rows)} tracks · First three: {report['first_three'] or 'n/a'}",
    ]
    if not compact:
        intent = report["intent"]
        constraints = ", ".join(intent["constraints"]) or "no extra constraints"
        lines.append(f"{intent['source_state']} -> {intent['target_state']} · {constraints}")
        segments = []
        for phase in report["phases"]:
            seconds = phase["duration_sec"]
            length = format_length(seconds) if seconds is not None else "unknown"
            segments.append(f"{phase['phase']} ({phase['tracks']}, {length})")
        lines.append(" -> ".join(segments))
        prefs = report["preferences"]
        lines.append(f"Liked: {prefs['liked_tracks']} · Active rules: {prefs['active_rules']} · "
                     f"Tracks scored by rules: {prefs['rule_adjusted_tracks']}")
        for rank, row in enumerate(rows[:3], 1):
            lines.append(f"{rank}. {row['track']['display_label']} · {row['phase']} · {row['confidence']} confidence")
    for check in report["checks"]:
        if check["status"] != "pass":
            ranks = ", ".join(map(str, check["affected_ranks"]))
            suffix = f" (tracks {ranks})" if ranks else ""
            lines.append(f"  {check['status'].upper()}: {check['message']}{suffix}")
    return "\n".join(lines)


def comparison_text(pair: dict[str, Any], *, compact: bool = False) -> str:
    """Show the effect of Likes and applied rules without judging musical taste."""

    lines = []
    for key in ("baseline", "personalized"):
        lines.append(f"{key.title()}: {path_report_text(pair[key], compact=compact)}")
    if not pair["changes"]:
        lines.append("Same tracks, order and phases.")
    for change in pair["changes"]:
        before, after = change["before"], change["after"]
        action = "Added" if not before else "Removed" if not after else "Moved"
        positions = " -> ".join(f"#{p['rank']} {p['phase']}" for p in (before, after) if p)
        lines.append(f"{action}: {change['display_label']} · {positions}")
    for label, key in (("New risk", "new_risks"), ("Removed risk", "removed_risks")):
        for risk in pair[key]:
            where = f"#{risk['rank']} {risk['display_label']} · " if risk["rank"] else ""
            lines.append(f"{label}: {where}{risk['message']}")
    return "\n".join(lines)
