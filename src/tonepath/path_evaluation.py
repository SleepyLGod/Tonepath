"""Read-only checks on the complete queue a new playback request would get."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, replace
from itertools import combinations
from math import isfinite
from statistics import fmean
from typing import Any

from tonepath.affect import AFFECT_FIELDS, affect_profile_from_enrichment
from tonepath.benchmark import (
    Scenario, aggregate_result, check_result, evaluate_benchmark_scenario, load_benchmark_scenarios,
    no_duplicate_candidates,
)
from tonepath.db import TonepathStore
from tonepath.display import display_label, format_length, measure_path, queue_seconds
from tonepath.evaluation import (
    annotate_red_flags, annotate_yellow_flags, candidate_to_eval_row, duplicate_recording_ranks, profile_reasons,
    request_intent_payload,
)
from tonepath.library import RecordingKey, recording_key
from tonepath.models import CandidateScore, PreferenceSnapshot, SessionPlan, Track
from tonepath.planner import plan_session
from tonepath.selector import TIMING_SCORE_WINDOW, empty_path_guidance, recommendation_tracks, score_track, select_path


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


def _without_likes(preferences: PreferenceSnapshot) -> PreferenceSnapshot:
    return replace(preferences, reactions={
        key: state for key, state in preferences.reactions.items() if state == "disliked"
    })


def evaluate_paths(
    store: TonepathStore, preferences: PreferenceSnapshot, plan: SessionPlan | None, *, parser: str = "local",
    compare_preferences: bool = False,
) -> list[dict[str, Any]]:
    """Use identical checks for a built-in request alone or in the local suite."""

    scenarios = load_benchmark_scenarios()
    if compare_preferences:
        baseline = replace(_without_likes(preferences), rules=())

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


def _queue_changes(baseline: dict[str, Any], comparison: dict[str, Any]) -> list[dict[str, Any]]:
    def positions(report: dict[str, Any]) -> dict[int, dict[str, Any]]:
        return {row["track"]["id"]: {"rank": rank, "phase": row["phase"]}
                for rank, row in enumerate(report["queue"], 1)}

    before, after = positions(baseline), positions(comparison)
    labels = {row["track"]["id"]: row["track"]["display_label"]
              for report in (baseline, comparison) for row in report["queue"]}
    return [
        {"track_id": tid, "display_label": label, "before": before.get(tid), "after": after.get(tid)}
        for tid, label in labels.items() if before.get(tid) != after.get(tid)
    ]


def _compare_paths(baseline: dict[str, Any], personalized: dict[str, Any]) -> dict[str, Any]:
    old, new = _risks(baseline), _risks(personalized)
    return {
        "baseline": baseline,
        "personalized": personalized,
        "changes": _queue_changes(baseline, personalized),
        "new_risks": [risk for key, risk in new.items() if key not in old],
        "removed_risks": [risk for key, risk in old.items() if key not in new],
    }


_CONSTRAINT_AXES = {
    "avoid_vocals": ("vocalness",),
    "low_stimulation": ("energy", "loudness", "bpm"),
    "avoid_gloom": ("darkness", "sadness", "tension", "valence"),
    "gentle_uplift": ("darkness", "tension", "warmth", "valence"),
}


def _constraint_evidence(
    store: TonepathStore, tracks: list[Track], constraint: str, pair: dict[str, Any],
) -> dict[str, Any]:
    """Compare track means with the available range, never filling missing estimates with zero."""

    axes = _CONSTRAINT_AXES.get(constraint, ())
    if not axes:
        return {}
    values: dict[str, dict[int, float]] = {axis: {} for axis in axes}
    needs_affect = any(axis in AFFECT_FIELDS for axis in axes)
    for track in tracks:
        if track.id is None:
            continue
        features = store.get_features(track.id)
        affect = affect_profile_from_enrichment(store.list_enrichment(track.id)) if needs_affect else {}
        for axis in axes:
            field = "valence_estimate" if axis == "valence" else axis
            value = affect.get(axis) if axis in AFFECT_FIELDS else getattr(features, field, None)
            if value is not None and isfinite(value):
                values[axis][track.id] = value

    evidence = {}
    for axis, known in values.items():
        stats: dict[str, Any] = {
            "range": [min(known.values()), max(known.values())] if known else None,
            "known_candidates": len(known),
        }
        for key in ("baseline", "comparison"):
            ids = [row["track"]["id"] for row in pair[key]["queue"]]
            sample = [known[i] for i in ids if i in known]
            stats[key] = {"count": len(sample), "mean": fmean(sample) if sample else None}
        evidence[axis] = stats
    return evidence


def _eligible_tracks(store: TonepathStore, preferences: PreferenceSnapshot, plan: SessionPlan) -> list[Track]:
    """Mirror the initial playback pool before phase picks and duplicate removal."""

    tracks = recommendation_tracks(store, preferences)
    if plan.request.time_mode != "default":
        measured = [t for t in tracks if t.duration and isfinite(t.duration) and t.duration > 0]
        return measured or tracks
    return tracks


def compare_requests(
    store: TonepathStore, preferences: PreferenceSnapshot, baseline: SessionPlan, comparison: SessionPlan,
) -> dict[str, Any]:
    """Compare two local paths, isolating a single parsed constraint when possible."""

    preferences = preferences.after_reset(store.preference_generation())
    left, right = (evaluate_paths(store, preferences, plan)[0] for plan in (baseline, comparison))
    before, after = (set(report["intent"]["constraints"]) for report in (left, right))
    changed = before ^ after
    context = [
        field for field in ("source_state", "target_state", "duration_sec", "time_mode")
        if getattr(baseline.request, field) != getattr(comparison.request, field)
    ]
    pair = {
        "baseline": left, "comparison": right, "changes": _queue_changes(left, right),
        "added": sorted(after - before), "removed": sorted(before - after),
        "context_changed": context, "phases_changed": baseline.phases != comparison.phases,
        "scoring": [], "evidence": {},
    }
    if context or len(changed) != 1:
        return {**pair, "effect": "not_isolated"}

    # Probe the same pool for every phase, before earlier picks consume tracks.
    tracks = _eligible_tracks(store, preferences, baseline)
    if not tracks:
        return {**pair, "effect": "no_candidates"}

    scoring = []
    for a, b in zip(baseline.phases, comparison.phases, strict=True):
        deltas = []
        conflicts_changed = 0
        for track in tracks:
            old = score_track(store, track, a, preferences=preferences, request=baseline.request)
            new = score_track(store, track, b, preferences=preferences, request=comparison.request)
            deltas.append(round(new.score - old.score, 10))
            conflicts_changed += old.request_conflict != new.request_conflict
        scoring.append({
            "phase": a.label, "compared": len(tracks),
            "scores_changed": sum(d != 0 for d in deltas), "conflicts_changed": conflicts_changed,
            "uniform_shift": deltas[0] != 0 and all(delta == deltas[0] for delta in deltas),
        })

    changed_scores = any(row["scores_changed"] or row["conflicts_changed"] for row in scoring)
    return {
        **pair, "scoring": scoring, "evidence": _constraint_evidence(store, tracks, next(iter(changed)), pair),
        "effect": "scoring_changed" if changed_scores else "no_scoring_change",
    }


def _opening_choices(
    store: TonepathStore, preferences: PreferenceSnapshot, plan: SessionPlan, first: CandidateScore,
    picked: set[RecordingKey],
) -> dict[str, Any]:
    """Count nearby scores for the actual opening phase, not guaranteed time-compatible swaps."""

    scores = {}
    for track in _eligible_tracks(store, preferences, plan):
        item = score_track(store, track, first.phase, preferences=preferences, request=plan.request)
        if not item.request_conflict:
            key = recording_key(track)
            if key not in scores or item.score > scores[key]:
                scores[key] = item.score
    cutoff = max(scores.values(), default=0) - TIMING_SCORE_WINDOW
    close = {key for key, score in scores.items() if score >= cutoff}
    close.discard(recording_key(first.track))
    return {
        "phase": first.phase.label, "opener": display_label(first.track), "conflict": first.request_conflict,
        "conflict_free": len(scores), "close_alternatives": len(close), "outside_queue": len(close - picked),
    }


def _repetition_group(
    store: TonepathStore, preferences: PreferenceSnapshot, plans: list[SessionPlan],
) -> dict[str, Any]:
    paths = []
    openings = defaultdict(list)
    songs = set()
    selections = []
    for plan in plans:
        queue = select_path(store, plan, preferences=preferences)
        row = {
            "prompt": plan.request.prompt, "goal": plan.request.target_state,
            "queue": [item.track.id for item in queue],
        }
        paths.append(row)
        if not queue:
            continue
        opener = recording_key(queue[0].track)
        keys = {recording_key(item.track) for item in queue}
        row.update(_opening_choices(store, preferences, plan, queue[0], keys))
        songs.update(keys)
        openings[opener].append(len(paths) - 1)
        selections.append((plan.request.target_state, opener, keys))

    def overlap(*, cross_goal: bool) -> dict[str, Any]:
        pairs = same = 0
        total = 0.0
        for (goal, first, left), (other, second, right) in combinations(selections, 2):
            if cross_goal and goal == other:
                continue
            pairs += 1
            same += first == second
            total += len(left & right) / len(left | right)
        return {"pairs": pairs, "same_opener": same, "mean_overlap": total / pairs if pairs else None}

    return {
        "paths": paths, "nonempty": len(selections), "distinct_tracks": len(songs),
        "distinct_openers": len(openings),
        "openers": [
            {"label": paths[indices[0]]["opener"], "count": len(indices), "path_indices": indices}
            for indices in sorted(openings.values(), key=len, reverse=True)
        ],
        "all_pairs": overlap(cross_goal=False), "cross_goal": overlap(cross_goal=True),
    }


def evaluate_repetition(store: TonepathStore, prompts: list[str]) -> dict[str, Any]:
    """Measure full local paths with Likes and rules switched independently, retaining Dislikes."""

    if not prompts:
        prompts = [str(s["prompt"]) for s in load_benchmark_scenarios()]
    plans = [plan_session(prompt) for prompt in prompts]
    preferences = store.preference_snapshot()
    rules_only = _without_likes(preferences)
    modes = {
        "baseline": replace(rules_only, rules=()), "likes_only": replace(preferences, rules=()),
        "rules_only": rules_only, "personalized": preferences,
    }
    return {name: _repetition_group(store, prefs, plans) for name, prefs in modes.items()}


def repetition_text(report: dict[str, Any]) -> str:
    """Separate repeated openings, shared songs and the availability of other choices."""

    current = report["personalized"]
    lines = [f"Repetition · {len(current['paths'])} local requests · Dislikes always excluded"]
    if not current["nonempty"]:
        return "\n".join([*lines, "No playable paths. Check the library and Disliked tracks."])
    lines.append("Mode           Openers   Tracks   Same start   Overlap   Across goals")
    for mode, group in report.items():
        label = mode.replace("_", " ").title()
        ratios = []
        for key in ("all_pairs", "cross_goal"):
            value = group[key]["mean_overlap"]
            ratios.append(f"{value:.1%}" if value is not None else "n/a")
        pairs = group["all_pairs"]
        same = f"{pairs['same_opener']}/{pairs['pairs']}" if pairs["pairs"] else "n/a"
        lines.append(
            f"{label:14} {group['distinct_openers']:>3}/{group['nonempty']:<5}"
            f"{group['distinct_tracks']:>6} {same:>12} {ratios[0]:>9} {ratios[1]:>14}"
        )
    lines.extend([
        "\nCurrent openers · pool excludes known conflicts",
        f"Close = other songs within {TIMING_SCORE_WINDOW:g} point of the best score, before timing.",
        "New = close songs not already in the queue.",
    ])
    for opening in current["openers"]:
        lines.append(f"\n{opening['count']}x  {opening['label']}")
        lines.append("Pool  Close  New   Request")
        for index in opening["path_indices"]:
            row = current["paths"][index]
            lines.append(
                f"{row['conflict_free']:>4} {row['close_alternatives']:>6} {row['outside_queue']:>4}   {row['prompt']}"
            )
    return "\n".join(lines)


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
            "reaction": preferences.reaction_for(item.track),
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
        duplicates = duplicate_recording_ranks(queue)
        if scenario is not None:
            benchmark = evaluate_benchmark_scenario(scenario, intent, rows, duplicate_ranks=duplicates)
            checks.extend(benchmark["checks"])
        if not any(check["type"] == "no_duplicate_candidates" for check in checks):
            checks.append(no_duplicate_candidates({"type": "no_duplicate_candidates"}, rows, duplicate_ranks=duplicates))
        # Selection can flag a phase-specific conflict below an independent audit threshold.
        conflicts = [rank for rank, item in enumerate(queue, 1) if item.request_conflict or item.is_fallback]
        if conflicts:
            checks.append(check_result(
                "request_conflict", "warn", "Selected despite a conflict with the request or phase.", conflicts,
            ))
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


def request_comparison_text(pair: dict[str, Any]) -> str:
    """Show recognition, candidate scoring and playback outcomes separately."""

    lines = ["Request comparison · local · same preferences"]
    for key in ("baseline", "comparison"):
        report = pair[key]
        lines.append(f"{key.title()}: {report['prompt']}")
        lines.append(f"  {report['intent']['target_state']} · {len(report['queue'])} tracks · {report['timing_summary']}")
    delta = [f"+{name}" for name in pair["added"]] + [f"-{name}" for name in pair["removed"]]
    lines.append("Parsed constraints: " + (", ".join(delta) or "no change"))
    if pair["context_changed"]:
        lines.append("Also changed: " + ", ".join(pair["context_changed"]))
    lines.append("Phase plan: " + ("changed" if pair["phases_changed"] else "unchanged"))
    if pair["effect"] == "not_isolated":
        lines.append("Not isolated: change one constraint and keep the same goal, starting state and timing.")
    elif pair["effect"] == "no_scoring_change":
        lines.append(f"No scoring change across {pair['scoring'][0]['compared']} tracks and {len(pair['scoring'])} phases.")
    else:
        for row in pair["scoring"]:
            uniform = " (same shift)" if row["uniform_shift"] else ""
            lines.append(f"{row['phase']}: {row['scores_changed']}/{row['compared']} scores changed{uniform}, "
                         f"{row['conflicts_changed']} conflicts changed.")
    if not pair["baseline"]["queue"] and not pair["comparison"]["queue"]:
        lines.append("No candidates to compare.")
        lines.append(pair["baseline"]["checks"][0]["message"])
    elif pair["changes"]:
        added = sum(c["before"] is None for c in pair["changes"])
        removed = sum(c["after"] is None for c in pair["changes"])
        moved = len(pair["changes"]) - added - removed
        lines.append(f"Queue: {added} added, {removed} removed, {moved} moved. See --json for details.")
    else:
        lines.append("Same tracks, order and phases.")
    if pair["evidence"]:
        lines.append("Queue averages (known/total) · candidate range")
        for axis, stats in pair["evidence"].items():
            means = []
            for key in ("baseline", "comparison"):
                mean = stats[key]["mean"]
                coverage = f"{stats[key]['count']}/{len(pair[key]['queue'])}"
                means.append(f"{mean:.3f} ({coverage})" if mean is not None else "unknown")
            span = stats["range"]
            bounds = f"{span[0]:.3f} to {span[1]:.3f}" if span else "unknown"
            lines.append(f"  {axis}: {means[0]} -> {means[1]} · {bounds}")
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
