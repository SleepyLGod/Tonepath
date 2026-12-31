"""Deterministic track selection for state paths."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import isfinite

from tonepath.affect import affect_phase_fit, affect_profile_from_enrichment
from tonepath.db import TonepathStore
from tonepath.library import RecordingKey, library_scope, recording_key, without_disliked_tracks
from tonepath.models import (
    AUDIO_SEPARATOR_FEATURE_SOURCE, DEMUCS_FEATURE_SOURCE, ESSENTIA_VOICE_FEATURE_SOURCE,
    CandidateScore, EnrichmentRecord, FeedbackType, PreferenceSnapshot, ProfileRule,
    SessionPlan, SessionPhase, SessionRequest, Track, TrackFeatures, loudness_to_unit,
)
from tonepath.readiness import prepared_ids
from tonepath.scanner import file_available


EnergyFeedback = tuple[FeedbackType, Sequence[CandidateScore]]

QUIET_GENRES = ("ambient", "classical", "instrumental", "lofi", "lo-fi", "downtempo")
TIMING_SCORE_WINDOW = 1.0
LOW_VOCALNESS_LIMIT = 0.4
# A Like can offset a small fit gap (e.g. 0.05 on one normalized feature).
LIKE_BONUS = 0.05
VOCAL_HEAVY_GENRES = ("pop", "rap", "hip-hop", "r&b")
LOW_STIM_PHASES = {"focus", "decompress", "soften", "settle", "calm", "hold"}
STRICT_LOW_STIM_PHASES = {"soften", "settle", "calm", "hold"}
SLEEP_CALM_PHASES = {"soften", "settle", "calm"}
SEMANTIC_RISK_ORDER = (
    "march_like",
    "choral_or_vocal_ensemble",
    "epic_or_dramatic",
    "anthem_or_ceremonial",
    "showpiece_or_vivace",
)
SEMANTIC_RISK_TEXT_TOKENS = {
    "march_like": ("march", "marche", "military", "militaire"),
    "choral_or_vocal_ensemble": ("choral", "choir", "chorus", "voices", "vocal ensemble"),
    "epic_or_dramatic": ("epic", "dramatic", "drama", "trailer"),
    "anthem_or_ceremonial": ("anthem", "ceremonial", "ceremony", "hymn", "ode to joy", "praise to joy"),
    "showpiece_or_vivace": ("showpiece", "virtuoso", "vivace", "presto", "finale", "allegro"),
}
SEMANTIC_RISK_TAGS = {
    "choral_or_vocal_ensemble": {"choir": 0.25, "choral": 0.25, "voice": 0.55, "vocal": 0.55},
    "epic_or_dramatic": {"epic": 0.15, "dramatic": 0.12, "drama": 0.12, "trailer": 0.12, "action": 0.18},
    "anthem_or_ceremonial": {"anthem": 0.12, "ceremonial": 0.12},
    "showpiece_or_vivace": {"virtuoso": 0.12, "fast": 0.45, "allegro": 0.12, "showpiece": 0.12},
}
SLEEP_CALM_RISK_LABELS = {
    "march_like": "march-like",
    "choral_or_vocal_ensemble": "vocal ensemble",
    "epic_or_dramatic": "dramatic",
    "anthem_or_ceremonial": "ceremonial",
    "showpiece_or_vivace": "allegro/showpiece",
}


def recommendation_tracks(
    store: TonepathStore, preferences: PreferenceSnapshot, *, excluded_track_ids: set[int] | None = None,
    played_audio: set[str] | None = None,
    diagnostic: bool = False, require_tags: bool | None = None,
) -> list[Track]:
    """Filter by analysis without losing Dislikes attached to unprepared copies."""

    tracks, _ = library_scope(store, effective_metadata=True)
    used_ids = excluded_track_ids or set()
    used_keys: set[RecordingKey] = set(played_audio or ())
    if used_ids:
        used_keys.update(recording_key(track) for track in tracks if track.id in used_ids)
    tracks = [track for track in tracks if file_available(track.path)]
    ready = prepared_ids(store, tracks, require_tags)
    # Only diagnostic samples may explain a completely unprepared library.
    return [
        track for track in without_disliked_tracks(tracks, preferences)
        if (track.id in ready or (diagnostic and not ready))
        and recording_key(track) not in used_keys
    ]


def select_path(
    store: TonepathStore,
    plan: SessionPlan,
    limit_per_phase: int | None = None,
    excluded_track_ids: set[int] | None = None,
    profile_enabled: bool = True,
    *,
    played_audio: set[str] | None = None,
    preferences: PreferenceSnapshot | None = None,
    require_tags: bool | None = None,
    diagnostic: bool = False,
    elapsed_sec: float = 0,
    remaining_slots: Mapping[str, int] | None = None,
    base_plan: SessionPlan | None = None,
    energy_feedback: EnergyFeedback | None = None,
    previous_error_sec: int | None = None,
) -> list[CandidateScore]:
    """Use whole-song time budgets unless the caller requests fixed phase counts."""

    preferences = preferences or store.preference_snapshot()
    tracks = recommendation_tracks(
        store, preferences, excluded_track_ids=excluded_track_ids, played_audio=played_audio,
        require_tags=require_tags, diagnostic=diagnostic,
    )
    return select_from_tracks(
        store, plan, tracks, preferences, limit_per_phase=limit_per_phase, profile_enabled=profile_enabled,
        elapsed_sec=elapsed_sec, remaining_slots=remaining_slots, base_plan=base_plan,
        energy_feedback=energy_feedback, previous_error_sec=previous_error_sec,
    )


def fit_order(candidate: CandidateScore) -> tuple[bool, float]:
    """Prefer a conflict-free fit before comparing scores within each tier."""

    return candidate.request_conflict, -candidate.score


@dataclass(frozen=True, slots=True)
class _TrackEvidence:
    track: Track
    features: TrackFeatures | None
    semantic_risks: list[str]
    affect_profile: dict[str, float]


def _read_evidence(store: TonepathStore, track: Track) -> _TrackEvidence:
    if track.id is None:
        raise ValueError("Track must be persisted before scoring.")
    enrichment = store.list_enrichment(track.id)
    return _TrackEvidence(
        track,
        store.get_features(track.id),
        low_stimulation_semantic_risks(track, enrichment),
        affect_profile_from_enrichment(enrichment),
    )


def select_from_tracks(
    store: TonepathStore, plan: SessionPlan, tracks: list[Track], preferences: PreferenceSnapshot, *,
    limit_per_phase: int | None = None, profile_enabled: bool = True, elapsed_sec: float = 0,
    remaining_slots: Mapping[str, int] | None = None, base_plan: SessionPlan | None = None,
    energy_feedback: EnergyFeedback | None = None, previous_error_sec: int | None = None,
) -> list[CandidateScore]:
    """Rank an already eligible pool, shared by playback and engine comparisons."""

    selected: list[CandidateScore] = []
    timed = limit_per_phase is None and plan.request.time_mode != "default"
    if timed:
        measured = [track for track in tracks if track.duration and isfinite(track.duration) and track.duration > 0]
        if measured:
            tracks = measured
        else:
            timed = False
    remaining = {recording_key(track) for track in tracks}
    evidence: dict[int | None, _TrackEvidence] = {}
    rules = preferences.rules if profile_enabled else ()
    transition: list[CandidateScore] = []
    recovery = None
    for phase, original in zip(plan.phases, (base_plan or plan).phases, strict=True):
        last = phase.label == plan.phases[-1].label
        slots = len(remaining)
        if remaining_slots is not None:
            slots = min(slots, remaining_slots.get(phase.label, 0))
        if not slots:
            continue
        # On a rebuild, provisionally include the unused transition slot.
        capacity = slots + 1 if last and transition and slots < len(remaining) else slots
        if timed and not last and (len(remaining) <= 1 or elapsed_sec >= phase.end_sec):
            continue
        # Every eligible track competes in the first active phase. A rebuild with
        # no remaining slots needs no evidence at all.
        if not evidence:
            evidence = {track.id: _read_evidence(store, track) for track in tracks}
        # Preserve the original safety thresholds and any later no-vocals request.
        guard = replace(phase, target_energy=min(original.target_energy, phase.target_energy))
        candidates = [
            _score_track(
                item, phase, guard=guard, request=plan.request,
                liked=preferences.reaction_for(item.track) == "liked", rules=rules,
            )
            for item in evidence.values()
            if recording_key(item.track) in remaining
        ]
        # Preferences and timing break ties within a fit tier, never across tiers.
        candidates.sort(key=fit_order)
        ranked: dict[RecordingKey, CandidateScore] = {}
        for candidate in candidates:
            ranked.setdefault(recording_key(candidate.track), candidate)
        landing = timed and last and plan.request.time_mode == "arrival"
        if not timed:
            if limit_per_phase is not None:
                capacity = min(capacity, limit_per_phase)
            elif remaining_slots is None:
                capacity = min(capacity, 2)
        elif landing:
            capacity = 1
        else:
            # Leave a song for the destination even in a very small library.
            capacity = min(capacity, len(remaining) - int(not last))
        options = list(ranked.values())
        start = len(selected)
        time_left = plan.request.duration_sec - elapsed_sec
        for index in range(capacity):
            if timed and not landing:
                gap = phase.end_sec - elapsed_sec
                internal = phase.end_sec < plan.request.duration_sec
                choice = _next_whole_track(options, gap, required=last and index == 0, internal=internal)
                if choice is None:
                    if (
                        index == 0 and elapsed_sec > 0 and plan.request.time_mode == "duration"
                        and len(plan.phases) == 3 and phase == plan.phases[1]
                    ):
                        transition = options
                    break
                if internal and not selected and choice > 0 and energy_feedback:
                    action, upcoming = energy_feedback
                    choice = _feedback_handoff(evidence, options, choice, gap, action, upcoming[0])
            else:
                choice = 0
            candidate = options.pop(choice)
            if candidate.request_conflict:
                candidate = replace(candidate, reasons=(
                    *candidate.reasons, "fallback: no remaining track without a known conflict for this phase",
                ))
            selected.append(candidate)
            remaining.remove(recording_key(candidate.track))
            elapsed_sec += candidate.track.duration or 0
        if last and transition:
            bridged = _bridge_transition(selected, start, transition, time_left)
            if not bridged and len(selected) - start > slots:
                elapsed_sec -= selected.pop().track.duration or 0
        if timed and previous_error_sec is not None and not landing and phase.end_sec == plan.request.duration_sec:
            gap = phase.end_sec - elapsed_sec
            if len(selected) > start and round(gap) > abs(previous_error_sec):
                recovery = options, len(selected), gap
    if recovery:
        # Pick the landing song first so optional music can never displace it.
        reserve, boundary, shortfall = recovery
        available = [c for c in reserve if recording_key(c.track) in remaining]
        selected[boundary:boundary] = _recover_time(
            store, evidence, available, shortfall, selected[boundary - 1], energy_feedback,
        )
    return selected


def _recover_time(
    store: TonepathStore, evidence: Mapping[int | None, _TrackEvidence], options: list[CandidateScore],
    gap: float, tail: CandidateScore, energy_feedback: EnergyFeedback | None,
) -> list[CandidateScore]:
    """Add whole songs only within one fixed fit window of the planned tail."""

    # Don't extend the old range in the opposite direction. Unknowns aren't evidence.
    floor, ceiling = -float("inf"), float("inf")
    if energy_feedback:
        action, upcoming = energy_feedback
        known = []
        for pick in upcoming:
            if pick.phase.label != tail.phase.label:
                continue
            # An old pick can be outside the current pool or replaced at the same ID.
            item = evidence.get(pick.track.id)
            if item is not None and not item.track.same_recording(pick.track):
                return []
            value = _energy(item.features if item else store.recording_features(pick.track))
            if value is None:
                return []
            known.append(value)
        if not known:
            return []
        if action == "too-slow":
            floor = min(known)
        else:
            ceiling = max(known)
    eligible = []
    for candidate in options:
        if candidate.request_conflict or candidate.score < tail.score - TIMING_SCORE_WINDOW:
            break
        features = evidence[candidate.track.id].features
        if not features:
            continue
        if tail.phase.vocal_policy == "avoid" and not (
            features.vocalness is not None and 0 <= features.vocalness <= LOW_VOCALNESS_LIMIT
        ):
            continue
        if energy_feedback and (features.energy is None or not floor < features.energy < ceiling):
            continue
        eligible.append(candidate)
    extra = []
    while eligible and gap > 0:
        choice = _next_whole_track(eligible, gap, required=False, internal=False)
        if choice is None:
            break
        candidate = eligible.pop(choice)
        extra.append(candidate)
        gap -= candidate.track.duration or 0
    return extra


def _bridge_transition(
    queue: list[CandidateScore], start: int, options: list[CandidateScore], time_left: float,
) -> bool:
    """Use a close middle-phase match already queued, leaving time for the destination."""

    tail = queue[start:]
    if len(tail) < 2 or any(item.request_conflict for item in tail):
        return False
    # At most swap adjacent songs, and reserve at least half the tail for the goal.
    positions = {item.track.id: i for i, item in enumerate(tail[:2], start)}
    budget = min(time_left, sum(item.track.duration or 0 for item in tail)) / 2
    for candidate in options:
        if candidate.request_conflict or candidate.score < options[0].score - TIMING_SCORE_WINDOW:
            break
        position = positions.get(candidate.track.id)
        if position is not None and (candidate.track.duration or 0) <= budget:
            queue.pop(position)
            queue.insert(start, candidate)
            return True
    return False


def _next_whole_track(
    options: list[CandidateScore], gap: float, *, required: bool, internal: bool,
) -> int | None:
    """Close a time gap without reaching down the ranking for a poor fit."""

    best = options[0]
    error = (best.track.duration or 0) - gap
    if error <= 0:
        return 0
    choice = 0
    # A small overrun at an internal handoff only justifies breaking a near tie.
    # Keep the full window for the user's duration or arrival deadline.
    window = TIMING_SCORE_WINDOW
    if internal and gap > 0:
        window *= min(1.0, error / gap)
    for index in range(1, len(options)):
        candidate = options[index]
        if candidate.request_conflict != best.request_conflict or candidate.score < best.score - window:
            break
        difference = abs((candidate.track.duration or 0) - gap)
        if difference < error:
            choice, error = index, difference
    return choice if required or error < gap else None


def _energy(features: TrackFeatures | None) -> float | None:
    value = features.energy if features else None
    return value if value is not None and isfinite(value) else None


def _feedback_handoff(
    evidence: Mapping[int | None, _TrackEvidence], options: list[CandidateScore], choice: int, gap: float,
    action: FeedbackType, previous: CandidateScore,
) -> int:
    """Don't trade a better next song for a closer internal handoff against feedback."""

    replacement = options[choice]
    if replacement.request_conflict or previous.phase.label != replacement.phase.label:
        return choice
    # Only consider the original track at its new rank, with current safeguards.
    index = next((i for i in range(choice) if options[i].track.same_recording(previous.track)), None)
    if index is None:
        return choice
    candidate = options[index]
    if candidate.score <= replacement.score or abs((candidate.track.duration or 0) - gap) >= gap:
        return choice
    old = _energy(evidence[candidate.track.id].features)
    new = _energy(evidence[replacement.track.id].features)
    if old is None or new is None:
        return choice
    if (action == "too-slow" and new < old) or (action == "too-loud" and new > old):
        return index
    return choice


def empty_path_guidance(store: TonepathStore, *, require_tags: bool | None = None) -> str:
    """Explain how to recover when selection produced no candidates."""

    indexed, _ = library_scope(store)
    tracks = [track for track in indexed if file_available(track.path)]
    if indexed and not tracks:
        return "Music files unavailable. Reconnect the drive or restore file access, then retry."
    ready = prepared_ids(store, tracks, require_tags)
    if tracks and not ready:
        return "No tracks are ready for recommendations. Run `tonepath prepare`."
    if ready and not any(t.id in ready for t in without_disliked_tracks(tracks, store.preference_snapshot())):
        return (
            "All ready tracks are Disliked or exact copies of Disliked tracks. Review them with `tonepath feedback reactions "
            "--state disliked`, then restore one with `tonepath feedback clear TRACK_ID`."
        )
    return "No tracks in the current library. Check `tonepath setup`, then run `tonepath prepare`."


def score_track(
    store: TonepathStore,
    track: Track,
    phase: SessionPhase,
    profile_rules: list[ProfileRule] | None = None,
    profile_enabled: bool = True,
    *,
    preferences: PreferenceSnapshot | None = None,
    request: SessionRequest | None = None,
    guard: SessionPhase | None = None,
) -> CandidateScore:
    """Score one track outside a full path selection."""

    evidence = _read_evidence(store, track)
    reaction = preferences.reaction_for(track) if preferences is not None else store.get_track_reaction(track.id)
    rules: Sequence[ProfileRule] = ()
    if profile_enabled:
        if preferences is not None:
            rules = preferences.rules
        else:
            rules = profile_rules if profile_rules is not None else store.list_profile_rules()
    return _score_track(
        evidence, phase, guard=guard or phase, request=request,
        liked=reaction == "liked", rules=rules,
    )


def _score_track(
    evidence: _TrackEvidence, phase: SessionPhase, *, guard: SessionPhase,
    request: SessionRequest | None, liked: bool, rules: Sequence[ProfileRule],
) -> CandidateScore:
    """Rank by the live target; use the stricter phase for conflicts and safety checks."""

    track = evidence.track
    features = evidence.features
    score = 0.0
    reasons: list[str] = []
    confidence = "low"
    request_conflict = False

    genre = (track.genre or "").lower()
    if phase.target_energy <= 0.4 and any(token in genre for token in QUIET_GENRES):
        score += 2.0
        reasons.append("genre fits a lower-energy phase")
    elif phase.target_energy >= 0.6 and not any(token in genre for token in QUIET_GENRES):
        score += 0.5
        reasons.append("genre may fit a higher-energy phase")

    if features:
        confidence = features.confidence
        request_conflict = stimulation_risk_count(features, guard) > 0
        score += feature_fit(features, phase)
        stimulation_penalty = phase_stimulation_penalty(features, phase)
        score -= stimulation_penalty
        sleep_calm_penalty = sleep_calm_safety_penalty(features, guard)
        score -= sleep_calm_penalty
        reasons.append(f"audio features available from {features.feature_source}")
        if features.energy is not None:
            reasons.append("energy feature contributes to phase fit")
        if features.loudness is not None:
            reasons.append("loudness feature contributes to phase fit")
            # Keep the wake-up tempo. Above the usual loudness guard, prefer a
            # quieter recording without making a slow track win by default.
            if request and request.quiet and request.target_state == "energized" and features.loudness > -9.0:
                score -= min((features.loudness + 9.0) / 4.0, 1.0)
                reasons.append("louder than requested")
        if features.bpm is not None:
            reasons.append("BPM feature contributes to phase fit")
        if stimulation_penalty:
            reasons.append("phase stimulation penalty adjusted the score")
            if is_low_stimulation_phase(phase):
                reasons.append("low-stimulation safety penalty adjusted the score")
        if sleep_calm_penalty:
            reasons.append("sleep/calm safety penalty adjusted the score")
        if guard.target_energy <= 0.45 and features.vocalness is not None and features.vocalness >= 0.75:
            request_conflict = True
            score -= vocal_heavy_low_stim_penalty(guard)
            reasons.append("vocal-heavy track is risky for low-stimulation phase")
    else:
        reasons.append("audio features unavailable; selection uses metadata and feedback")
        if track.duration is None:
            score -= 4.0
            reasons.append("low-evidence/unverified audio candidate")

    semantic_risks = evidence.semantic_risks
    semantic_penalty = low_stimulation_semantic_penalty(semantic_risks, guard)
    if semantic_penalty:
        request_conflict = True
        score -= semantic_penalty
        for risk in semantic_risks:
            reasons.append(f"semantic risk: {risk} for low-stimulation phase")
            if sleep_calm_guard_applies(guard):
                reasons.append(f"semantic risk: {sleep_calm_risk_label(risk)} for sleep/calm")

    affect_profile = evidence.affect_profile
    affect_delta, affect_reasons = affect_phase_fit(affect_profile, phase)
    if affect_delta:
        score += affect_delta
    reasons.extend(affect_reasons)
    if request and request.avoid_gloom:
        penalty = gloom_penalty(features, affect_profile)
        if penalty:
            score -= penalty
            reasons.append("estimated mood may be darker than requested")
    uplift_delta, uplift_reasons = gentle_uplift_adjustment(features, guard, semantic_risks, affect_profile)
    if uplift_delta:
        score += uplift_delta
    reasons.extend(uplift_reasons)

    if phase.vocal_policy == "avoid":
        if features and features.vocalness is not None:
            source_weight = vocalness_source_weight(features.feature_source)
            if features.vocalness <= 0.35:
                bonus = 2.0 * source_weight
                offset = no_vocals_stimulation_offset(features, guard, bonus)
                score += bonus - offset
                reasons.append("vocalness feature supports no-vocals constraint")
                if offset:
                    reasons.append("low vocalness but overstimulating for this phase")
            elif features.vocalness <= LOW_VOCALNESS_LIMIT:
                bonus = 1.0 * source_weight
                offset = no_vocals_stimulation_offset(features, guard, bonus)
                score += bonus - offset
                reasons.append("vocalness feature weakly supports no-vocals constraint")
                if offset:
                    reasons.append("low vocalness but overstimulating for this phase")
            elif features.vocalness >= 0.65:
                request_conflict = True
                score -= 3.0 * source_weight
                reasons.append("vocalness feature conflicts with no-vocals constraint")
            elif features.vocalness >= 0.5 and is_low_stimulation_phase(guard):
                score -= 0.6 * source_weight
                reasons.append("vocalness feature is inconclusive for no-vocals constraint")
                reasons.append("inconclusive vocalness is risky for strict no-vocals constraint")
            else:
                reasons.append("vocalness feature is inconclusive for no-vocals constraint")
        elif any(token in genre for token in VOCAL_HEAVY_GENRES):
            score -= 1.0
            reasons.append("genre may be vocal-heavy; confidence is low")
        else:
            reasons.append("no-vocals requested but vocalness is unknown")

    if liked:
        score += LIKE_BONUS
        reasons.append("you liked this track")

    if rules:
        profile_delta, profile_reasons = profile_rule_adjustment(rules, track, features, phase)
        score += profile_delta
        reasons.extend(profile_reasons)

    if track.duration:
        score += 0.2
        reasons.append("duration is known")

    return CandidateScore(
        track=track, phase=phase, score=score, confidence=confidence, reasons=tuple(reasons),
        request_conflict=request_conflict,
    )


def feature_fit(features: TrackFeatures, phase: SessionPhase) -> float:
    """Return a simple distance-based feature fit score."""

    score = 0.0
    if features.energy is not None:
        score += 1.0 - abs(features.energy - phase.target_energy)
    if features.loudness is not None:
        score += 1.0 - abs(loudness_to_unit(features.loudness) - phase.target_energy)
    if features.arousal_estimate is not None:
        score += 1.0 - abs(features.arousal_estimate - phase.target_arousal)
    if features.valence_estimate is not None:
        score += 1.0 - abs(features.valence_estimate - phase.target_valence)
    if features.bpm is not None:
        score += bpm_fit(features.bpm, phase)
    return score


def vocalness_source_weight(feature_source: str) -> float:
    """Return how strongly selector should trust one vocalness source."""

    if feature_source == ESSENTIA_VOICE_FEATURE_SOURCE:
        return 1.4
    if feature_source in {AUDIO_SEPARATOR_FEATURE_SOURCE, DEMUCS_FEATURE_SOURCE}:
        return 0.8
    return 1.0


def no_vocals_stimulation_offset(features: TrackFeatures, phase: SessionPhase, bonus: float) -> float:
    """Return how much low-vocalness bonus should be offset by stimulation risk."""

    risk_count = stimulation_risk_count(features, phase)
    if risk_count == 0:
        return 0.0
    return min(2.0 * risk_count, bonus * 0.95)


def is_low_stimulation_phase(phase: SessionPhase) -> bool:
    """Return whether a phase should be conservative about stimulation."""

    return phase.label in LOW_STIM_PHASES or phase.target_energy <= 0.45


def vocal_heavy_low_stim_penalty(phase: SessionPhase) -> float:
    """Return a vocal-heavy penalty for low-stimulation phases."""

    if phase.label in STRICT_LOW_STIM_PHASES:
        return 3.0
    if phase.target_energy <= 0.35:
        return 1.6
    return 1.0


def low_stimulation_semantic_risks(track: Track, enrichment: list[EnrichmentRecord]) -> list[str]:
    """Return metadata/tag-derived stimulation risks for low-stimulation contexts."""

    text = " ".join(
        value
        for value in (
            track.title,
            track.artist,
            track.album,
            track.genre,
            track.path.stem,
        )
        if value
    ).lower()
    risks: set[str] = set()
    for risk, tokens in SEMANTIC_RISK_TEXT_TOKENS.items():
        if any(token in text for token in tokens):
            risks.add(risk)

    for record in enrichment:
        if not record.field.startswith("tag:"):
            continue
        label = normalize_semantic_tag(record.field.removeprefix("tag:"))
        score = enrichment_score(record)
        for risk, thresholds in SEMANTIC_RISK_TAGS.items():
            threshold = thresholds.get(label)
            if threshold is not None and score >= threshold:
                risks.add(risk)

    return [risk for risk in SEMANTIC_RISK_ORDER if risk in risks]


def low_stimulation_semantic_penalty(risks: list[str], phase: SessionPhase) -> float:
    """Return a conservative semantic-risk penalty for low-stimulation phases."""

    if not risks or not semantic_guard_applies(phase):
        return 0.0
    base = 2.4 if phase.label in STRICT_LOW_STIM_PHASES else 1.6
    if sleep_calm_guard_applies(phase):
        base = 4.8
    if phase.label == "lift":
        base = 1.6
    return base + max(0, len(risks) - 1) * 0.6


def sleep_calm_guard_applies(phase: SessionPhase) -> bool:
    """Return whether the stricter sleep/calm safety layer applies."""

    return phase.label in SLEEP_CALM_PHASES and phase.target_energy <= 0.35


def sleep_calm_safety_penalty(features: TrackFeatures, phase: SessionPhase) -> float:
    """Return extra safety penalties for very low-stimulation sleep/calm phases."""

    if not sleep_calm_guard_applies(phase):
        return 0.0

    penalty = 0.0
    if features.bpm is not None and features.bpm > 120.0:
        penalty += min((features.bpm - 120.0) / 18.0, 1.0) * 3.4
    if features.energy is not None and features.energy > 0.42:
        penalty += min((features.energy - 0.42) / 0.18, 1.0) * 2.4
    if features.vocalness is not None and features.vocalness > 0.5:
        penalty += min((features.vocalness - 0.5) / 0.25, 1.0) * 3.8
    return penalty


def sleep_calm_risk_label(risk: str) -> str:
    """Return a user-readable semantic risk label for sleep/calm reasons."""

    return SLEEP_CALM_RISK_LABELS.get(risk, risk)


def gloom_penalty(features: TrackFeatures | None, profile: Mapping[str, float]) -> float:
    """Scale evidence past the neutral midpoint to a penalty of at most one point."""

    # Darkness and sadness can both be derived from the same valence estimate.
    risk = max(profile.get("darkness", 0.0), profile.get("sadness", 0.0))
    if features and features.valence_estimate is not None and 0 <= features.valence_estimate <= 1:
        risk = max(risk, 1 - features.valence_estimate)
    return max(0.0, 2 * risk - 1)


def gentle_uplift_adjustment(
    features: TrackFeatures | None,
    phase: SessionPhase,
    semantic_risks: list[str],
    affect_profile: dict[str, float],
) -> tuple[float, list[str]]:
    """Return a bounded valence adjustment for gentle low-stimulation lift phases."""

    if not gentle_uplift_phase(phase) or features is None or features.valence_estimate is None:
        return 0.0, []
    valence = features.valence_estimate
    if valence < 0.5:
        penalty = min((0.5 - valence) / 0.2, 1.0) * 1.3
        return -penalty, ["uplift phase valence is low for gentle lift"]
    if not safe_for_gentle_uplift_bonus(features, phase, semantic_risks):
        return 0.0, []

    bonus = 1.5 + min((valence - 0.5) / 0.18, 1.0) * 0.9
    bonus += 0.35 * affect_profile.get("uplift", 0.0)
    bonus += 0.25 * affect_profile.get("warmth", 0.0)
    return min(bonus, 2.8), ["uplift phase valence fit adjusted the score"]


def gentle_uplift_phase(phase: SessionPhase) -> bool:
    """Return whether one phase is the low-stimulation emotional lift step."""

    return phase.label == "lift" and phase.target_energy <= 0.45


def safe_for_gentle_uplift_bonus(
    features: TrackFeatures,
    phase: SessionPhase,
    semantic_risks: list[str],
) -> bool:
    """Return whether a higher-valence lift candidate is still low-stimulation safe."""

    if semantic_risks or stimulation_risk_count(features, phase):
        return False
    if features.energy is not None and features.energy > 0.68:
        return False
    if features.loudness is not None and features.loudness > -9.0:
        return False
    if features.arousal_estimate is not None and features.arousal_estimate > 0.65:
        return False
    vocal_limit = 0.55 if phase.vocal_policy == "avoid" else 0.7
    if features.vocalness is not None and features.vocalness > vocal_limit:
        return False
    return True


def semantic_guard_applies(phase: SessionPhase) -> bool:
    """Return whether semantic stimulation risk should affect this phase."""

    if phase.label in {"soften", "settle", "calm", "decompress", "hold"}:
        return True
    if phase.label == "stabilize" and phase.target_energy <= 0.45:
        return True
    if phase.label in {"focus", "lift"} and phase.target_energy <= 0.45:
        return True
    return False


def normalize_semantic_tag(label: str) -> str:
    """Normalize one enrichment tag for semantic-risk lookup."""

    return (
        label.strip()
        .lower()
        .replace("mood/theme---", "")
        .replace("mood/theme-", "")
        .replace("instrument---", "")
        .replace("instrument-", "")
        .replace("_", " ")
    )


def enrichment_score(record: EnrichmentRecord) -> float:
    """Return a numeric enrichment score, treating malformed values as absent."""

    try:
        return float(record.value)
    except (TypeError, ValueError):
        return 0.0


def stimulation_risk_count(features: TrackFeatures, phase: SessionPhase) -> int:
    """Return count of high-stimulation feature risks for the current phase."""

    count = 0
    low_stim = is_low_stimulation_phase(phase)
    if features.bpm is not None:
        if low_stim and features.bpm >= 140.0:
            count += 1
        elif phase.label == "stabilize" and features.bpm >= 140.0:
            count += 1
    if features.energy is not None:
        if low_stim and features.energy >= 0.68:
            count += 1
        elif phase.label == "stabilize" and features.energy >= 0.72:
            count += 1
    if features.loudness is not None:
        if (low_stim or phase.label == "stabilize") and features.loudness >= -9.0:
            count += 1
    return count


def phase_stimulation_penalty(features: TrackFeatures, phase: SessionPhase) -> float:
    """Return penalties for tracks that are too stimulating for a phase."""

    penalty = 0.0
    strict_low_stim = phase.label in STRICT_LOW_STIM_PHASES or phase.target_energy <= 0.35
    if features.bpm is not None:
        if phase.target_energy <= 0.35 and features.bpm > 125.0:
            penalty += min((features.bpm - 125.0) / 30.0, 1.0) * 4.2
        elif phase.label == "lift" and phase.target_energy <= 0.45 and features.bpm > 130.0:
            penalty += min((features.bpm - 130.0) / 25.0, 1.0) * 3.5
        elif phase.target_energy <= 0.45 and features.bpm > 135.0:
            penalty += min((features.bpm - 135.0) / 35.0, 1.0) * 2.2
        elif phase.label in {"decompress", "soften", "settle", "calm"} and phase.target_energy <= 0.25 and features.bpm > 125.0:
            penalty += min((features.bpm - 125.0) / 30.0, 1.0) * 4.2
        elif phase.label == "focus" and features.bpm > 110.0:
            penalty += min((features.bpm - 110.0) / 35.0, 1.0) * 2.8
        elif phase.label in {"settle", "calm"} and features.bpm > 125.0:
            penalty += min((features.bpm - 125.0) / 30.0, 1.0) * 4.5
        elif phase.label in {"decompress", "soften"} and features.bpm > 130.0:
            penalty += min((features.bpm - 130.0) / 40.0, 1.0) * 1.6
        elif phase.label == "stabilize" and features.bpm > 130.0:
            penalty += min((features.bpm - 130.0) / 35.0, 1.0) * 3.0
        if strict_low_stim and features.bpm > 135.0:
            penalty += min((features.bpm - 135.0) / 20.0, 1.0) * 4.0
        if phase.label == "focus" and phase.target_energy <= 0.45 and features.bpm > 140.0:
            penalty += min((features.bpm - 140.0) / 10.0, 1.0) * 6.0

    if features.energy is not None:
        if phase.target_energy <= 0.35 and features.energy > phase.target_energy + 0.15:
            penalty += min((features.energy - phase.target_energy - 0.15) / 0.3, 1.0) * 2.0
        elif phase.target_energy <= 0.45 and features.energy > phase.target_energy + 0.2:
            penalty += min((features.energy - phase.target_energy - 0.2) / 0.3, 1.0) * 2.4
        elif phase.label == "focus" and features.energy > 0.58:
            penalty += min((features.energy - 0.58) / 0.28, 1.0) * 1.4
        elif phase.target_energy <= 0.4 and features.energy > phase.target_energy + 0.2:
            penalty += min((features.energy - phase.target_energy - 0.2) / 0.3, 1.0) * 1.1
        elif phase.label == "stabilize" and features.energy > 0.7:
            penalty += min((features.energy - 0.7) / 0.25, 1.0) * 0.8
        if strict_low_stim:
            soft_limit = 0.58 if phase.target_energy <= 0.25 else 0.62
            if features.energy > soft_limit:
                penalty += min((features.energy - soft_limit) / 0.16, 1.0) * 2.8
        elif phase.label == "focus" and phase.target_energy <= 0.45 and features.energy > 0.62:
            penalty += min((features.energy - 0.62) / 0.16, 1.0) * 1.6
        elif phase.label == "lift" and phase.target_energy <= 0.45 and features.energy > 0.68:
            penalty += min((features.energy - 0.68) / 0.18, 1.0) * 1.2

    if features.arousal_estimate is not None:
        if phase.target_arousal <= 0.35 and features.arousal_estimate > phase.target_arousal + 0.2:
            penalty += min((features.arousal_estimate - phase.target_arousal - 0.2) / 0.35, 1.0) * 2.2
        elif phase.target_arousal <= 0.45 and features.arousal_estimate > phase.target_arousal + 0.2:
            penalty += min((features.arousal_estimate - phase.target_arousal - 0.2) / 0.35, 1.0) * 1.6

    if features.loudness is not None:
        loudness_unit = loudness_to_unit(features.loudness)
        if phase.target_energy <= 0.35 and loudness_unit > phase.target_energy + 0.2:
            penalty += min((loudness_unit - phase.target_energy - 0.2) / 0.3, 1.0) * 1.4
        elif phase.target_energy <= 0.45 and loudness_unit > phase.target_energy + 0.25:
            penalty += min((loudness_unit - phase.target_energy - 0.25) / 0.3, 1.0) * 1.6
        elif phase.label == "focus" and loudness_unit > 0.6:
            penalty += min((loudness_unit - 0.6) / 0.25, 1.0) * 1.0
        elif phase.target_energy <= 0.4 and loudness_unit > phase.target_energy + 0.25:
            penalty += min((loudness_unit - phase.target_energy - 0.25) / 0.3, 1.0) * 0.9
        elif phase.label == "stabilize" and features.loudness >= -9.0:
            penalty += 0.8
        if strict_low_stim and features.loudness > -10.0:
            penalty += min((features.loudness + 10.0) / 4.0, 1.0) * 1.4
        elif phase.label == "focus" and phase.target_energy <= 0.45 and features.loudness > -9.5:
            penalty += min((features.loudness + 9.5) / 4.0, 1.0) * 1.0
        elif phase.label == "lift" and phase.target_energy <= 0.45 and features.loudness > -8.5:
            penalty += min((features.loudness + 8.5) / 4.0, 1.0) * 1.0
    if strict_low_stim and features.vocalness is not None and features.vocalness > 0.7:
        penalty += min((features.vocalness - 0.7) / 0.25, 1.0) * 0.8
    return penalty


def bpm_fit(bpm: float, phase: SessionPhase) -> float:
    """Return a conservative BPM fit score for a phase target."""

    target_bpm = 70.0 + phase.target_energy * 90.0
    score = 0.75 * (1.0 - min(abs(bpm - target_bpm) / 80.0, 1.0))
    if phase.target_energy <= 0.5 and bpm > 140.0:
        score -= 0.5
    if phase.target_energy >= 0.6 and 90.0 <= bpm <= 165.0:
        score += 0.25
    return score


def profile_rule_adjustment(
    rules: Sequence[ProfileRule], track: Track, features: TrackFeatures | None, phase: SessionPhase
) -> tuple[float, list[str]]:
    """Return score adjustments from active profile rules."""

    score = 0.0
    reasons: list[str] = []
    for rule in rules:
        try:
            payload = json.loads(rule.value)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict) or not profile_scope_matches(str(payload.get("scope", "global")), phase):
            continue
        rule_type = str(payload.get("rule_type", ""))
        weight = float_payload(payload.get("weight"), 0.5)
        threshold = float_payload(payload.get("threshold"), 0.0)
        delta = profile_rule_delta(rule_type, threshold, weight, str(payload.get("target", "")), track, features)
        if delta == 0.0:
            continue
        score += delta
        reasons.append(f"profile rule: {payload.get('rationale', rule_type)}")
    return score, reasons


def profile_scope_matches(scope: str, phase: SessionPhase) -> bool:
    """Return whether a profile rule applies to one phase."""

    return scope in {"global", phase.label}


def profile_rule_delta(rule_type: str, threshold: float, weight: float, target: str, track: Track, features: TrackFeatures | None) -> float:
    """Return one profile rule score delta."""

    if rule_type == "prefer_artist":
        return weight if track.artist and target and target.lower() in track.artist.lower() else 0.0
    if features is None:
        return 0.0
    if rule_type == "prefer_lower_loudness" and features.loudness is not None:
        return weight if features.loudness <= threshold else -weight
    if rule_type == "prefer_lower_energy" and features.energy is not None:
        return weight if features.energy <= threshold else -weight
    if rule_type == "prefer_lower_vocalness" and features.vocalness is not None:
        return weight if features.vocalness <= threshold else -weight
    if rule_type == "demote_high_bpm" and features.bpm is not None:
        return -weight if features.bpm >= threshold else 0.0
    return 0.0


def float_payload(value: object, default: float) -> float:
    """Return a float from a profile rule payload."""

    try:
        return float(value)
    except (TypeError, ValueError):
        return default
