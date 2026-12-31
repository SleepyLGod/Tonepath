"""Auditable explanations for selected tracks."""

from __future__ import annotations

from tonepath.db import TonepathStore
from tonepath.display import display_label
from tonepath.models import PREFERENCE_REASON_PREFIXES, CandidateScore
from tonepath.selector import sleep_calm_risk_label


FALLBACK_NOTE = "No remaining track met all the known constraints."
PREFERENCES_HEADING = "YOUR PREFERENCES · at selection"


def phase_reasons(candidate: CandidateScore) -> tuple[str, ...]:
    """Keep free-form rule text out of audio and request evidence."""

    return tuple(r for r in candidate.reasons if not r.startswith(PREFERENCE_REASON_PREFIXES))


def preference_notes(candidate: CandidateScore) -> list[str]:
    """Use the recorded scoring inputs, not today's reaction or active rules."""

    notes = []
    for reason in candidate.reasons:
        if reason == "you liked this track":
            notes.append("♥ Your Like raised the score.")
        elif reason.startswith("profile rule:"):
            # Rules can raise or lower a score. The snapshot only stores the rationale.
            rationale = " ".join(reason.removeprefix("profile rule:").split())
            notes.append(f"Rule · {rationale}" if rationale else "A saved rule affected the score.")
        elif reason.startswith("previous local feedback"):
            notes.append("Past feedback affected the original score.")
    return notes


def fit_note(candidate: CandidateScore) -> tuple[str, str]:
    """Return the queue mark and its explanation from the saved selection evidence."""

    reasons = phase_reasons(candidate)
    for reason in reasons:
        if reason.startswith("semantic risk: "):
            risk = reason.removeprefix("semantic risk: ").partition(" for ")[0]
            return "!", f"local tags suggest {sleep_calm_risk_label(risk)} music, which may be distracting."
    if (
        "vocalness feature conflicts with no-vocals constraint" in reasons
        or "vocal-heavy track is risky for low-stimulation phase" in reasons
    ):
        return "!", "vocals may be more prominent than you wanted."

    # History keeps the fallback reason, but not the live request_conflict flag.
    fallback = any(r.startswith("fallback:") for r in reasons)
    if (
        candidate.request_conflict
        or "low vocalness but overstimulating for this phase" in reasons
        or (fallback and "phase stimulation penalty adjusted the score" in reasons)
    ):
        return "!", "this track may be too intense for this stage."
    if fallback:
        return "!", FALLBACK_NOTE
    if (
        "no-vocals requested but vocalness is unknown" in reasons
        or "genre may be vocal-heavy; confidence is low" in reasons
        or "vocalness feature is inconclusive for no-vocals constraint" in reasons
    ):
        return "?", "the analysis can't rule out vocals."
    if any("valence is low" in r or "sad/dark/tension" in r for r in reasons):
        return "", "the mood may stay low instead of lifting."
    if "estimated mood may be darker than requested" in reasons:
        return "", "the mood may be darker than you wanted."
    if "louder than requested" in reasons:
        return "", "this recording may sound louder than you wanted."

    # A score adjustment doesn't tell us the size or exact source of the trade-off.
    adjusted = any(r in reasons for r in (
        "phase stimulation penalty adjusted the score",
        "low-stimulation safety penalty adjusted the score",
        "sleep/calm safety penalty adjusted the score",
    ))
    if "vocalness feature supports no-vocals constraint" in reasons:
        if adjusted:
            return "", "vocals should stay in the background, but the track may feel livelier than planned."
        return "", "vocals are likely to stay in the background."
    if adjusted:
        return "", "this track may feel livelier than planned."
    if "uplift phase valence fit adjusted the score" in reasons:
        return "", "a brighter mood for a gentle lift."
    if "energy feature contributes to phase fit" in reasons:
        return "", f"the selection favors tracks near {candidate.phase.target_energy:.2f} energy."
    if "genre fits a lower-energy phase" in reasons:
        return "", "the genre suggests a quieter track."
    return "", "limited evidence for this selection."


def phase_summary(candidate: CandidateScore) -> str:
    """Lead with any compromise, even if a personal preference also applied."""

    mark, note = fit_note(candidate)
    text = f"{candidate.phase.label.capitalize()}: {note}"
    if mark == "!" and note != FALLBACK_NOTE and any(r.startswith("fallback:") for r in candidate.reasons):
        text += f" {FALLBACK_NOTE}"
    return f"{mark} {text}" if mark else text


def explain_candidate(store: TonepathStore, candidate: CandidateScore) -> str:
    """Explain the saved choice first, then give measurements and scoring notes."""

    track = candidate.track
    features = store.recording_features(track)
    lines = [phase_summary(candidate)]
    notes = preference_notes(candidate)
    if notes:
        lines.extend(["", PREFERENCES_HEADING, *notes])

    lines.extend(["", "EVIDENCE", display_label(track)])
    duration = f"{track.duration:.0f}s" if track.duration is not None else "unknown"
    lines.append(f"Genre: {track.genre or 'unknown'} · Duration: {duration}")
    lines.append(f"Phase: {candidate.phase.label} · Target energy: {candidate.phase.target_energy:.2f}")
    lines.append(f"Confidence: {candidate.confidence}")
    if features is None:
        lines.append("No audio measurements available.")
    energy = f"{features.energy:.2f}" if features and features.energy is not None else "unknown"
    loudness = f"{features.loudness:.1f} dBFS" if features and features.loudness is not None else "unknown"
    bpm = f"{features.bpm:.0f}" if features and features.bpm is not None else "unknown"
    vocals = f"{features.vocalness:.2f}" if features and features.vocalness is not None else "unknown"
    lines.extend([f"Energy：{energy}", f"Loudness：{loudness}", f"BPM：{bpm}", f"Vocalness：{vocals}"])

    reasons = phase_reasons(candidate)
    if reasons:
        lines.extend(["", "SCORING NOTES"])
        lines.extend(f"- {reason}" for reason in reasons)
    return "\n".join(lines)
