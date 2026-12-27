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


def fit_caution(candidate: CandidateScore) -> str | None:
    """Use one explanation for both the queue warning and the current track."""

    for reason in candidate.reasons:
        if reason.startswith("semantic risk: "):
            risk = reason.removeprefix("semantic risk: ").partition(" for ")[0]
            return f"local tags suggest {sleep_calm_risk_label(risk)} music, which may be distracting."
    signals = " ".join(phase_reasons(candidate))
    if "conflicts with no-vocals" in signals or "vocal-heavy" in signals:
        return "vocals may be more prominent than you wanted."
    if "valence is low" in signals or "sad/dark/tension" in signals:
        return "the mood may stay low instead of lifting."
    if "penalty" in signals or "overstimulating" in signals:
        return "this track may be too intense for this stage."
    if "inconclusive" in signals or "vocalness is unknown" in signals:
        return "the analysis can't rule out vocals."
    if "fallback:" in signals:
        return FALLBACK_NOTE
    return None


def phase_summary(candidate: CandidateScore) -> str:
    """Lead with any compromise, even if a personal preference also applied."""

    phase = candidate.phase.label.capitalize()
    reasons = phase_reasons(candidate)
    caution = fit_caution(candidate)
    if caution:
        text = f"! {phase}: {caution}"
        if any(r.startswith("fallback:") for r in reasons) and caution != FALLBACK_NOTE:
            text += f" {FALLBACK_NOTE}"
        return text
    if "vocalness feature supports no-vocals constraint" in reasons:
        return f"{phase}: vocals are likely to stay in the background."
    if any("uplift phase valence fit" in r for r in reasons):
        return f"{phase}: a brighter mood for a gentle lift."
    if "energy feature contributes to phase fit" in reasons:
        return f"{phase}: the selection favors tracks near {candidate.phase.target_energy:.2f} energy."
    if "genre fits a lower-energy phase" in reasons:
        return f"{phase}: the genre suggests a quieter track."
    return f"{phase}: limited evidence for this selection."


def explain_candidate(store: TonepathStore, candidate: CandidateScore) -> str:
    """Explain the saved choice first, then give measurements and scoring notes."""

    track = candidate.track
    features = store.get_features(track.id) if track.id is not None else None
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
