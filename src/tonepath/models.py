"""Shared data models for Tonepath core behavior."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Literal


FeedbackType = Literal["like", "skip", "too-loud", "too-slow", "no-vocals"]
TrackReaction = Literal["liked", "disliked"]
TimeMode = Literal["default", "duration", "arrival"]
# Older History snapshots can still contain the former per-track feedback reason.
PREFERENCE_REASON_PREFIXES = ("profile rule:", "you liked this track", "previous local feedback")
EnrichmentTier = Literal["local", "features", "online"]

# Persisted voice sources are also used to weigh evidence at selection time.
ESSENTIA_VOICE_FEATURE_SOURCE = "model-essentia-voice-instrumental"
DEMUCS_FEATURE_SOURCE = "model-demucs-cli"
AUDIO_SEPARATOR_FEATURE_SOURCE = "model-audio-separator"


def loudness_to_unit(loudness: float) -> float:
    """Map whole-track loudness into Tonepath's rough 0..1 intensity range."""

    return min(max((loudness + 30.0) / 30.0, 0.0), 1.0)


@dataclass(frozen=True)
class Track:
    """A local audio track known to Tonepath."""

    id: int | None
    path: Path
    file_hash: str
    mtime: float
    title: str | None
    artist: str | None
    album: str | None
    genre: str | None
    duration: float | None
    format: str | None
    audio_hash: str | None = None

    def same_recording(self, other: Track) -> bool:
        """Match revisions of one library entry, never a separate copy."""

        if self.id != other.id or (self.id is None and self.path != other.path):
            return False
        if self.audio_hash and other.audio_hash:
            return self.audio_hash == other.audio_hash
        return self.file_hash == other.file_hash


@dataclass(frozen=True)
class TrackFeatures:
    """Optional audio features derived from local analysis."""

    track_id: int
    bpm: float | None = None
    loudness: float | None = None
    energy: float | None = None
    vocalness: float | None = None
    arousal_estimate: float | None = None
    valence_estimate: float | None = None
    feature_source: str = "metadata"
    confidence: str = "low"


@dataclass(frozen=True)
class SessionRequest:
    """A user's requested state transition."""

    prompt: str
    source_state: str
    target_state: str
    duration_sec: int
    no_vocals: bool = False
    quiet: bool = False
    time_mode: TimeMode = "default"
    avoid_gloom: bool = False


@dataclass(frozen=True)
class SessionPhase:
    """A phase in a state-transition listening path."""

    label: str
    start_sec: int
    end_sec: int
    target_arousal: float
    target_valence: float
    target_energy: float
    vocal_policy: str = "allow"


@dataclass(frozen=True)
class SessionPlan:
    """A deterministic path from a current state to a target state."""

    request: SessionRequest
    phases: tuple[SessionPhase, ...]


@dataclass(frozen=True)
class CandidateScore:
    """A selected track and the score components behind it."""

    track: Track
    phase: SessionPhase
    score: float
    confidence: str
    reasons: tuple[str, ...] = field(default_factory=tuple)
    # Live ranking flag; History retains the fallback reason instead.
    request_conflict: bool = field(default=False, compare=False)

    @property
    def is_fallback(self) -> bool:
        """Whether selection exhausted the conflict-free choices for this phase."""

        return any(reason.startswith("fallback:") for reason in self.reasons)


@dataclass(frozen=True)
class EnrichmentRecord:
    """A source-attributed enrichment field for one local track."""

    track_id: int
    field: str
    value: str
    tier: EnrichmentTier
    source: str
    confidence: str
    is_online: bool = False


@dataclass(frozen=True)
class ProfileRule:
    """A local, explainable user preference rule."""

    id: int | None
    key: str
    value: str
    source: str
    confidence: str


@dataclass(frozen=True)
class PreferenceSnapshot:
    """Selection inputs fixed for one request; never serialized with its queue."""

    generation: int
    rules: tuple[ProfileRule, ...]
    reactions: Mapping[int, TrackReaction]
    recordings: Mapping[int, Track]

    def reaction_for(self, track: Track) -> TrackReaction | None:
        """Apply a frozen reaction only to the recording it belonged to."""

        if track.id is None:
            return None
        original = self.recordings.get(track.id)
        if original is None or not original.same_recording(track):
            return None
        return self.reactions.get(track.id)

    def after_reset(self, generation: int) -> PreferenceSnapshot:
        """Discard erased choices without importing newer ones into this path."""

        if self.generation == generation:
            return self
        return PreferenceSnapshot(generation, (), MappingProxyType({}), MappingProxyType({}))
