"""Display and library hygiene helpers for local track metadata."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import isfinite
from pathlib import Path

from tonepath.models import CandidateScore, EnrichmentRecord, SessionPlan, Track


NULL_MARKER = "(null)"
UNKNOWN = "unknown"
METADATA_OVERRIDE_SOURCE = "manual-metadata-override"
METADATA_OVERRIDE_TIER = "local"
METADATA_TITLE_FIELD = "metadata:title"
METADATA_ARTIST_FIELD = "metadata:artist"


def _length(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes}:{rest:02}" if rest else f"{minutes}m"


def path_timing(plan: SessionPlan, queue: Sequence[CandidateScore]) -> str:
    """Describe planned audio, never elapsed wall time or a promised mood change."""

    request = plan.request
    arrival = request.time_mode == "arrival"
    parts = []
    if request.time_mode != "default":
        label = "Goal at" if arrival else "Target"
        parts.append(f"{label} {_length(request.duration_sec)}")
    elapsed = 0.0
    boundary = None
    for item in queue:
        if arrival and boundary is None and item.phase.label == plan.phases[-1].label:
            boundary = elapsed
        duration = item.track.duration
        if not duration or not isfinite(duration) or duration < 0:
            parts.append("Queue unknown")
            return " · ".join(parts)
        elapsed += duration
    if arrival:
        parts.append(f"{plan.phases[-1].label} at {_length(boundary)}" if boundary is not None else "Goal missing")
    parts.append(f"Queue {_length(elapsed)}")
    actual = boundary if arrival else elapsed
    if request.time_mode != "default" and actual is not None:
        difference = round(actual) - request.duration_sec
        if difference:
            early, late = ("early", "late") if arrival else ("short", "over")
            parts.append(f"{_length(abs(difference))} {early if difference < 0 else late}")
    return " · ".join(parts)


def clean_metadata_text(value: str | None) -> str | None:
    """Return display-safe metadata text without mutating stored values."""

    if value is None:
        return None
    cleaned = value.replace(NULL_MARKER, "").strip()
    return cleaned or None


def display_title(track: Track) -> str:
    """Return the best title for a track display."""

    return clean_metadata_text(track.title) or track.path.stem or UNKNOWN


def display_artist(track: Track) -> str:
    """Return the best artist for a track display."""

    return clean_metadata_text(track.artist) or UNKNOWN


def display_label(track: Track) -> str:
    """Return a compact title-artist label for a track."""

    return f"{display_title(track)} - {display_artist(track)}"


def metadata_override_values(records: list[EnrichmentRecord]) -> dict[str, str]:
    """Return manual title/artist override values from enrichment records."""

    values: dict[str, str] = {}
    for record in records:
        if record.source != METADATA_OVERRIDE_SOURCE:
            continue
        if record.field == METADATA_TITLE_FIELD:
            cleaned = clean_metadata_text(record.value)
            if cleaned is not None:
                values["title"] = cleaned
        elif record.field == METADATA_ARTIST_FIELD:
            cleaned = clean_metadata_text(record.value)
            if cleaned is not None:
                values["artist"] = cleaned
    return values


def apply_metadata_overrides(track: Track, overrides: Mapping[str, str]) -> Track:
    """Return a display-effective track with manual metadata overrides applied."""

    title = overrides.get("title")
    artist = overrides.get("artist")
    if title is None and artist is None:
        return track
    return replace(
        track,
        title=title if title is not None else track.title,
        artist=artist if artist is not None else track.artist,
    )


def fallback_track_label(title: str | None, fallback: str) -> str:
    """Return a display-safe title with a filename fallback."""

    return clean_metadata_text(title) or Path(fallback).stem or fallback


def canonical_track_key(track: Track) -> tuple[str, str, int]:
    """Return a stable duplicate-detection key for one local track."""

    duration_bucket = -1
    if track.duration is not None and isfinite(track.duration):
        duration_bucket = int(track.duration // 10.0)
    return (
        normalize_key_part(display_title(track)),
        normalize_key_part(display_artist(track)),
        duration_bucket,
    )


def normalize_key_part(value: str) -> str:
    """Normalize one display value for duplicate grouping."""

    lowered = value.casefold()
    return re.sub(r"[\W_]+", "", lowered)


def dirty_metadata_issues(track: Track) -> list[str]:
    """Return hygiene issues found in one track's raw metadata."""

    return dirty_metadata_issues_from_values(track.title, track.artist)


def dirty_metadata_issues_from_values(title: object, artist: object) -> list[str]:
    """Return hygiene issues for raw title and artist values."""

    issues: list[str] = []
    if dirty_title(title):
        issues.append("dirty title")
    if dirty_artist(artist):
        issues.append("dirty artist")
    return issues


def dirty_title(value: object) -> bool:
    """Return whether a raw title is missing or visibly polluted."""

    text = str(value).strip() if value is not None else ""
    return not text or NULL_MARKER in text


def dirty_artist(value: object) -> bool:
    """Return whether a raw artist is missing, unknown, or visibly polluted."""

    text = str(value).strip() if value is not None else ""
    return not text or NULL_MARKER in text or text.casefold() == UNKNOWN


def duplicate_track_count(tracks: list[Track]) -> int:
    """Return the number of tracks beyond the first in duplicate groups."""

    counts = Counter(canonical_track_key(track) for track in tracks)
    return sum(count - 1 for count in counts.values() if count > 1)
