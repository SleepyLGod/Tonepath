"""Display and library hygiene helpers for local track metadata."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path

from tonepath.models import CandidateScore, EnrichmentRecord, SessionPlan, TimeMode, Track


NULL_MARKER = "(null)"
UNKNOWN = "unknown"
METADATA_OVERRIDE_SOURCE = "manual-metadata-override"
METADATA_OVERRIDE_TIER = "local"
METADATA_TITLE_FIELD = "metadata:title"
METADATA_ARTIST_FIELD = "metadata:artist"


def format_length(seconds: float) -> str:
    """Format planned audio length to the nearest second."""

    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes}:{rest:02}" if rest else f"{minutes}m"


@dataclass(frozen=True)
class PathTiming:
    """Whole-song timing relative to the user's explicit goal, if any."""

    time_mode: TimeMode
    target_sec: int | None
    queue_sec: float | None
    arrival_sec: float | None
    difference_sec: int | None

    def describe(self, final_phase: str, *, show_arrival: bool = True) -> str:
        """Describe planned audio, never elapsed wall time or a promised mood change."""

        arrival = self.time_mode == "arrival"
        parts = []
        if self.target_sec is not None:
            label = "Goal at" if arrival else "Target"
            parts.append(f"{label} {format_length(self.target_sec)}")
        if self.queue_sec is None:
            return " · ".join([*parts, "Queue unknown"])
        if arrival and (show_arrival or self.arrival_sec is None):
            parts.append(f"{final_phase} at {format_length(self.arrival_sec)}" if self.arrival_sec is not None else "Goal missing")
        parts.append(f"Queue {format_length(self.queue_sec)}")
        if self.difference_sec:
            early, late = ("early", "late") if arrival else ("short", "over")
            parts.append(f"{format_length(abs(self.difference_sec))} {early if self.difference_sec < 0 else late}")
        return " · ".join(parts)


def queue_seconds(queue: Sequence[CandidateScore]) -> float | None:
    """Require a measured duration for every track in a queue or segment."""

    elapsed = 0.0
    for item in queue:
        duration = item.track.duration
        if not duration or not isfinite(duration) or duration < 0:
            return None
        elapsed += duration
    return elapsed


def measure_path(plan: SessionPlan, queue: Sequence[CandidateScore]) -> PathTiming:
    """Measure arrival at the first song of the final phase, not its end."""

    mode = plan.request.time_mode
    target = plan.request.duration_sec if mode != "default" else None
    total = queue_seconds(queue)
    arrival = None
    if mode == "arrival":
        for index, item in enumerate(queue):
            if item.phase.label == plan.phases[-1].label:
                arrival = queue_seconds(queue[:index])
                break
    actual = arrival if mode == "arrival" else total
    delta = round(actual) - target if queue and target is not None and actual is not None else None
    return PathTiming(mode, target, total, arrival, delta)


def path_timing(plan: SessionPlan, queue: Sequence[CandidateScore]) -> str:
    """Return the timing summary shared by CLI and TUI."""

    return measure_path(plan, queue).describe(plan.phases[-1].label)


def clean_metadata_text(value: str | None) -> str | None:
    """Return display-safe metadata text without mutating stored values."""

    if value is None:
        return None
    cleaned = value.replace(NULL_MARKER, "").strip()
    return cleaned or None


def display_relative_path(path: Path, *, resolve_external: bool = False) -> str:
    """Shorten paths under the working directory; expand others only for diagnostics."""

    resolved = path.expanduser().resolve()
    try:
        return str(resolved.relative_to(Path.cwd()))
    except ValueError:
        return str(resolved if resolve_external else path)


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
