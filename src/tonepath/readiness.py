"""Shared library readiness checks for CLI and TUI surfaces."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from rich.markup import escape

from tonepath import config as tonepath_config
from tonepath.db import TonepathStore
from tonepath.display import dirty_metadata_issues, display_label, display_relative_path, duplicate_track_count
from tonepath.library import library_scope
from tonepath.model_runtime import model_runtime_status
from tonepath.models import ESSENTIA_VOICE_FEATURE_SOURCE, Track
from tonepath.scanner import file_available


@dataclass(frozen=True)
class LibraryStatus:
    """Current local library readiness counts."""

    tracks: int
    features: int
    missing_features: int
    vocalness: int
    mir: int
    tags: int
    affect: int
    dirty_metadata: int = 0
    duplicate_tracks: int = 0
    tracks_outside_music_dirs: int = 0
    suggested_music_dir: str | None = None
    missing_analysis_tracks: tuple[str, ...] = ()
    tagged_mir: int = 0
    unavailable: int = 0

    @property
    def available(self) -> int:
        """Count accessible files, whether analyzed or not."""

        return self.tracks - self.unavailable

    def ready_count(self, runtime_ready: bool, settings: tonepath_config.TonepathConfig) -> int:
        """Count tracks meeting all requirements of the current analysis mode."""

        return self.tagged_mir if requires_tags(runtime_ready, settings) else self.mir


def requires_tags(runtime_ready: bool, settings: tonepath_config.TonepathConfig) -> bool:
    """Use model evidence only when preparation can provide it."""

    return runtime_ready and settings.models.mode != "fast"


_COVERAGE_SQL = """
    SELECT t.id, f.feature_source, f.track_id IS NOT NULL AS features, f.vocalness IS NOT NULL AS vocalness,
           f.energy IS NOT NULL AND f.loudness IS NOT NULL AND f.bpm IS NOT NULL AS mir,
           f.arousal_estimate IS NOT NULL AND f.valence_estimate IS NOT NULL AS affect,
           EXISTS (SELECT 1 FROM track_enrichment e WHERE e.track_id = t.id AND e.field LIKE 'tag:%') AS tags
    FROM tracks t
    LEFT JOIN track_features f ON f.track_id = t.id
"""


def _coverage(store: TonepathStore, tracks: list[Track]) -> dict[int, sqlite3.Row]:
    active_ids = {track.id for track in tracks}
    rows = store.conn.execute(_COVERAGE_SQL)
    return {row["id"]: row for row in rows if row["id"] in active_ids}


def _has_tag_evidence(row: sqlite3.Row) -> bool:
    return bool(row["vocalness"] and row["tags"])


def analysis_complete(store: TonepathStore, track_id: int, stage: str) -> bool:
    """Check one preparation stage against the recording after any file refresh."""

    row = store.conn.execute(_COVERAGE_SQL + " WHERE t.id = ?", (track_id,)).fetchone()
    if row is None:
        return False
    if stage == "tags":
        # Playback can use other voice estimates; preparation still upgrades them.
        return _has_tag_evidence(row) and row["feature_source"] == ESSENTIA_VOICE_FEATURE_SOURCE
    return bool(row[stage])


def _prepared_ids(coverage: dict[int, sqlite3.Row], require_tags: bool) -> set[int]:
    return {
        track_id for track_id, row in coverage.items()
        if row["mir"] and (not require_tags or _has_tag_evidence(row))
    }


def prepared_ids(store: TonepathStore, tracks: list[Track], require_tags: bool | None = None) -> set[int]:
    """Check current evidence again on each selection, including feedback rebuilds."""

    if require_tags is None:
        require_tags = store.path == tonepath_config.db_path() and requires_tags(
            model_runtime_status().ready, tonepath_config.load_config()
        )
    return _prepared_ids(_coverage(store, tracks), require_tags)


def library_status(store: TonepathStore, *, roots: tuple[Path, ...] | None = None) -> LibraryStatus:
    """Report readiness for the same tracks that preparation and selection use."""

    indexed, outside = library_scope(store, effective_metadata=True, roots=roots)
    tracks = [track for track in indexed if file_available(track.path)]
    coverage = _coverage(store, tracks)
    missing = [track for track in tracks if not coverage[track.id]["mir"]]
    features = sum(row["features"] for row in coverage.values())
    return LibraryStatus(
        tracks=len(indexed),
        unavailable=len(indexed) - len(tracks),
        features=features,
        missing_features=len(tracks) - features,
        vocalness=sum(row["vocalness"] for row in coverage.values()),
        mir=len(tracks) - len(missing),
        tagged_mir=len(_prepared_ids(coverage, require_tags=True)),
        tags=sum(row["tags"] for row in coverage.values()),
        affect=sum(row["affect"] for row in coverage.values()),
        dirty_metadata=sum(1 for track in tracks if dirty_metadata_issues(track)),
        duplicate_tracks=duplicate_track_count(tracks),
        tracks_outside_music_dirs=len(outside),
        suggested_music_dir=suggested_music_dir(outside) if not indexed else None,
        missing_analysis_tracks=tuple(
            f"{escape(display_label(track))} ({escape(display_relative_path(track.path))})"
            for track in sorted(missing, key=lambda track: track.path)[:5]
        ),
    )


def suggested_music_dir(tracks: list[Track]) -> str | None:
    """Return a likely directory to add to config for uncovered tracks."""

    if not tracks:
        return None
    parents = [str(track.path.expanduser().resolve().parent) for track in tracks]
    try:
        common = Path(os.path.commonpath(parents))
    except ValueError:
        common = Path(parents[0])
    try:
        relative = common.relative_to(Path.cwd())
    except ValueError:
        return str(common)
    if str(relative) != ".":
        return str(relative)
    return str(common)


def status_next_action(status: LibraryStatus, runtime_ready: bool, settings: tonepath_config.TonepathConfig) -> str:
    """Return one concise next action for normal users."""

    if status.tracks == 0:
        if status.suggested_music_dir:
            return "Run `uv run tonepath prepare` for the configured folders, or use `tonepath config add-music-dir` to include another folder."
        return "Add a music directory, then run `uv run tonepath prepare`."
    ready = status.ready_count(runtime_ready, settings)
    if status.unavailable:
        pending = status.available - ready
        counts = f"{ready} ready, {status.unavailable} unavailable"
        if pending:
            counts += f", {pending} pending"
        return f"{counts}. Reconnect the drive or restore file access." + (
            " Run `tonepath prepare` for pending files." if pending else ""
        )
    if 0 < ready < status.tracks:
        return f"{ready} ready, {status.tracks - ready} pending. Play now or run `uv run tonepath prepare` to analyze the rest."
    if status.missing_features or status.mir < status.available:
        if status.features > 0 or status.mir > 0:
            return "Review or replace files with missing analysis, then run `uv run tonepath prepare`."
        return "Run `uv run tonepath prepare`."
    if settings.models.mode == "fast":
        return "Ready for TUI. Run `uv run tonepath`."
    if status.vocalness < status.tracks or status.tags < status.tracks:
        if runtime_ready:
            return "Run `uv run tonepath prepare` for model-backed tags."
        if settings.models.mode == "full":
            return "Run `uv run tonepath models setup essentia-tf`, then `uv run tonepath prepare --full`."
        return "Ready for TUI; run `uv run tonepath models setup essentia-tf` for better vocalness."
    if status.duplicate_tracks or status.dirty_metadata:
        return "Ready for TUI; run `uv run tonepath library issues` to review duplicate candidates or dirty metadata."
    return "Ready for TUI. Run `uv run tonepath`."


def readiness_label(status: LibraryStatus, runtime_ready: bool, settings: tonepath_config.TonepathConfig) -> str:
    """Return a compact readiness state for normal users."""

    if status.tracks == 0:
        return "Needs setup"
    if not status.available:
        return "Files unavailable"
    if 0 < status.ready_count(runtime_ready, settings) < status.tracks:
        return "Partially ready"
    if status.missing_features or status.mir < status.available:
        if status.features > 0 or status.mir > 0:
            return "Review files"
        return "Needs preparation"
    if settings.models.mode != "fast" and (status.vocalness < status.available or status.tags < status.available):
        return "Needs preparation" if runtime_ready else "Model setup available"
    return "Ready for TUI"


def quality_check_hint(status: LibraryStatus) -> str:
    """Return a concise benchmark hint for the current library state."""

    if status.tracks == 0:
        return "Prepare a library before running benchmark checks."
    if status.unavailable:
        return "Reconnect unavailable music before evaluating the full library."
    if status.missing_features or status.mir < status.tracks:
        return "Resolve missing analysis before relying on `uv run tonepath eval suite --limit 8`."
    return "Run `uv run tonepath eval suite --limit 8` after prepare."


def readiness_blocks_session(label: str) -> bool:
    """Return whether normal TUI flow should refuse a new path."""

    return label in {"Needs setup", "Needs preparation", "Review files", "Files unavailable"}
