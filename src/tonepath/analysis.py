"""Local audio feature analysis for Tonepath."""

from __future__ import annotations

import contextlib
import math
import os
import shutil
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tonepath.affect import affect_enrichment_records, derive_affect_profile, tags_to_scores
from tonepath import audio
from tonepath.db import TonepathStore
from tonepath.embedding import clap_audio_embedding_missing, create_clap_audio_embedding
from tonepath.library import library_scope
from tonepath.model_runtime import (
    ensure_clap_runtime,
    ensure_essentia_tf_affect_runtime,
    ensure_essentia_tf_runtime,
    run_essentia_tf_affect,
    run_essentia_tf_tags,
    run_essentia_tf_voice,
)
from tonepath.models import (
    AUDIO_SEPARATOR_FEATURE_SOURCE, DEMUCS_FEATURE_SOURCE, ESSENTIA_VOICE_FEATURE_SOURCE,
    EnrichmentRecord, Track, TrackFeatures, loudness_to_unit,
)
from tonepath.scanner import audio_fingerprint, fingerprint, read_track
from tonepath.sections import extract_loudness_sections, section_record, voice_summary


FEATURE_SOURCE = "basic-local-analysis"
ESSENTIA_MIR_FEATURE_SOURCE = "model-essentia-mir"
ESSENTIA_TF_TAGS_FEATURE_SOURCE = "model-essentia-tf-tags"
ESSENTIA_AFFECT_FEATURE_SOURCE = "model-essentia-affect-deam"
SEPARATOR_SOURCES = {"demucs-cli": DEMUCS_FEATURE_SOURCE, "audio-separator": AUDIO_SEPARATOR_FEATURE_SOURCE}
ANALYSIS_METHODS = {
    "basic": ("spectral",),
    "vocalness": ("spectral", *SEPARATOR_SOURCES),
    "mir": ("essentia",),
    "tags": ("essentia-tf",),
    "affect": ("essentia-tf",),
    "embedding": ("clap",),
    "sections": ("ffmpeg", "essentia-tf"),
}


@dataclass(frozen=True)
class AnalysisProgress:
    """A progress event from offline library analysis."""

    index: int
    total: int
    track: Track
    result: TrackFeatures | None = None
    runtime_sec: float | None = None
    error: str | None = None
    section: EnrichmentRecord | None = None


def resolve_analysis_method(
    features: str, method: str | None, *, limit: int | None = None, force: bool = False, only_missing: bool = False
) -> str:
    """Validate one analysis pass without opening the library or loading models."""

    if features not in ANALYSIS_METHODS:
        raise ValueError(f"Choose --features from: {', '.join(ANALYSIS_METHODS)}.")
    if method is None and features in {"basic", "vocalness", "sections"}:
        method = ANALYSIS_METHODS[features][0]
    if method not in ANALYSIS_METHODS[features]:
        if features == "basic":
            raise ValueError("--method is only supported with --features vocalness, mir, tags, affect, embedding, or sections.")
        raise ValueError(f"For --features {features} use --method {' or '.join(ANALYSIS_METHODS[features])}.")
    if limit is not None and limit < 1:
        raise ValueError("Limit must be greater than zero.")
    if force and only_missing:
        raise ValueError("Use either force or only_missing, not both.")
    return method


def _require_backend(features: str, method: str) -> None:
    if method == "ffmpeg" and shutil.which("ffmpeg") is None:
        raise RuntimeError("Loudness sections require ffmpeg on PATH.")
    if method in SEPARATOR_SOURCES:
        audio.require_separator(method)
    elif features == "mir":
        import_essentia_standard()
    elif features == "affect":
        ensure_essentia_tf_affect_runtime()
    elif method == "essentia-tf":
        ensure_essentia_tf_runtime()
    elif features == "embedding":
        ensure_clap_runtime()


def analyze_library(
    store: TonepathStore,
    features: str = "basic",
    method: str | None = None,
    *,
    only_missing: bool = False,
    changed_only: bool = False,
    force: bool = False,
    limit: int | None = None,
    progress: Callable[[AnalysisProgress], None] | None = None,
    roots: tuple[Path, ...] | None = None,
) -> tuple[int, int]:
    """Analyze scanned local tracks and return analyzed/skipped counts."""

    method = resolve_analysis_method(features, method, limit=limit, force=force, only_missing=only_missing)
    analyzed = 0
    selected, skipped = select_tracks_for_analysis(
        store,
        features=features,
        method=method,
        only_missing=only_missing,
        changed_only=changed_only,
        force=force,
        limit=limit,
        roots=roots,
    )
    if selected:
        _require_backend(features, method)
    total = len(selected)
    for index, track in enumerate(selected, start=1):
        if track.id is None or not track.path.exists():
            skipped += 1
            continue
        existing = store.get_features(track.id) if features != "sections" else None
        started = time.monotonic()
        result: TrackFeatures | None = None
        enrichment: list[EnrichmentRecord] = []
        section = None
        try:
            if features == "sections":
                if method == "essentia-tf":
                    summary = voice_summary(run_essentia_tf_voice(track.path))
                    if summary is None:
                        raise RuntimeError("Need ten valid voice predictions for a sustained section.")
                else:
                    summary = extract_loudness_sections(track.path, track.duration)
                section = section_record(track.id, method, summary)
                enrichment.append(section)
            elif features == "basic":
                result = analyze_track_basic(track, existing)
            elif features == "vocalness":
                result = analyze_track_vocalness(track, existing, method=method, force=force)
            elif features == "mir":
                result, enrichment = analyze_track_mir(track, existing, method=method)
            elif features == "tags":
                result, enrichment = analyze_track_tags(track, existing, method=method, force=force)
            elif features == "affect":
                result, enrichment = analyze_track_affect(track, existing, method=method)
            else:
                result = analyze_track_embedding(track, existing, method=method)
            for record in enrichment:
                store.upsert_enrichment(record)
        except RuntimeError as exc:
            skipped += 1
            if progress is not None:
                progress(AnalysisProgress(index, total, track, None, time.monotonic() - started, str(exc)))
            continue
        if result is not None and should_persist_result(existing, result, features, method):
            store.upsert_features(result)
        analyzed += 1
        if progress is not None:
            progress(AnalysisProgress(index, total, track, result, time.monotonic() - started, section=section))
    return analyzed, skipped


def select_tracks_for_analysis(
    store: TonepathStore,
    *,
    features: str,
    method: str,
    only_missing: bool,
    changed_only: bool,
    force: bool,
    limit: int | None,
    roots: tuple[Path, ...] | None = None,
) -> tuple[list[Track], int]:
    """Return tracks eligible for the requested local analysis pass."""

    selected: list[Track] = []
    skipped = 0
    tracks, _ = library_scope(store, roots=roots)
    for track in tracks:
        if track.id is None or not track.path.exists():
            skipped += 1
            continue
        # Standalone analyze can run without a preceding scan.
        track = refresh_track_if_changed(store, track)
        if force:
            needed = True
        elif features == "sections":
            field = "sections:voice" if method == "essentia-tf" else "sections:loudness"
            needed = not (only_missing or changed_only) or not any(
                r.field == field and r.tier == "features" for r in store.list_enrichment(track.id)
            )
        else:
            needed = track_needs_analysis(track, store.get_features(track.id), features, method, only_missing, changed_only)
        if not needed:
            skipped += 1
            continue
        selected.append(track)
        if limit is not None and len(selected) >= limit:
            break
    return selected, skipped


def track_needs_analysis(
    track: Track,
    existing: TrackFeatures | None,
    features: str,
    method: str,
    only_missing: bool,
    changed_only: bool,
) -> bool:
    """Return whether one track should be analyzed in this pass."""

    if features == "embedding":
        return clap_audio_embedding_missing(track)
    if features == "tags":
        return existing is None or existing.vocalness is None or existing.feature_source != ESSENTIA_VOICE_FEATURE_SOURCE
    if method in SEPARATOR_SOURCES and existing is not None:
        if existing.feature_source == ESSENTIA_VOICE_FEATURE_SOURCE:
            return False
        return existing.vocalness is None or existing.feature_source != SEPARATOR_SOURCES[method]
    if existing is None or not (changed_only or only_missing):
        return True
    if features == "basic":
        return existing.energy is None or existing.loudness is None
    if features == "mir":
        return existing.energy is None or existing.loudness is None or existing.bpm is None
    if features == "affect":
        return existing.arousal_estimate is None or existing.valence_estimate is None
    return existing.vocalness is None


def track_file_changed(track: Track) -> bool:
    """Return whether a file no longer matches its stored mtime or fingerprint."""

    try:
        stat = track.path.stat()
    except OSError:
        return True
    if abs(stat.st_mtime - track.mtime) > 0.0001:
        return True
    try:
        return fingerprint(track.path) != track.file_hash or (
            track.audio_hash is not None and audio_fingerprint(track.path) != track.audio_hash
        )
    except OSError:
        return True


def refresh_track_if_changed(store: TonepathStore, track: Track) -> Track:
    """Refresh stale track metadata before analyzing changed files."""

    if not track_file_changed(track):
        return track
    # Keep the stored path key, even if read_track resolves a symlink or alias.
    refreshed = replace(read_track(track.path), path=track.path)
    return replace(refreshed, id=store.upsert_track(refreshed))


def should_persist_result(existing: TrackFeatures | None, result: TrackFeatures, features: str, method: str) -> bool:
    """Embeddings live outside SQLite; a failed separation is not a measurement."""

    if features == "embedding" or (method in SEPARATOR_SOURCES and result.vocalness is None):
        return False
    return existing != result


def analyze_track_basic(track: Track, existing: TrackFeatures | None = None) -> TrackFeatures:
    """Analyze one track with lightweight local-only feature extraction."""

    if track.id is None:
        raise ValueError("Track must be persisted before analysis.")
    base = existing or TrackFeatures(track.id, feature_source=FEATURE_SOURCE)
    measured = audio.basic_measurements(track.path)
    if measured is None:
        return base
    loudness, energy, bpm = measured
    return replace(base, bpm=bpm, loudness=loudness, energy=energy, feature_source=FEATURE_SOURCE, confidence="medium")


def analyze_track_vocalness(
    track: Track,
    existing: TrackFeatures | None = None,
    method: str = "spectral",
    *,
    force: bool = False,
) -> TrackFeatures:
    """Analyze one track for local vocalness using the requested method."""

    if track.id is None:
        raise ValueError("Track must be persisted before analysis.")
    resolve_analysis_method("vocalness", method)
    base = existing or TrackFeatures(track.id, feature_source=FEATURE_SOURCE)
    if method in SEPARATOR_SOURCES and base.feature_source == ESSENTIA_VOICE_FEATURE_SOURCE and not force:
        return base
    if method == "audio-separator":
        vocalness = audio.analyze_vocalness_with_audio_separator(track.path)
    elif method == "demucs-cli":
        vocalness = audio.analyze_vocalness_with_demucs(track.path)
    else:
        vocalness = audio.spectral_vocalness(track.path)
    if vocalness is None:
        return base
    return replace(
        base,
        vocalness=vocalness,
        feature_source=SEPARATOR_SOURCES.get(method, FEATURE_SOURCE),
        confidence="medium" if method == "spectral" else "high",
    )


def analyze_track_mir(
    track: Track,
    existing: TrackFeatures | None = None,
    method: str = "essentia",
) -> tuple[TrackFeatures, list[EnrichmentRecord]]:
    """Analyze one track with an optional local MIR backend."""

    if track.id is None:
        raise ValueError("Track must be persisted before analysis.")
    resolve_analysis_method("mir", method)
    values = extract_mir_with_essentia(track.path)
    base = existing or TrackFeatures(track.id)
    voice = base.feature_source == ESSENTIA_VOICE_FEATURE_SOURCE
    loudness = number_or_none(values.get("loudness"))
    features = replace(
        base,
        bpm=number_or_none(values.get("bpm")),
        loudness=loudness,
        energy=loudness_to_unit(loudness) if loudness is not None else None,
        feature_source=base.feature_source if voice else ESSENTIA_MIR_FEATURE_SOURCE,
        confidence=base.confidence if voice else "high",
    )
    enrichment = mir_enrichment_records(track.id, values)
    return features, enrichment


def extract_mir_with_essentia(path: Path) -> dict[str, object]:
    """Extract local MIR descriptors using Essentia MusicExtractor."""

    essentia_standard = import_essentia_standard()
    try:
        with suppress_native_output():
            results, _frames = essentia_standard.MusicExtractor()(str(path))
    except Exception as exc:  # pragma: no cover - Essentia raises C++ backed exceptions
        raise RuntimeError(f"Essentia MIR analysis failed for {path.name}.") from exc
    return {
        "bpm": descriptor_value(results, "rhythm.bpm"),
        "loudness": descriptor_value(results, "lowlevel.loudness_ebu128.integrated"),
        "danceability": descriptor_value(results, "rhythm.danceability"),
        "key": descriptor_value(results, "tonal.key_edma.key"),
        "scale": descriptor_value(results, "tonal.key_edma.scale"),
        "key_strength": descriptor_value(results, "tonal.key_edma.strength"),
        "dynamic_complexity": descriptor_value(results, "lowlevel.dynamic_complexity"),
    }


def import_essentia_standard() -> Any:
    """Import Essentia's standard API or raise a user-facing dependency error."""

    try:
        import essentia.standard as essentia_standard  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Essentia MIR analysis requires the optional extra. Run: uv sync --extra mir") from exc
    return essentia_standard


@contextlib.contextmanager
def suppress_native_output() -> Iterator[None]:
    """Suppress noisy native-library writes to stdout and stderr."""

    stdout_fd = os.dup(1)
    stderr_fd = os.dup(2)
    try:
        with open(os.devnull, "w", encoding="utf-8") as devnull:
            os.dup2(devnull.fileno(), 1)
            os.dup2(devnull.fileno(), 2)
            yield
    finally:
        os.dup2(stdout_fd, 1)
        os.dup2(stderr_fd, 2)
        os.close(stdout_fd)
        os.close(stderr_fd)


def descriptor_value(pool: Any, key: str) -> object | None:
    """Return one Essentia descriptor value when present."""

    try:
        return pool[key]
    except Exception:
        return None


def mir_enrichment_records(track_id: int, values: Mapping[str, object]) -> list[EnrichmentRecord]:
    """Build source-attributed enrichment records for MIR descriptors."""

    records: list[EnrichmentRecord] = []
    for field in ("key", "scale", "key_strength", "danceability", "dynamic_complexity"):
        value = values.get(field)
        if value is None:
            continue
        records.append(
            EnrichmentRecord(
                track_id=track_id,
                field=field,
                value=stringify_descriptor(value),
                tier="features",
                source=ESSENTIA_MIR_FEATURE_SOURCE,
                confidence="high",
            )
        )
    return records


def analyze_track_tags(
    track: Track,
    existing: TrackFeatures | None = None,
    method: str = "essentia-tf",
    *,
    force: bool = False,
) -> tuple[TrackFeatures, list[EnrichmentRecord]]:
    """Analyze one track with optional local music-tagging models."""

    if track.id is None:
        raise ValueError("Track must be persisted before analysis.")
    resolve_analysis_method("tags", method)
    base = existing or TrackFeatures(track.id, feature_source=FEATURE_SOURCE)
    if base.feature_source == ESSENTIA_VOICE_FEATURE_SOURCE and base.vocalness is not None and not force:
        return base, []

    values = run_essentia_tf_tags(track.path)
    vocalness = number_or_none(values.get("vocalness"))
    features = base
    if vocalness is not None:
        features = replace(base, vocalness=vocalness, feature_source=ESSENTIA_VOICE_FEATURE_SOURCE, confidence="high")
    records = tag_enrichment_records(track.id, values)
    scores = values.get("voice_scores")
    if isinstance(scores, list):
        summary = voice_summary(scores)
        if summary is not None:
            records.append(section_record(track.id, method, summary))
    return features, records


def analyze_track_affect(
    track: Track,
    existing: TrackFeatures | None = None,
    method: str = "essentia-tf",
) -> tuple[TrackFeatures, list[EnrichmentRecord]]:
    """Analyze one track for affect evidence using local music emotion models."""

    if track.id is None:
        raise ValueError("Track must be persisted before analysis.")
    resolve_analysis_method("affect", method)
    values = run_essentia_tf_affect(track.path)
    arousal = number_or_none(values.get("arousal"))
    valence = number_or_none(values.get("valence"))
    tag_scores = tags_to_scores(values.get("tags"))
    profile = derive_affect_profile(tag_scores, arousal=arousal, valence=valence)
    base = existing or TrackFeatures(track.id, confidence="medium")
    features = replace(
        base,
        arousal_estimate=arousal if arousal is not None else base.arousal_estimate,
        valence_estimate=valence if valence is not None else base.valence_estimate,
        feature_source=base.feature_source if base.feature_source == ESSENTIA_VOICE_FEATURE_SOURCE else ESSENTIA_AFFECT_FEATURE_SOURCE,
        confidence="high" if arousal is not None and valence is not None else base.confidence,
    )
    records = tag_enrichment_records(track.id, values)
    records.extend(affect_enrichment_records(track.id, profile))
    for field, value in (("arousal", arousal), ("valence", valence)):
        if value is None:
            continue
        records.append(
            EnrichmentRecord(
                track_id=track.id,
                field=f"affect:{field}",
                value=stringify_descriptor(value),
                tier="features",
                source=ESSENTIA_AFFECT_FEATURE_SOURCE,
                confidence="high",
            )
        )
    return features, records


def analyze_track_embedding(
    track: Track,
    existing: TrackFeatures | None = None,
    method: str = "clap",
) -> TrackFeatures:
    """Analyze one track for optional music-text embedding cache."""

    if track.id is None:
        raise ValueError("Track must be persisted before analysis.")
    resolve_analysis_method("embedding", method)
    create_clap_audio_embedding(track)
    return existing or TrackFeatures(track_id=track.id, feature_source="model-clap-embedding", confidence="medium")


def tag_enrichment_records(track_id: int, values: Mapping[str, object]) -> list[EnrichmentRecord]:
    """Build source-attributed enrichment records for music-tagging outputs."""

    records: list[EnrichmentRecord] = []
    tags = values.get("tags")
    if not isinstance(tags, Sequence) or isinstance(tags, (str, bytes)):
        return records
    for item in tags:
        if not isinstance(item, Sequence) or len(item) != 2:
            continue
        label, score = item
        records.append(
            EnrichmentRecord(
                track_id=track_id,
                field=f"tag:{label}",
                value=stringify_descriptor(score),
                tier="features",
                source=ESSENTIA_TF_TAGS_FEATURE_SOURCE,
                confidence="high",
            )
        )
    return records


def number_or_none(value: object) -> float | None:
    """Return a finite float value or None."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def stringify_descriptor(value: object) -> str:
    """Return a compact stable string for one enrichment descriptor."""

    number = number_or_none(value)
    if number is not None:
        return f"{number:.4g}"
    return str(value)
