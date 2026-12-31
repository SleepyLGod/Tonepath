"""SQLite persistence for Tonepath."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from types import MappingProxyType
from typing import cast

from tonepath import config
from tonepath.display import (
    METADATA_ARTIST_FIELD,
    METADATA_OVERRIDE_SOURCE,
    METADATA_OVERRIDE_TIER,
    METADATA_TITLE_FIELD,
    apply_metadata_overrides,
    metadata_override_values,
)
from tonepath.models import CandidateScore, EnrichmentRecord, PreferenceSnapshot, ProfileRule, SessionPhase, SessionPlan, Track, TrackFeatures, TrackReaction
from tonepath.scanner import snapshot_fingerprint


TRACK_REACTIONS_MIGRATION_KEY = "track_reactions_v1_migrated"
PREFERENCE_GENERATION_KEY = "personalization_reset_generation"
CURRENT_MPV_PID_KEY = "current_mpv_pid"
CURRENT_PLAY_ID_KEY = "current_play_id"
CURRENT_MPV_IPC_PATH_KEY = "current_mpv_ipc_path"


PLAYS_SCHEMA = """
CREATE TABLE IF NOT EXISTS plays (
  id INTEGER PRIMARY KEY,
  session_id INTEGER REFERENCES sessions(id) ON DELETE SET NULL,
  track_id INTEGER REFERENCES tracks(id) ON DELETE SET NULL,
  phase_id INTEGER,
  started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  ended_at TEXT,
  skipped INTEGER NOT NULL DEFAULT 0,
  position_sec REAL
);
"""

FEEDBACK_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
  id INTEGER PRIMARY KEY,
  session_id INTEGER REFERENCES sessions(id) ON DELETE SET NULL,
  track_id INTEGER,
  type TEXT NOT NULL,
  value TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""

SCHEMA = f"""
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS tracks (
  id INTEGER PRIMARY KEY,
  path TEXT NOT NULL UNIQUE,
  file_hash TEXT NOT NULL,
  audio_hash TEXT,
  mtime REAL NOT NULL,
  title TEXT,
  artist TEXT,
  album TEXT,
  genre TEXT,
  duration REAL,
  format TEXT,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS track_features (
  track_id INTEGER PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
  bpm REAL,
  loudness REAL,
  energy REAL,
  vocalness REAL,
  arousal_estimate REAL,
  valence_estimate REAL,
  feature_source TEXT NOT NULL,
  confidence TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
  id INTEGER PRIMARY KEY,
  prompt TEXT NOT NULL,
  source_state TEXT NOT NULL,
  target_state TEXT NOT NULL,
  duration_sec INTEGER NOT NULL,
  no_vocals INTEGER,
  quiet INTEGER,
  time_mode TEXT,
  avoid_gloom INTEGER,
  started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  ended_at TEXT,
  network_mode TEXT NOT NULL DEFAULT 'offline'
);

CREATE TABLE IF NOT EXISTS session_phases (
  id INTEGER PRIMARY KEY,
  session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  label TEXT NOT NULL,
  start_sec INTEGER NOT NULL,
  end_sec INTEGER NOT NULL,
  target_arousal REAL NOT NULL,
  target_valence REAL NOT NULL,
  target_energy REAL NOT NULL,
  vocal_policy TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS session_queue_items (
  id INTEGER PRIMARY KEY,
  session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  position INTEGER NOT NULL,
  track_id INTEGER REFERENCES tracks(id) ON DELETE SET NULL,
  track_path TEXT NOT NULL,
  audio_hash TEXT,
  title TEXT,
  artist TEXT,
  phase_label TEXT NOT NULL,
  score REAL NOT NULL,
  confidence TEXT NOT NULL,
  reasons_json TEXT NOT NULL,
  UNIQUE(session_id, position)
);

CREATE TABLE IF NOT EXISTS session_bookmarks (
  session_id INTEGER PRIMARY KEY REFERENCES sessions(id) ON DELETE CASCADE,
  name TEXT,
  saved_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

{PLAYS_SCHEMA}

{FEEDBACK_SCHEMA}

CREATE TABLE IF NOT EXISTS track_reactions (
  track_id INTEGER PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
  reaction TEXT NOT NULL CHECK(reaction IN ('liked', 'disliked')),
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS profile_rules (
  id INTEGER PRIMARY KEY,
  key TEXT NOT NULL,
  value TEXT NOT NULL,
  source TEXT NOT NULL,
  confidence TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS track_enrichment (
  id INTEGER PRIMARY KEY,
  track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
  field TEXT NOT NULL,
  value TEXT NOT NULL,
  tier TEXT NOT NULL,
  source TEXT NOT NULL,
  confidence TEXT NOT NULL,
  is_online INTEGER NOT NULL DEFAULT 0,
  fetched_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  UNIQUE(track_id, field, tier, source)
);

CREATE TABLE IF NOT EXISTS app_state (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
"""


class TonepathStore:
    """Small SQLite repository for Tonepath local state."""

    def __init__(self, path: Path | None = None, *, read_only: bool = False) -> None:
        self.path = path or config.db_path()
        if read_only:
            self.conn = sqlite3.connect(f"{self.path.absolute().as_uri()}?mode=ro", uri=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        if not read_only:
            self.init_schema()

    def close(self) -> None:
        """Close the database connection."""

        self.conn.close()

    def init_schema(self) -> None:
        """Create required tables if they do not exist."""

        self.conn.executescript(SCHEMA)
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            for table in ("tracks", "session_queue_items"):
                if "audio_hash" not in {row["name"] for row in self.conn.execute(f"PRAGMA table_info({table})")}:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN audio_hash TEXT")
            # NULL means the original interpretation was never recorded, not False.
            session_columns = {row["name"] for row in self.conn.execute("PRAGMA table_info(sessions)")}
            for name, kind in (
                ("no_vocals", "INTEGER"), ("quiet", "INTEGER"),
                ("time_mode", "TEXT"), ("avoid_gloom", "INTEGER"),
            ):
                if name not in session_columns:
                    self.conn.execute(f"ALTER TABLE sessions ADD COLUMN {name} {kind}")
            self._migrate_session_links()
        self.migrate_track_reactions()
        self.conn.commit()

    def _migrate_session_links(self) -> None:
        """Keep legacy events, but never attach an orphan to a later Request."""

        # Reserve all previously used IDs before detaching orphaned events. Do not
        # rebuild the sessions table: phases, snapshots and bookmarks reference it.
        if self.get_app_state("last_session_id") is None:
            self.conn.execute("""
                INSERT INTO app_state (key, value)
                SELECT 'last_session_id', COALESCE(MAX(id), 0) FROM (
                    SELECT id FROM sessions
                    UNION ALL SELECT session_id FROM plays
                    UNION ALL SELECT session_id FROM feedback
                )
            """)
        for table, schema in (("plays", PLAYS_SCHEMA), ("feedback", FEEDBACK_SCHEMA)):
            links = self.conn.execute(f"PRAGMA foreign_key_list({table})")
            if any(link["from"] == "session_id" and link["table"] == "sessions" for link in links):
                continue
            self.conn.execute(f"ALTER TABLE {table} RENAME TO legacy_{table}")
            self.conn.execute(schema)
            self.conn.execute(
                f"UPDATE legacy_{table} SET session_id = NULL WHERE session_id NOT IN (SELECT id FROM sessions)"
            )
            self.conn.execute(f"INSERT INTO {table} SELECT * FROM legacy_{table}")
            self.conn.execute(f"DROP TABLE legacy_{table}")

    def migrate_track_reactions(self) -> None:
        """Import track-bound legacy likes into stable reactions once."""

        migrated = self.conn.execute(
            "SELECT 1 FROM app_state WHERE key = ?",
            (TRACK_REACTIONS_MIGRATION_KEY,),
        ).fetchone()
        if migrated is not None:
            return
        self.conn.execute(
            """
            INSERT OR IGNORE INTO track_reactions (track_id, reaction)
            SELECT DISTINCT track_id, 'liked'
            FROM feedback
            WHERE type = 'like' AND track_id IS NOT NULL
            """
        )
        self.conn.execute(
            "INSERT OR IGNORE INTO app_state (key, value) VALUES (?, '1')",
            (TRACK_REACTIONS_MIGRATION_KEY,),
        )

    def upsert_track(self, track: Track, *, moved_from: Track | None = None) -> int:
        """Insert or update a local track and return its database id."""

        # A scan must not publish the new fingerprint alongside the old recording's evidence.
        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            if moved_from is not None:
                # Keep the original id and all its links; never overwrite another indexed path.
                updated = self.conn.execute(
                    "UPDATE tracks SET path = ? WHERE id = ? AND path = ? AND audio_hash = ?",
                    (str(track.path), moved_from.id, str(moved_from.path), track.audio_hash),
                )
                if updated.rowcount != 1:
                    raise RuntimeError("Library changed during scan. Please scan again.")
            previous = self.conn.execute(
                "SELECT id, file_hash, audio_hash, title FROM tracks WHERE path = ?", (str(track.path),)
            ).fetchone()
            if previous is not None:
                key = (previous["id"],)
                changed = previous["file_hash"] != track.file_hash
                comparable = previous["audio_hash"] is not None and track.audio_hash is not None
                replaced = previous["audio_hash"] != track.audio_hash if comparable else changed
                if replaced:
                    # A file-only change could be a tag edit. Discard manual corrections only for different audio.
                    if comparable:
                        self._delete_metadata_overrides(previous["id"])
                    self.conn.execute("DELETE FROM track_features WHERE track_id = ?", key)
                    self.conn.execute("DELETE FROM track_enrichment WHERE track_id = ? AND tier = 'features'", key)
                    self.conn.execute("DELETE FROM track_reactions WHERE track_id = ?", key)
                    self.conn.execute("UPDATE plays SET track_id = NULL WHERE track_id = ?", key)
                    self.conn.execute("UPDATE feedback SET track_id = NULL WHERE track_id = ?", key)
                    self.conn.execute("UPDATE session_queue_items SET track_id = NULL WHERE track_id = ?", key)
                if replaced or changed or previous["title"] != track.title:
                    self.conn.execute("DELETE FROM track_enrichment WHERE track_id = ? AND source = 'local-metadata'", key)
            return self._write_track(track)

    def _write_track(self, track: Track) -> int:
        self.conn.execute(
            """
            INSERT INTO tracks (
              path, file_hash, audio_hash, mtime, title, artist, album, genre, duration, format
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
              file_hash=excluded.file_hash,
              audio_hash=CASE WHEN excluded.file_hash = tracks.file_hash
                THEN COALESCE(excluded.audio_hash, tracks.audio_hash) ELSE excluded.audio_hash END,
              mtime=excluded.mtime,
              title=excluded.title,
              artist=excluded.artist,
              album=excluded.album,
              genre=excluded.genre,
              duration=excluded.duration,
              format=excluded.format,
              updated_at=CURRENT_TIMESTAMP
            """,
            (
                str(track.path),
                track.file_hash,
                track.audio_hash,
                track.mtime,
                track.title,
                track.artist,
                track.album,
                track.genre,
                track.duration,
                track.format,
            ),
        )
        row = self.conn.execute("SELECT id FROM tracks WHERE path = ?", (str(track.path),)).fetchone()
        if row is None:
            raise RuntimeError("Track upsert did not return a row.")
        return int(row["id"])

    def list_tracks(self, effective_metadata: bool = False) -> list[Track]:
        """Return all known tracks."""

        rows = self.conn.execute("SELECT * FROM tracks ORDER BY artist, album, title, path").fetchall()
        tracks = [track_from_row(row) for row in rows]
        if not effective_metadata:
            return tracks
        overrides = self.metadata_overrides_by_track()
        return [apply_metadata_overrides(track, overrides.get(track.id or -1, {})) for track in tracks]

    def get_track(self, track_id: int, effective_metadata: bool = False) -> Track | None:
        """Return one known track by id."""

        row = self.conn.execute("SELECT * FROM tracks WHERE id = ?", (track_id,)).fetchone()
        if row is None:
            return None
        track = track_from_row(row)
        if not effective_metadata:
            return track
        return apply_metadata_overrides(track, self.metadata_overrides(track_id))

    def matching_track(self, track: Track) -> Track | None:
        """Resolve a queued recording to its current index entry, including moves."""

        indexed = self.get_track(track.id) if track.id is not None else None
        return indexed if indexed and track.same_recording(indexed) else None

    def recording_features(self, track: Track) -> TrackFeatures | None:
        """Never show a replacement's measurements for an old pick."""

        return self.get_features(track.id) if track.id is not None and self.matching_track(track) else None

    def prune_missing_tracks_under(self, root: Path, present_paths: set[Path]) -> int:
        """Delete known tracks under root that were not found by the latest scan."""

        resolved_root = root.expanduser().resolve()
        present = {path.expanduser().resolve() for path in present_paths}
        deleted = 0
        for track in self.list_tracks():
            resolved_path = track.path.expanduser().resolve()
            if not resolved_path.is_relative_to(resolved_root):
                continue
            if resolved_path in present:
                continue
            # Unlike the queue and plays, feedback has no foreign key. IDs may be reused.
            self.conn.execute("UPDATE feedback SET track_id = NULL WHERE track_id = ?", (track.id,))
            self.conn.execute("DELETE FROM tracks WHERE id = ?", (track.id,))
            deleted += 1
        self.conn.commit()
        return deleted

    def get_features(self, track_id: int) -> TrackFeatures | None:
        """Return locally analyzed features for one track."""

        row = self.conn.execute("SELECT * FROM track_features WHERE track_id = ?", (track_id,)).fetchone()
        if row is None:
            return None
        return TrackFeatures(
            track_id=int(row["track_id"]),
            bpm=row["bpm"],
            loudness=row["loudness"],
            energy=row["energy"],
            vocalness=row["vocalness"],
            arousal_estimate=row["arousal_estimate"],
            valence_estimate=row["valence_estimate"],
            feature_source=row["feature_source"],
            confidence=row["confidence"],
        )

    def upsert_features(self, features: TrackFeatures) -> None:
        """Insert or update locally analyzed features for one track."""

        self.conn.execute(
            """
            INSERT INTO track_features (
              track_id, bpm, loudness, energy, vocalness, arousal_estimate,
              valence_estimate, feature_source, confidence
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(track_id) DO UPDATE SET
              bpm=excluded.bpm,
              loudness=excluded.loudness,
              energy=excluded.energy,
              vocalness=excluded.vocalness,
              arousal_estimate=excluded.arousal_estimate,
              valence_estimate=excluded.valence_estimate,
              feature_source=excluded.feature_source,
              confidence=excluded.confidence
            """,
            (
                features.track_id,
                features.bpm,
                features.loudness,
                features.energy,
                features.vocalness,
                features.arousal_estimate,
                features.valence_estimate,
                features.feature_source,
                features.confidence,
            ),
        )
        self.conn.commit()

    @property
    def history_enabled(self) -> bool:
        """Read the current policy, including changes made while playing."""

        return config.load_config().privacy.store_play_history

    def save_session(self, plan: SessionPlan, candidates: Iterable[CandidateScore] = ()) -> int | None:
        """Publish a session, its initial queue and the current id atomically."""

        if not self.history_enabled:
            self.delete_app_state("current_session_id")
            return None

        rows = self._queue_rows(candidates)
        with self.conn:
            session_id = self._insert_session(plan)
            self._insert_queue_rows(session_id, rows)
            self.conn.execute(
                "INSERT OR REPLACE INTO app_state (key, value) "
                "VALUES ('current_session_id', ?1), ('last_session_id', ?1)",
                (str(session_id),),
            )
        return session_id

    def _insert_session(self, plan: SessionPlan) -> int:
        # INTEGER PRIMARY KEY alone restarts at 1 after history is cleared.
        cursor = self.conn.execute(
            """
            INSERT INTO sessions (
              id, prompt, source_state, target_state, duration_sec, no_vocals, quiet, time_mode, avoid_gloom
            ) VALUES (
              (SELECT value + 1 FROM app_state WHERE key = 'last_session_id'),
              ?, ?, ?, ?, ?, ?, ?, ?
            )
            """,
            (
                plan.request.prompt,
                plan.request.source_state,
                plan.request.target_state,
                plan.request.duration_sec,
                plan.request.no_vocals,
                plan.request.quiet,
                plan.request.time_mode,
                plan.request.avoid_gloom,
            ),
        )
        session_id = int(cursor.lastrowid)
        self.save_phases(session_id, plan.phases)
        return session_id

    def save_phases(self, session_id: int, phases: Iterable[SessionPhase]) -> None:
        """Persist phases for a session."""

        self.conn.executemany(
            """
            INSERT INTO session_phases (
              session_id, label, start_sec, end_sec, target_arousal,
              target_valence, target_energy, vocal_policy
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    session_id,
                    phase.label,
                    phase.start_sec,
                    phase.end_sec,
                    phase.target_arousal,
                    phase.target_valence,
                    phase.target_energy,
                    phase.vocal_policy,
                )
                for phase in phases
            ],
        )

    def replace_session_queue(
        self, session_id: int | None, candidates: Iterable[CandidateScore], *,
        feedback: tuple[str, int | None] | None = None,
    ) -> bool:
        """Commit queue and feedback together, or stay ephemeral after a history reset."""

        if session_id is None or not self.history_enabled:
            return False
        rows = self._queue_rows(candidates)
        with self.conn:
            if not self._begin_session_write(session_id):
                return False
            if feedback is not None:
                kind, track_id = feedback
                self._insert_feedback(kind, None, session_id, track_id)
            self.conn.execute("DELETE FROM session_queue_items WHERE session_id = ?", (session_id,))
            self._insert_queue_rows(session_id, rows)
        return True

    def _begin_session_write(self, session_id: int | None) -> bool:
        """Check the session in the write transaction; previews have no session."""

        if session_id is None:
            return True
        if not self.conn.in_transaction:
            self.conn.execute("BEGIN IMMEDIATE")
        return self.conn.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone() is not None

    def _queue_rows(self, candidates: Iterable[CandidateScore]) -> list[tuple[object, ...]]:
        # Resolve file fingerprints before taking the SQLite write lock.
        return [
            (
                position,
                candidate.track.id if self.matching_track(candidate.track) else None,
                str(candidate.track.path),
                snapshot_fingerprint(candidate.track),
                candidate.track.title,
                candidate.track.artist,
                candidate.phase.label,
                candidate.score,
                candidate.confidence,
                json.dumps(candidate.reasons, ensure_ascii=False),
            )
            for position, candidate in enumerate(candidates)
        ]

    def _insert_queue_rows(self, session_id: int, rows: list[tuple[object, ...]]) -> None:
        self.conn.executemany(
            """
            INSERT INTO session_queue_items (
              session_id, position, track_id, track_path, audio_hash, title, artist,
              phase_label, score, confidence, reasons_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ((session_id, *row) for row in rows),
        )

    def session_queue_items(self, session_id: int) -> list[dict[str, object]]:
        """Return one session's queue snapshot in original order."""

        rows = self.conn.execute(
            """
            SELECT *
            FROM session_queue_items
            WHERE session_id = ?
            ORDER BY position
            """,
            (session_id,),
        ).fetchall()
        return [
            {
                "position": int(row["position"]),
                "track_id": int(row["track_id"]) if row["track_id"] is not None else None,
                "track_path": str(row["track_path"]),
                "audio_hash": row["audio_hash"] if "audio_hash" in row.keys() else None,
                "title": row["title"],
                "artist": row["artist"],
                "phase_label": str(row["phase_label"]),
                "score": float(row["score"]),
                "confidence": str(row["confidence"]),
                "reasons": list(json.loads(row["reasons_json"])),
            }
            for row in rows
        ]

    def save_session_bookmark(self, session_id: int, name: str | None = None) -> None:
        """Save or rename one session bookmark."""

        self.conn.execute(
            """
            INSERT INTO session_bookmarks (session_id, name)
            VALUES (?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
              name=excluded.name,
              saved_at=CURRENT_TIMESTAMP
            """,
            (session_id, name),
        )
        self.conn.commit()

    def delete_session_bookmark(self, session_id: int) -> None:
        """Remove one session bookmark if present."""

        self.conn.execute("DELETE FROM session_bookmarks WHERE session_id = ?", (session_id,))
        self.conn.commit()

    def history_session_rows(
        self,
        include_all: bool = False,
        saved_only: bool = False,
    ) -> list[dict[str, object]]:
        """Return session summaries for the history domain."""

        where = ""
        if saved_only:
            where = "WHERE bookmark.session_id IS NOT NULL"
        elif not include_all:
            where = """
            WHERE bookmark.session_id IS NOT NULL
               OR EXISTS (SELECT 1 FROM plays WHERE plays.session_id = sessions.id)
            """
        rows = self.conn.execute(
            f"""
            SELECT sessions.*,
                   bookmark.name AS bookmark_name,
                   bookmark.saved_at AS bookmarked_at,
                   (SELECT COUNT(*) FROM plays WHERE plays.session_id = sessions.id) AS play_count,
                   (
                     SELECT COUNT(*) FROM session_queue_items
                     WHERE session_queue_items.session_id = sessions.id
                   ) AS queue_count
            FROM sessions
            LEFT JOIN session_bookmarks AS bookmark ON bookmark.session_id = sessions.id
            {where}
            ORDER BY sessions.started_at DESC, sessions.id DESC
            """
        ).fetchall()
        return [dict(row) for row in rows]

    def history_session_row(self, session_id: int) -> dict[str, object] | None:
        """Return one session summary for the history domain."""

        row = self.conn.execute(
            """
            SELECT sessions.*,
                   bookmark.name AS bookmark_name,
                   bookmark.saved_at AS bookmarked_at,
                   (SELECT COUNT(*) FROM plays WHERE plays.session_id = sessions.id) AS play_count,
                   (
                     SELECT COUNT(*) FROM session_queue_items
                     WHERE session_queue_items.session_id = sessions.id
                   ) AS queue_count
            FROM sessions
            LEFT JOIN session_bookmarks AS bookmark ON bookmark.session_id = sessions.id
            WHERE sessions.id = ?
            """,
            (session_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def session_phase_rows(self, session_id: int) -> list[dict[str, object]]:
        """Return persisted phases for one session in original order."""

        rows = self.conn.execute(
            """
            SELECT label, start_sec, end_sec, target_arousal, target_valence,
                   target_energy, vocal_policy
            FROM session_phases
            WHERE session_id = ?
            ORDER BY start_sec, id
            """,
            (session_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def session_feedback_rows(self, session_id: int) -> list[dict[str, object]]:
        """Return feedback recorded for one session."""

        rows = self.conn.execute(
            """
            SELECT id, track_id, type, value, created_at
            FROM feedback
            WHERE session_id = ?
            ORDER BY created_at, id
            """,
            (session_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def current_session_id(self) -> int | None:
        """Return the current session id if one is known."""

        if not self.history_enabled:
            return None
        value = self.get_app_state("current_session_id")
        return int(value) if value else None

    def set_app_state(self, key: str, value: str) -> None:
        """Set one local application state value."""

        self.conn.execute("INSERT OR REPLACE INTO app_state (key, value) VALUES (?, ?)", (key, value))
        self.conn.commit()

    def get_app_state(self, key: str) -> str | None:
        """Return one local application state value."""

        row = self.conn.execute("SELECT value FROM app_state WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else None

    def delete_app_state(self, key: str) -> None:
        """Delete one local application state value."""

        self.conn.execute("DELETE FROM app_state WHERE key = ?", (key,))
        self.conn.commit()

    def record_feedback(
        self,
        feedback_type: str,
        value: str | None = None,
        session_id: int | None = None,
        track_id: int | None = None,
    ) -> bool:
        """Return whether contextual feedback was saved."""

        if not self.history_enabled:
            return False
        with self.conn:
            if not self._begin_session_write(session_id):
                return False
            self._insert_feedback(feedback_type, value, session_id, track_id)
        return True

    def _insert_feedback(
        self, feedback_type: str, value: str | None, session_id: int | None, track_id: int | None,
    ) -> None:
        self.conn.execute(
            "INSERT INTO feedback (session_id, track_id, type, value) VALUES (?, ?, ?, ?)",
            (session_id, track_id, feedback_type, value),
        )

    def set_track_reaction(self, track_id: int, reaction: TrackReaction) -> None:
        """Set one stable reaction for a persisted track."""

        if reaction not in {"liked", "disliked"}:
            raise ValueError(f"Unsupported track reaction: {reaction}")
        if self.get_track(track_id) is None:
            raise ValueError(f"Unknown track id: {track_id}")
        self.conn.execute(
            """
            INSERT INTO track_reactions (track_id, reaction)
            VALUES (?, ?)
            ON CONFLICT(track_id) DO UPDATE SET
              reaction=excluded.reaction,
              updated_at=CURRENT_TIMESTAMP
            """,
            (track_id, reaction),
        )
        self.conn.commit()

    def get_track_reaction(self, track_id: int) -> TrackReaction | None:
        """Return the current stable reaction for one track."""

        row = self.conn.execute(
            "SELECT reaction FROM track_reactions WHERE track_id = ?",
            (track_id,),
        ).fetchone()
        if row is None:
            return None
        reaction = str(row["reaction"])
        if reaction not in {"liked", "disliked"}:
            raise RuntimeError(f"Invalid stored track reaction: {reaction}")
        return cast(TrackReaction, reaction)

    def has_disliked_tracks(self) -> bool:
        """Check whether the player should offer the Disliked list without loading it."""

        return self.conn.execute(
            "SELECT 1 FROM track_reactions WHERE reaction = 'disliked' LIMIT 1"
        ).fetchone() is not None

    def recording_signals(self, track: Track) -> tuple[TrackReaction | None, float | None]:
        """Read live reaction and energy against the same indexed recording."""

        if track.id is None:
            return None, None
        row = self.conn.execute(
            """
            SELECT t.*, r.reaction, COALESCE(f.energy, f.arousal_estimate) AS level
            FROM tracks t
            LEFT JOIN track_reactions r ON r.track_id = t.id
            LEFT JOIN track_features f ON f.track_id = t.id
            WHERE t.id = ?
            """,
            (track.id,),
        ).fetchone()
        if row is None or not track.same_recording(track_from_row(row)):
            return None, None
        return row["reaction"], row["level"]

    def clear_track_reaction(self, track_id: int) -> bool:
        """Clear one stable reaction and report whether it existed."""

        cursor = self.conn.execute("DELETE FROM track_reactions WHERE track_id = ?", (track_id,))
        self.conn.commit()
        return cursor.rowcount > 0

    def restore_disliked_track(self, track: Track) -> bool:
        """Clear only the displayed recording's Dislike, even if its file is offline."""

        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            if self.matching_track(track) is None:
                return False
            cursor = self.conn.execute(
                "DELETE FROM track_reactions WHERE track_id = ? AND reaction = 'disliked'", (track.id,)
            )
            return cursor.rowcount > 0

    def list_track_reactions(self, reaction: TrackReaction | None = None) -> list[dict[str, object]]:
        """Return stable reactions with effective display metadata."""

        if reaction is not None and reaction not in {"liked", "disliked"}:
            raise ValueError(f"Unsupported track reaction: {reaction}")
        rows = self.conn.execute(
            """
            SELECT t.*, r.reaction, r.created_at AS reacted_at, r.updated_at AS reaction_updated_at
            FROM track_reactions r JOIN tracks t ON t.id = r.track_id
            WHERE (? IS NULL OR reaction = ?)
            ORDER BY r.updated_at DESC, r.track_id
            """,
            (reaction, reaction),
        ).fetchall()
        result: list[dict[str, object]] = []
        for row in rows:
            track = apply_metadata_overrides(track_from_row(row), self.metadata_overrides(row["id"]))
            result.append(
                {
                    "track": track,
                    "track_id": track.id,
                    "reaction": str(row["reaction"]),
                    "title": track.title,
                    "artist": track.artist,
                    "path": track.path,
                    "created_at": str(row["reacted_at"]),
                    "updated_at": str(row["reaction_updated_at"]),
                }
            )
        return result

    def start_play(
        self, session_id: int | None, track_id: int | None, *, player: tuple[int, Path] | None = None
    ) -> int | None:
        """Publish the player and its optional history record together."""

        with self.conn:
            play_id = None
            if track_id is not None and self.history_enabled and self._begin_session_write(session_id):
                cursor = self.conn.execute(
                    "INSERT INTO plays (session_id, track_id) VALUES (?, ?)",
                    (session_id, track_id),
                )
                play_id = int(cursor.lastrowid)
            if player is not None:
                pid, ipc_path = player
                values = [(CURRENT_MPV_PID_KEY, str(pid)), (CURRENT_MPV_IPC_PATH_KEY, str(ipc_path))]
                if play_id is None:
                    self.conn.execute("DELETE FROM app_state WHERE key = ?", (CURRENT_PLAY_ID_KEY,))
                else:
                    values.append((CURRENT_PLAY_ID_KEY, str(play_id)))
                self.conn.executemany("INSERT OR REPLACE INTO app_state (key, value) VALUES (?, ?)", values)
            return play_id

    def clear_playback(self, player: tuple[int, Path] | None, skipped: bool = False) -> bool:
        """Release the recorded player only if it still belongs to the caller."""

        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            if player is not None:
                pid, ipc_path = player
                if (
                    self.get_app_state(CURRENT_MPV_PID_KEY) != str(pid)
                    or self.get_app_state(CURRENT_MPV_IPC_PATH_KEY) != str(ipc_path)
                ):
                    return False
            play_id = self.get_app_state(CURRENT_PLAY_ID_KEY)
            self.conn.execute(
                "DELETE FROM app_state WHERE key IN (?, ?, ?)",
                (CURRENT_MPV_PID_KEY, CURRENT_MPV_IPC_PATH_KEY, CURRENT_PLAY_ID_KEY),
            )
            if play_id and play_id.isdecimal():
                self._finish_play(int(play_id), skipped)
            return True

    def end_play(self, play_id: int, skipped: bool = False) -> None:
        """Mark one local playback event as ended."""

        with self.conn:
            self._finish_play(play_id, skipped)

    def _finish_play(self, play_id: int, skipped: bool) -> None:
        self.conn.execute(
            "UPDATE plays SET ended_at = CURRENT_TIMESTAMP, skipped = ? WHERE id = ?",
            (int(skipped), play_id),
        )

    def track_id_for_path(self, path: str) -> int | None:
        """Look up the exact local path reported by mpv."""

        row = self.conn.execute("SELECT id FROM tracks WHERE path = ?", (path,)).fetchone()
        return int(row["id"]) if row is not None else None

    def playing_session_id(self, play_id: int) -> int | None:
        """Return the session for an open play, not the last planned Request."""

        row = self.conn.execute(
            "SELECT session_id FROM plays WHERE id = ? AND ended_at IS NULL", (play_id,)
        ).fetchone()
        return int(row["session_id"]) if row and row["session_id"] is not None else None

    def preview_matches(self, play_id: int, track_id: int) -> bool:
        """A single-track preview loses its track link when a scan replaces the recording."""

        return self.conn.execute(
            "SELECT 1 FROM plays WHERE id = ? AND session_id IS NULL AND ended_at IS NULL AND track_id = ?",
            (play_id, track_id),
        ).fetchone() is not None

    def preference_generation(self) -> int:
        """Only privacy erasure invalidates an already loaded request."""

        return int(self.get_app_state(PREFERENCE_GENERATION_KEY) or 0)

    def preference_snapshot(self) -> PreferenceSnapshot:
        """Read active rules and explicit reactions at one SQLite read point."""

        self.conn.execute("SAVEPOINT read_preferences")
        try:
            generation = self.preference_generation()
            rules = tuple(self.list_profile_rules())
            reactions = {}
            recordings = {}
            for row in self.conn.execute(
                "SELECT tracks.*, reaction FROM track_reactions JOIN tracks ON tracks.id = track_reactions.track_id"
            ):
                reactions[row["id"]] = cast(TrackReaction, row["reaction"])
                recordings[row["id"]] = track_from_row(row)
        finally:
            self.conn.execute("RELEASE read_preferences")
        return PreferenceSnapshot(generation, rules, MappingProxyType(reactions), MappingProxyType(recordings))

    def profile_summary(self) -> dict[str, int]:
        """Return counts of locally stored user data."""

        summary: dict[str, int] = {}
        for table in (
            "tracks",
            "track_features",
            "track_enrichment",
            "sessions",
            "session_phases",
            "session_queue_items",
            "session_bookmarks",
            "plays",
            "feedback",
            "track_reactions",
            "profile_rules",
        ):
            row = self.conn.execute(f"SELECT COUNT(*) AS count FROM {table}").fetchone()
            summary[table] = int(row["count"])
        return summary

    def upsert_profile_rule(self, rule: ProfileRule) -> int:
        """Insert or update one local profile rule."""

        with self.conn:
            return self._write_profile_rule(rule)

    def apply_profile_rules(self, rules: list[ProfileRule]) -> None:
        """Apply a reviewed group in one transaction, without replacing active preferences."""

        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            active = {rule.key for rule in self.list_profile_rules()}
            for rule in rules:
                if rule.key in active:
                    raise RuntimeError("Preferences changed. Review the pending group again.")
                self._write_profile_rule(rule)
                active.add(rule.key)

    def _write_profile_rule(self, rule: ProfileRule) -> int:
        self.conn.execute("DELETE FROM profile_rules WHERE key = ? AND source = ?", (rule.key, rule.source))
        cursor = self.conn.execute(
            """
            INSERT INTO profile_rules (key, value, source, confidence)
            VALUES (?, ?, ?, ?)
            """,
            (rule.key, rule.value, rule.source, rule.confidence),
        )
        return int(cursor.lastrowid)

    def delete_profile_rule(self, rule: ProfileRule) -> bool:
        """Remove only the reviewed rule, even if its row ID has been reused."""

        with self.conn:
            cursor = self.conn.execute(
                "DELETE FROM profile_rules WHERE id = ? AND key = ? AND value = ? AND source = ? AND confidence = ?",
                (rule.id, rule.key, rule.value, rule.source, rule.confidence),
            )
        return cursor.rowcount == 1

    def list_profile_rules(self) -> list[ProfileRule]:
        """Return active local profile rules."""

        rows = self.conn.execute(
            """
            SELECT id, key, value, source, confidence
            FROM profile_rules
            ORDER BY created_at, id
            """
        ).fetchall()
        return [
            ProfileRule(
                id=int(row["id"]),
                key=str(row["key"]),
                value=str(row["value"]),
                source=str(row["source"]),
                confidence=str(row["confidence"]),
            )
            for row in rows
        ]

    def upsert_enrichment(self, record: EnrichmentRecord) -> None:
        """Insert or update a source-attributed track enrichment field."""

        self.conn.execute(
            """
            INSERT INTO track_enrichment (
              track_id, field, value, tier, source, confidence, is_online
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(track_id, field, tier, source) DO UPDATE SET
              value=excluded.value,
              confidence=excluded.confidence,
              is_online=excluded.is_online,
              fetched_at=CURRENT_TIMESTAMP
            """,
            (
                record.track_id,
                record.field,
                record.value,
                record.tier,
                record.source,
                record.confidence,
                1 if record.is_online else 0,
            ),
        )
        self.conn.commit()

    def list_enrichment(self, track_id: int) -> list[EnrichmentRecord]:
        """Return source-attributed enrichment fields for one track."""

        rows = self.conn.execute(
            """
            SELECT track_id, field, value, tier, source, confidence, is_online
            FROM track_enrichment
            WHERE track_id = ?
            ORDER BY tier, field, source
            """,
            (track_id,),
        ).fetchall()
        return [
            EnrichmentRecord(
                track_id=int(row["track_id"]),
                field=str(row["field"]),
                value=str(row["value"]),
                tier=row["tier"],
                source=str(row["source"]),
                confidence=str(row["confidence"]),
                is_online=bool(row["is_online"]),
            )
            for row in rows
        ]

    def metadata_overrides(self, track_id: int) -> dict[str, str]:
        """Return manual metadata overrides for one track."""

        rows = self.conn.execute(
            """
            SELECT track_id, field, value, tier, source, confidence, is_online
            FROM track_enrichment
            WHERE track_id = ?
              AND source = ?
              AND tier = ?
              AND field IN (?, ?)
            ORDER BY field
            """,
            (
                track_id,
                METADATA_OVERRIDE_SOURCE,
                METADATA_OVERRIDE_TIER,
                METADATA_TITLE_FIELD,
                METADATA_ARTIST_FIELD,
            ),
        ).fetchall()
        return metadata_override_values(
            [
                EnrichmentRecord(
                    track_id=int(row["track_id"]),
                    field=str(row["field"]),
                    value=str(row["value"]),
                    tier=row["tier"],
                    source=str(row["source"]),
                    confidence=str(row["confidence"]),
                    is_online=bool(row["is_online"]),
                )
                for row in rows
            ]
        )

    def metadata_overrides_by_track(self) -> dict[int, dict[str, str]]:
        """Return manual metadata overrides keyed by track id."""

        rows = self.conn.execute(
            """
            SELECT track_id, field, value, tier, source, confidence, is_online
            FROM track_enrichment
            WHERE source = ?
              AND tier = ?
              AND field IN (?, ?)
            ORDER BY track_id, field
            """,
            (
                METADATA_OVERRIDE_SOURCE,
                METADATA_OVERRIDE_TIER,
                METADATA_TITLE_FIELD,
                METADATA_ARTIST_FIELD,
            ),
        ).fetchall()
        grouped: dict[int, list[EnrichmentRecord]] = {}
        for row in rows:
            track_id = int(row["track_id"])
            grouped.setdefault(track_id, []).append(
                EnrichmentRecord(
                    track_id=track_id,
                    field=str(row["field"]),
                    value=str(row["value"]),
                    tier=row["tier"],
                    source=str(row["source"]),
                    confidence=str(row["confidence"]),
                    is_online=bool(row["is_online"]),
                )
            )
        return {track_id: metadata_override_values(records) for track_id, records in grouped.items()}

    def upsert_metadata_override(self, track_id: int, field: str, value: str) -> None:
        """Store one manual metadata override field for a track."""

        if field not in {METADATA_TITLE_FIELD, METADATA_ARTIST_FIELD}:
            raise ValueError(f"Unsupported metadata override field: {field}")
        self.upsert_enrichment(
            EnrichmentRecord(
                track_id=track_id,
                field=field,
                value=value,
                tier=METADATA_OVERRIDE_TIER,
                source=METADATA_OVERRIDE_SOURCE,
                confidence="manual",
                is_online=False,
            )
        )

    def clear_metadata_overrides(self, track_id: int) -> int:
        """Delete manual title and artist overrides for one track."""

        with self.conn:
            return self._delete_metadata_overrides(track_id)

    def _delete_metadata_overrides(self, track_id: int) -> int:
        cursor = self.conn.execute(
            """
            DELETE FROM track_enrichment
            WHERE track_id = ?
              AND source = ?
              AND tier = ?
              AND field IN (?, ?)
            """,
            (
                track_id,
                METADATA_OVERRIDE_SOURCE,
                METADATA_OVERRIDE_TIER,
                METADATA_TITLE_FIELD,
                METADATA_ARTIST_FIELD,
            ),
        )
        return int(cursor.rowcount)

    def _clear_preferences(self) -> None:
        """Invalidate in-memory snapshots in the same transaction as erasure."""

        self.conn.execute("DELETE FROM profile_rules")
        self.conn.execute("DELETE FROM feedback")
        self.conn.execute("DELETE FROM track_reactions")
        self.conn.execute(
            "INSERT INTO app_state(key, value) VALUES (?, '1') "
            "ON CONFLICT(key) DO UPDATE SET value = value + 1",
            (PREFERENCE_GENERATION_KEY,),
        )

    def delete_profile_data(self) -> None:
        """Delete user profile, play, feedback, and session data while keeping scanned tracks."""

        with self.conn:
            self.conn.execute("PRAGMA secure_delete = ON")
            self._clear_preferences()
            self._clear_history()

    def _clear_history(self) -> None:
        # Bulk clear before deleting parents, rather than scanning children for each session.
        for table in ("plays", "session_bookmarks", "session_queue_items", "session_phases", "sessions"):
            self.conn.execute(f"DELETE FROM {table}")
        self.conn.execute("DELETE FROM app_state WHERE key IN ('current_session_id', 'current_play_id')")

    def delete_personalization_data(self) -> None:
        """Delete feedback and active profile rules while preserving sessions."""

        with self.conn:
            self.conn.execute("PRAGMA secure_delete = ON")
            self._clear_preferences()

    def delete_history_data(self, preserve_feedback: bool = True) -> None:
        """Delete session history, optionally preserving detached feedback."""

        with self.conn:
            self.conn.execute("PRAGMA secure_delete = ON")
            if preserve_feedback:
                self.conn.execute("UPDATE feedback SET session_id = NULL")
            else:
                self.conn.execute("DELETE FROM feedback")
            self._clear_history()


def track_from_row(row: sqlite3.Row) -> Track:
    """Build a Track from a SQLite row."""

    return Track(
        id=int(row["id"]),
        path=Path(row["path"]),
        file_hash=row["file_hash"],
        audio_hash=row["audio_hash"] if "audio_hash" in row.keys() else None,
        mtime=float(row["mtime"]),
        title=row["title"],
        artist=row["artist"],
        album=row["album"],
        genre=row["genre"],
        duration=row["duration"],
        format=row["format"],
    )
