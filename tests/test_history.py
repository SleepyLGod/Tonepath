import json
import os
import tempfile
import unittest
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from tonepath.cli import app
from tonepath.db import TonepathStore
from tonepath.history import (
    create_replay_session,
    export_history_bundle,
    list_history,
    load_history,
    prepare_replay,
    saved_selection,
)
from tonepath.models import CandidateScore, SessionPhase, SessionPlan, SessionRequest, Track, TrackFeatures
from tonepath.playback import MpvAdapter
from tonepath.planner import plan_session
from tonepath.preparation import scan_library
from tonepath.scanner import fingerprint, read_track
from tonepath.session import SessionRunner
from tonepath.tui_history import history_replay_status
from tests.test_analysis import write_wave


class FakeProcess:
    pid = 4321


class HistoryPersistenceTest(unittest.TestCase):
    def test_new_history_tables_are_created_for_an_existing_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tonepath.db"
            store = TonepathStore(path)
            store.close()

            reopened = TonepathStore(path)
            tables = {
                str(row["name"])
                for row in reopened.conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            self.assertIn("session_queue_items", tables)
            self.assertIn("session_bookmarks", tables)
            reopened.close()

    def test_replace_session_queue_preserves_order_and_display_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            track_id = self.add_track(store, tmp, "a.mp3", title="Original", artist="Artist")
            plan = self.plan()
            session_id = store.save_session(plan)
            track = store.get_track(track_id)
            self.assertIsNotNone(track)
            candidate = CandidateScore(
                track=track,
                phase=plan.phases[0],
                score=1.25,
                confidence="high",
                reasons=("low vocalness", "phase energy fit"),
            )

            store.replace_session_queue(session_id, [candidate])
            rows = store.session_queue_items(session_id)

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["position"], 0)
            self.assertEqual(rows[0]["track_id"], track_id)
            self.assertEqual(rows[0]["track_path"], str(track.path))
            self.assertEqual(rows[0]["title"], "Original")
            self.assertEqual(rows[0]["artist"], "Artist")
            self.assertEqual(rows[0]["phase_label"], "focus")
            self.assertEqual(rows[0]["score"], 1.25)
            self.assertEqual(rows[0]["confidence"], "high")
            self.assertEqual(rows[0]["reasons"], ["low vocalness", "phase energy fit"])
            store.close()

    def test_track_deletion_keeps_queue_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            track_id = self.add_track(store, tmp, "a.mp3", title="Snapshot", artist="Artist")
            plan = self.plan()
            session_id = store.save_session(plan)
            track = store.get_track(track_id)
            self.assertIsNotNone(track)
            store.replace_session_queue(
                session_id,
                [CandidateScore(track, plan.phases[0], 1.0, "high", ("selected",))],
            )

            store.conn.execute("DELETE FROM tracks WHERE id = ?", (track_id,))
            store.conn.commit()
            rows = store.session_queue_items(session_id)

            self.assertEqual(len(rows), 1)
            self.assertIsNone(rows[0]["track_id"])
            self.assertEqual(rows[0]["title"], "Snapshot")
            self.assertEqual(rows[0]["artist"], "Artist")
            store.close()

    def test_session_deletion_cascades_queue_and_bookmark(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            track_id = self.add_track(store, tmp, "a.mp3")
            plan = self.plan()
            session_id = store.save_session(plan)
            track = store.get_track(track_id)
            self.assertIsNotNone(track)
            store.replace_session_queue(
                session_id,
                [CandidateScore(track, plan.phases[0], 1.0, "high", ("selected",))],
            )
            store.save_session_bookmark(session_id, "Focus path")

            store.conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            store.conn.commit()

            queue_count = store.conn.execute(
                "SELECT COUNT(*) AS count FROM session_queue_items"
            ).fetchone()["count"]
            bookmark_count = store.conn.execute(
                "SELECT COUNT(*) AS count FROM session_bookmarks"
            ).fetchone()["count"]
            self.assertEqual(queue_count, 0)
            self.assertEqual(bookmark_count, 0)
            store.close()

    def test_profile_delete_reports_and_clears_history_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            track_id = self.add_track(store, tmp, "a.mp3")
            plan = self.plan()
            session_id = store.save_session(plan)
            track = store.get_track(track_id)
            self.assertIsNotNone(track)
            store.replace_session_queue(
                session_id,
                [CandidateScore(track, plan.phases[0], 1.0, "high", ("selected",))],
            )
            store.save_session_bookmark(session_id, "Focus path")

            before = store.profile_summary()
            self.assertEqual(before["session_queue_items"], 1)
            self.assertEqual(before["session_bookmarks"], 1)

            store.delete_profile_data()

            after = store.profile_summary()
            self.assertEqual(after["sessions"], 0)
            self.assertEqual(after["session_queue_items"], 0)
            self.assertEqual(after["session_bookmarks"], 0)
            self.assertEqual(after["tracks"], 1)
            store.close()

    @staticmethod
    def plan() -> SessionPlan:
        request = SessionRequest("focus", "irritated", "focus", 1800, no_vocals=True)
        phase = SessionPhase("focus", 0, 1800, 0.35, 0.55, 0.35, "avoid")
        return SessionPlan(request, (phase,))

    @staticmethod
    def add_track(
        store: TonepathStore,
        tmp: str,
        name: str,
        title: str | None = None,
        artist: str | None = None,
    ) -> int:
        path = Path(tmp) / name
        path.write_bytes(b"not real audio")
        return store.upsert_track(
            Track(
                id=None,
                path=path,
                file_hash=fingerprint(path),
                mtime=1.0,
                title=title or name,
                artist=artist or "artist",
                album=None,
                genre=None,
                duration=120.0,
                format="mp3",
            )
        )


class HistoryDomainTest(unittest.TestCase):
    def test_default_history_only_includes_played_or_saved_sessions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            track_id = HistoryPersistenceTest.add_track(store, tmp, "a.mp3")
            hidden_id = store.save_session(HistoryPersistenceTest.plan())
            played_id = store.save_session(HistoryPersistenceTest.plan())
            saved_id = store.save_session(HistoryPersistenceTest.plan())
            store.start_play(played_id, track_id)
            store.save_session_bookmark(saved_id, "Saved")

            default_ids = [session.id for session in list_history(store)]
            all_ids = [session.id for session in list_history(store, include_all=True)]
            saved_ids = [session.id for session in list_history(store, saved_only=True)]

            self.assertNotIn(hidden_id, default_ids)
            self.assertEqual(set(default_ids), {played_id, saved_id})
            self.assertEqual(set(all_ids), {hidden_id, played_id, saved_id})
            self.assertEqual(saved_ids, [saved_id])
            store.close()

    def test_load_history_keeps_snapshot_after_track_is_removed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            track_id = HistoryPersistenceTest.add_track(
                store,
                tmp,
                "a.mp3",
                title="Historical title",
                artist="Historical artist",
            )
            session_id = self.save_queue(store, [track_id])
            store.conn.execute("DELETE FROM tracks WHERE id = ?", (track_id,))
            store.conn.commit()

            record = load_history(store, session_id)

            self.assertEqual(record.queue[0].title, "Historical title")
            self.assertEqual(record.queue[0].artist, "Historical artist")
            self.assertIsNone(record.queue[0].track_id)
            store.close()

    def test_prepare_replay_preserves_order_and_omits_missing_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            first_id = HistoryPersistenceTest.add_track(store, tmp, "first.mp3")
            missing_id = HistoryPersistenceTest.add_track(store, tmp, "missing.mp3")
            last_id = HistoryPersistenceTest.add_track(store, tmp, "last.mp3")
            source_session_id = self.save_queue(store, [first_id, missing_id, last_id])
            (Path(tmp) / "missing.mp3").rename(Path(tmp) / "moved-missing.mp3")

            replay = prepare_replay(store, source_session_id)

            self.assertEqual(
                [candidate.track.path.name for candidate in replay.candidates],
                ["first.mp3", "last.mp3"],
            )
            self.assertEqual([item.path.name for item in replay.omitted], ["missing.mp3"])
            new_session_id = create_replay_session(store, replay)
            self.assertNotEqual(new_session_id, source_session_id)
            self.assertEqual(
                [Path(str(row["track_path"])).name for row in store.session_queue_items(new_session_id)],
                ["first.mp3", "last.mp3"],
            )
            self.assertEqual(len(store.session_queue_items(source_session_id)), 3)
            store.close()

    def test_prepare_replay_rejects_legacy_session_without_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            session_id = store.save_session(HistoryPersistenceTest.plan())

            with self.assertRaisesRegex(RuntimeError, "does not have a saved queue snapshot"):
                prepare_replay(store, session_id)
            store.close()

    def test_prepare_replay_rejects_when_every_file_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            track_id = HistoryPersistenceTest.add_track(store, tmp, "missing.mp3")
            session_id = self.save_queue(store, [track_id])
            (Path(tmp) / "missing.mp3").rename(Path(tmp) / "moved-missing.mp3")

            with self.assertRaisesRegex(RuntimeError, "No playable tracks remain"):
                prepare_replay(store, session_id)
            store.close()

    def test_export_writes_json_and_utf8_playlist_without_missing_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            first_id = HistoryPersistenceTest.add_track(
                store,
                tmp,
                "一首歌.mp3",
                title="一首歌",
                artist="Artist",
            )
            missing_id = HistoryPersistenceTest.add_track(store, tmp, "missing.mp3")
            session_id = self.save_queue(store, [first_id, missing_id])
            store.record_feedback("like", session_id=session_id, track_id=first_id)
            (Path(tmp) / "missing.mp3").rename(Path(tmp) / "moved-missing.mp3")
            output = Path(tmp) / "export"

            export_history_bundle(store, session_id, output)

            payload = (output / "session.json").read_text(encoding="utf-8")
            playlist = (output / "playlist.m3u8").read_text(encoding="utf-8")
            self.assertIn('"prompt": "focus"', payload)
            self.assertIn('"type": "like"', payload)
            self.assertIn('"omitted"', payload)
            self.assertIn('"contains_local_paths": true', payload)
            self.assertIn("一首歌.mp3", playlist)
            self.assertNotIn("missing.mp3", playlist)
            store.close()

    def test_export_refuses_nonempty_output_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            track_id = HistoryPersistenceTest.add_track(store, tmp, "a.mp3")
            session_id = self.save_queue(store, [track_id])
            output = Path(tmp) / "export"
            output.mkdir()
            (output / "keep.txt").write_text("keep", encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "not empty"):
                export_history_bundle(store, session_id, output)
            self.assertEqual((output / "keep.txt").read_text(encoding="utf-8"), "keep")
            store.close()

    def test_export_marks_track_available_when_current_path_was_renamed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            track_id = HistoryPersistenceTest.add_track(store, tmp, "old.mp3")
            session_id = self.save_queue(store, [track_id])
            new_path = Path(tmp) / "new.mp3"
            (Path(tmp) / "old.mp3").rename(new_path)
            store.conn.execute(
                "UPDATE tracks SET path = ? WHERE id = ?",
                (str(new_path), track_id),
            )
            store.conn.commit()
            output = Path(tmp) / "export"

            export_history_bundle(store, session_id, output)

            payload = json.loads((output / "session.json").read_text(encoding="utf-8"))
            playlist = (output / "playlist.m3u8").read_text(encoding="utf-8")
            self.assertTrue(payload["queue"][0]["available"])
            self.assertEqual(payload["omitted"], [])
            self.assertIn(str(new_path), playlist)
            store.close()

    def test_export_sanitizes_m3u_metadata_line_breaks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            track_id = HistoryPersistenceTest.add_track(
                store,
                tmp,
                "a.mp3",
                title="Line\nBreak",
                artist="Artist\rName",
            )
            session_id = self.save_queue(store, [track_id])
            output = Path(tmp) / "export"

            export_history_bundle(store, session_id, output)

            playlist = (output / "playlist.m3u8").read_text(encoding="utf-8")
            self.assertIn("#EXTINF:-1,Artist Name - Line Break", playlist)
            self.assertEqual(len(playlist.splitlines()), 3)
            store.close()

    def test_export_rejects_playlist_path_with_line_break(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            track_id = HistoryPersistenceTest.add_track(store, tmp, "bad\npath.mp3")
            session_id = self.save_queue(store, [track_id])
            output = Path(tmp) / "export"

            with self.assertRaisesRegex(RuntimeError, "line break"):
                export_history_bundle(store, session_id, output)
            self.assertFalse((output / "session.json").exists())
            self.assertFalse((output / "playlist.m3u8").exists())
            store.close()

    @staticmethod
    def save_queue(store: TonepathStore, track_ids: list[int]) -> int:
        plan = HistoryPersistenceTest.plan()
        session_id = store.save_session(plan)
        candidates: list[CandidateScore] = []
        for position, track_id in enumerate(track_ids):
            track = store.get_track(track_id)
            if track is None:
                raise AssertionError("test track missing")
            candidates.append(
                CandidateScore(
                    track,
                    plan.phases[0],
                    1.0 - position / 10,
                    "high",
                    (f"reason {position}",),
                )
            )
        store.replace_session_queue(session_id, candidates)
        return session_id


class HistoryRequestTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": str(self.root)}))
        self.store = self.enterContext(closing(TonepathStore()))
        track_id = HistoryPersistenceTest.add_track(self.store, str(self.root), "song.mp3")
        self.track = self.store.get_track(track_id)

    def save(self, plan: SessionPlan) -> int:
        session_id = self.store.save_session(plan)
        self.store.replace_session_queue(session_id, [CandidateScore(self.track, plan.phases[0], 1, "high")])
        return session_id

    def test_old_player_cannot_attach_to_a_new_path_after_history_reset(self) -> None:
        self.store.upsert_features(TrackFeatures(self.track.id, energy=.3, bpm=85, loudness=-16))
        old = SessionRunner(self.store, "sleep")
        erased = old.session_id
        self.assertIsNotNone(erased)
        play = self.store.start_play(erased, self.track.id)
        self.store.set_app_state("current_play_id", str(play))
        with closing(TonepathStore(self.store.path)) as other:
            other.delete_history_data()
            self.assertIsNone(self.store.get_app_state("current_play_id"))
            self.assertIsNone(self.store.start_play(erased, self.track.id))
            self.assertFalse(self.store.record_feedback("skip", session_id=erased, track_id=self.track.id))
            fresh = self.save(plan_session("focus"))
            self.assertNotEqual(fresh, erased)
            before = load_history(other, fresh)
            old.apply_feedback("no-vocals")
            self.assertTrue(old.force_no_vocals)
            self.assertIsNone(old.session_id)
            self.assertEqual(load_history(other, fresh), before)
            self.assertEqual(list_history(other), [])
            self.assertEqual(other.profile_summary()["plays"], 0)
            self.assertEqual(other.profile_summary()["feedback"], 0)
            with self.assertRaisesRegex(RuntimeError, "not found"):
                prepare_replay(other, erased)

    def test_deleted_session_ids_stay_retired_across_profile_reset_and_reopen(self) -> None:
        first = self.save(plan_session("sleep"))
        self.store.delete_profile_data()
        with closing(TonepathStore(self.store.path)) as reopened:
            second = reopened.save_session(plan_session("focus"))
            self.assertGreater(second, first)
            self.assertIsNotNone(reopened.start_play(None, self.track.id))
            self.assertTrue(reopened.record_feedback("skip", track_id=self.track.id))
            self.assertEqual(list_history(reopened), [])
            self.assertEqual(reopened.session_feedback_rows(second), [])

    def test_session_deletion_detaches_events_without_losing_feedback(self) -> None:
        original = self.save(plan_session("focus"))
        play = self.store.start_play(original, self.track.id)
        self.store.record_feedback("skip", session_id=original, track_id=self.track.id)
        with self.store.conn:
            self.store.conn.execute("DELETE FROM sessions WHERE id = ?", (original,))
        self.assertIsNone(self.store.playing_session_id(play))
        other = self.save(plan_session("sleep"))
        self.assertGreater(other, original)
        self.assertFalse(list_history(self.store))
        self.assertFalse(self.store.session_feedback_rows(other))
        feedback = self.store.conn.execute("SELECT session_id, type, track_id FROM feedback").fetchone()
        self.assertEqual(tuple(feedback), (None, "skip", self.track.id))

    def test_legacy_events_keep_valid_links_and_detach_orphans_on_upgrade(self) -> None:
        session = self.save(plan_session("focus"))
        self.store.save_session_bookmark(session, "work")
        self.store.start_play(session, self.track.id)
        self.store.record_feedback("too-loud", session_id=session, track_id=self.track.id)
        before = load_history(self.store, session)
        # Pre-upgrade tables allowed session numbers even if no such session existed.
        self.store.delete_app_state("last_session_id")
        for table in ("plays", "feedback"):
            self.store.conn.executescript(f"""
                CREATE TABLE old_{table} AS SELECT * FROM {table};
                INSERT INTO old_{table} SELECT * FROM {table};
                UPDATE old_{table} SET id = 2, session_id = {session + 1} WHERE rowid = 2;
                DROP TABLE {table};
                ALTER TABLE old_{table} RENAME TO {table};
            """)
        self.store.init_schema()
        self.store.init_schema()
        self.assertEqual(load_history(self.store, session), before)
        for table in ("plays", "feedback"):
            rows = self.store.conn.execute(f"SELECT session_id, track_id FROM {table} ORDER BY id")
            self.assertEqual([tuple(row) for row in rows], [(session, self.track.id), (None, self.track.id)])
        self.assertFalse(self.store.conn.execute("PRAGMA foreign_key_check").fetchall())
        new_id = self.save(plan_session("sleep"))
        self.assertGreater(new_id, session + 1)
        self.assertEqual([s.id for s in list_history(self.store)], [session])

    def test_saved_requests_round_trip_without_reparsing(self) -> None:
        for prompt in ("focus", "focus for 30 minutes", "focus in 30 minutes"):
            with self.subTest(prompt=prompt):
                plan = plan_session(prompt)
                session_id = self.save(plan)
                with patch("tonepath.history.parse_request", side_effect=AssertionError("unexpected reparse")):
                    replay = prepare_replay(self.store, session_id)
                    self.assertEqual(replay.plan, plan)
                    new_id = create_replay_session(self.store, replay)
                    self.assertEqual(prepare_replay(self.store, new_id).plan, plan)

    def test_legacy_request_fallback_before_and_after_upgrade(self) -> None:
        plan = plan_session("focus in 30 minutes, quiet, not gloomy, no vocals")
        session_id = self.save(plan)
        for column in ("no_vocals", "quiet", "time_mode", "avoid_gloom"):
            self.store.conn.execute(f"ALTER TABLE sessions DROP COLUMN {column}")
        self.store.conn.commit()
        with closing(TonepathStore(self.store.path, read_only=True)) as legacy:
            self.assertEqual(prepare_replay(legacy, session_id).plan, plan)
        self.store.init_schema()
        self.store.init_schema()
        self.assertEqual(prepare_replay(self.store, session_id).plan, plan)
        original = self.store.history_session_row(session_id)
        self.assertIsNone(original["time_mode"])
        self.assertIsNone(original["avoid_gloom"])
        output = export_history_bundle(self.store, session_id, self.root / "legacy")
        self.assertNotIn("avoid_gloom", json.loads((output / "session.json").read_text())["request"])
        new_id = self.save(plan)
        output = export_history_bundle(self.store, new_id, self.root / "new")
        self.assertEqual(json.loads((output / "session.json").read_text())["request"], asdict(plan.request))


class RecordingHistoryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": str(self.root / "home")}))
        self.store = TonepathStore(self.root / "tonepath.db")
        self.addCleanup(self.store.close)
        self.path = self.root / "original.wav"
        write_wave(self.path, amplitude=9000)
        self.track_id = self.store.upsert_track(read_track(self.path))
        self.store.set_track_reaction(self.track_id, "disliked")
        self.store.upsert_features(TrackFeatures(self.track_id, energy=0.3))
        self.session_id = HistoryDomainTest.save_queue(self.store, [self.track_id])
        self.store.record_feedback("skip", session_id=self.session_id, track_id=self.track_id)
        self.session = load_history(self.store, self.session_id).session

    def test_rescan_follows_renamed_recording_without_rewriting_history(self) -> None:
        loaded = SessionRunner(self.store, "focus", initial_queue=prepare_replay(self.store, self.session_id).candidates)
        play = self.store.start_play(self.session_id, self.track_id)
        self.store.end_play(play)
        moved = self.path.rename(self.root / "renamed.wav")
        self.assertEqual(scan_library(self.store, (self.root,)).pruned, 0)
        self.assertEqual(self.store.get_track(self.track_id).title, "renamed")
        self.assertEqual(self.store.get_track_reaction(self.track_id), "disliked")
        self.assertEqual(self.store.get_features(self.track_id).energy, 0.3)
        record = load_history(self.store, self.session_id)
        self.assertEqual(record.queue[0].path, self.path)
        self.assertEqual(record.feedback[0].track_id, self.track_id)
        self.assertEqual(self.store.conn.execute("SELECT track_id FROM plays").fetchone()[0], self.track_id)
        saved = saved_selection(self.store, self.session_id, self.track_id)
        self.assertEqual((saved.track.path, saved.track.title), (moved, "original"))
        replay = prepare_replay(self.store, self.session_id)
        self.assertEqual(replay.candidates[0].track.path, moved)
        output = export_history_bundle(self.store, self.session_id, self.root / "bundle")
        self.assertIn(str(moved), (output / "playlist.m3u8").read_text())
        self.assertEqual(loaded.current(refresh_path=True).track.path, moved)
        loaded.toggle_track_reaction("liked")
        self.assertEqual(self.store.get_track_reaction(self.track_id), "liked")

    def test_retag_preserves_reaction_analysis_and_replay(self) -> None:
        from mutagen.id3 import TIT2
        from mutagen.wave import WAVE

        audio = WAVE(self.path)
        audio.add_tags()
        audio.tags.add(TIT2(encoding=3, text="Corrected"))
        audio.save()
        self.assertEqual(self.store.upsert_track(read_track(self.path)), self.track_id)
        self.assertEqual(self.store.get_track_reaction(self.track_id), "disliked")
        self.assertEqual(self.store.get_features(self.track_id).energy, 0.3)
        self.assertEqual(history_replay_status(self.store, self.session), "Ready")
        self.assertEqual(prepare_replay(self.store, self.session_id).candidates[0].track.title, "original")

    def test_replacement_cannot_inherit_feedback_or_replay_as_old_recording(self) -> None:
        loaded = SessionRunner(self.store, "focus", initial_queue=prepare_replay(self.store, self.session_id).candidates)
        before = self.path.stat()
        write_wave(self.path, amplitude=200)
        os.utime(self.path, ns=(before.st_atime_ns, before.st_mtime_ns))
        with self.assertRaisesRegex(RuntimeError, "Recording changed"):
            loaded.current(refresh_path=True)
        with self.assertRaisesRegex(RuntimeError, "No playable tracks remain"):
            prepare_replay(self.store, self.session_id)
        self.store.upsert_track(read_track(self.path))
        self.assertIsNone(self.store.get_track_reaction(self.track_id))
        with self.assertRaisesRegex(RuntimeError, "Recording changed"):
            loaded.current(refresh_path=True)
        with self.assertRaisesRegex(RuntimeError, "Recording changed"):
            loaded.toggle_track_reaction("liked")
        with self.assertRaisesRegex(RuntimeError, "Recording changed"):
            loaded.apply_feedback("skip")
        self.assertIsNone(self.store.get_features(self.track_id))
        self.assertIsNone(saved_selection(self.store, self.session_id, self.track_id))
        record = load_history(self.store, self.session_id)
        self.assertEqual(record.queue[0].title, "original")
        self.assertEqual(record.feedback[0].type, "skip")
        self.assertIsNone(record.feedback[0].track_id)
        self.assertEqual(history_replay_status(self.store, self.session), "Unavailable")
        output = export_history_bundle(self.store, self.session_id, self.root / "bundle")
        self.assertNotIn("original.wav", (output / "playlist.m3u8").read_text())
        self.assertFalse(json.loads((output / "session.json").read_text())["queue"][0]["available"])
        self.store.set_track_reaction(self.track_id, "liked")
        self.store.upsert_track(read_track(self.path))
        self.assertEqual(self.store.get_track_reaction(self.track_id), "liked")

    def test_rebuild_does_not_reattach_replaced_past_recording(self) -> None:
        ids = [self.track_id]
        for name, amplitude in (("second.wav", 400), ("third.wav", 500)):
            path = self.root / name
            write_wave(path, amplitude=amplitude)
            ids.append(self.store.upsert_track(read_track(path)))
        replay = prepare_replay(self.store, HistoryDomainTest.save_queue(self.store, ids))
        self.store.set_track_reaction(ids[2], "disliked")
        runner = SessionRunner(self.store, "focus", plan=replay.plan, initial_queue=replay.candidates)
        first = runner.current().track
        self.assertTrue(runner.move_next())
        # A copy of the played recording survives under a different name.
        copy = self.root / "copy.wav"
        write_wave(copy, amplitude=9000)
        copy_id = self.store.upsert_track(read_track(copy))
        self.store.upsert_features(TrackFeatures(copy_id, energy=.4, bpm=90, loudness=-16))
        self.store.set_track_reaction(copy_id, "liked")
        write_wave(first.path, amplitude=100)
        self.store.upsert_track(read_track(first.path))
        self.store.upsert_features(TrackFeatures(self.track_id, energy=.4, bpm=90, loudness=-16))
        runner.apply_feedback("no-vocals")
        rows = self.store.session_queue_items(runner.session_id)
        self.assertIsNone(rows[0]["track_id"])
        self.assertEqual(rows[0]["audio_hash"], first.audio_hash)
        # Only the replacement is eligible: it wasn't played or disliked.
        self.assertEqual([item.track.id for item in runner.upcoming()], [self.track_id])
        self.assertEqual(rows[2]["track_id"], self.track_id)
        self.assertNotEqual(rows[2]["audio_hash"], first.audio_hash)

    def test_replay_keeps_saved_copies_but_feedback_respects_a_legacy_index(self) -> None:
        self.store.set_track_reaction(self.track_id, "liked")
        self.store.upsert_features(TrackFeatures(self.track_id, energy=.4, bpm=90, loudness=-16))
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET audio_hash = NULL")
        ids = [self.track_id, self.track_id]
        replay = prepare_replay(self.store, HistoryDomainTest.save_queue(self.store, ids))
        self.assertEqual([item.track.id for item in replay.candidates], ids)
        self.assertTrue(replay.candidates[0].track.audio_hash)
        runner = SessionRunner(self.store, "focus", plan=replay.plan, initial_queue=replay.candidates)
        runner.apply_feedback("skip")
        self.assertIsNone(runner.current())

    def test_upgrade_preserves_legacy_queue_without_guessing_original_audio(self) -> None:
        self.store.conn.executescript("""
            DROP TABLE plays;
            CREATE TABLE plays (
              id INTEGER PRIMARY KEY, session_id INTEGER,
              track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
              phase_id INTEGER, started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
              ended_at TEXT, skipped INTEGER NOT NULL DEFAULT 0, position_sec REAL
            );
        """)
        play_id = self.store.start_play(self.session_id, self.track_id)
        self.store.end_play(play_id, skipped=True)
        original = self.store.conn.execute("SELECT * FROM plays").fetchone()
        self.store.conn.execute("ALTER TABLE tracks DROP COLUMN audio_hash")
        self.store.conn.execute("ALTER TABLE session_queue_items DROP COLUMN audio_hash")
        self.store.conn.commit()
        self.store.init_schema()
        self.store.init_schema()
        self.assertEqual(self.store.conn.execute("SELECT * FROM plays").fetchone(), original)
        self.assertEqual(load_history(self.store, self.session_id).queue[0].status, "unverified")
        self.assertEqual(len(prepare_replay(self.store, self.session_id).candidates), 1)
        fresh = HistoryDomainTest.save_queue(self.store, [self.track_id])
        self.assertEqual(load_history(self.store, fresh).queue[0].status, "available")
        self.store.upsert_track(read_track(self.path))
        self.assertEqual(self.store.get_track_reaction(self.track_id), "disliked")
        self.assertEqual(load_history(self.store, self.session_id).queue[0].status, "unverified")
        self.assertTrue(prepare_replay(self.store, self.session_id).unverified)
        self.assertFalse(prepare_replay(self.store, fresh).unverified)
        write_wave(self.path, amplitude=200)
        self.store.upsert_track(read_track(self.path))
        play = self.store.conn.execute("SELECT * FROM plays").fetchone()
        self.assertEqual(dict(play), {**dict(original), "track_id": None})
        for session_id in (self.session_id, fresh):
            with self.assertRaisesRegex(RuntimeError, "No playable tracks remain"):
                prepare_replay(self.store, session_id)

    def test_recreated_path_after_prune_must_match_original_recording(self) -> None:
        self.store.start_play(self.session_id, self.track_id)
        moved = self.path.rename(self.root / "moved.wav")
        self.store.prune_missing_tracks_under(self.root, set())
        record = load_history(self.store, self.session_id)
        self.assertEqual(record.session.play_count, 1)
        self.assertIsNone(record.feedback[0].track_id)
        write_wave(self.path, amplitude=300)
        with self.assertRaisesRegex(RuntimeError, "No playable tracks remain"):
            prepare_replay(self.store, self.session_id)
        self.path.rename(self.root / "other.wav")
        moved.rename(self.path)
        self.assertEqual(prepare_replay(self.store, self.session_id).candidates[0].track.path, self.path)
        restored = self.store.upsert_track(read_track(self.path))
        self.assertEqual(prepare_replay(self.store, self.session_id).candidates[0].track.id, restored)


class HistoryCliTest(unittest.TestCase):
    def test_list_filters_and_save_unsave_are_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}):
                store = TonepathStore()
                track_id = HistoryPersistenceTest.add_track(store, tmp, "a.mp3")
                hidden_id = store.save_session(HistoryPersistenceTest.plan())
                played_id = HistoryDomainTest.save_queue(store, [track_id])
                store.start_play(played_id, track_id)
                store.close()

                default_result = CliRunner().invoke(app, ["history", "list"])
                all_result = CliRunner().invoke(app, ["history", "list", "--all"])
                save_result = CliRunner().invoke(
                    app,
                    ["history", "save", str(hidden_id), "--name", "写代码"],
                )
                save_again = CliRunner().invoke(
                    app,
                    ["history", "save", str(hidden_id), "--name", "写代码"],
                )
                saved_result = CliRunner().invoke(app, ["history", "list", "--saved-only"])
                unsave_result = CliRunner().invoke(app, ["history", "unsave", str(hidden_id)])
                unsave_again = CliRunner().invoke(app, ["history", "unsave", str(hidden_id)])

                self.assertEqual(default_result.exit_code, 0, default_result.output)
                self.assertIn(f"\n   {played_id} ", default_result.output)
                self.assertNotIn(f"\n   {hidden_id} ", default_result.output)
                self.assertEqual(all_result.exit_code, 0, all_result.output)
                self.assertIn(f"\n   {hidden_id} ", all_result.output)
                self.assertEqual(save_result.exit_code, 0, save_result.output)
                self.assertEqual(save_again.exit_code, 0, save_again.output)
                self.assertIn("写代码", saved_result.output)
                self.assertEqual(unsave_result.exit_code, 0, unsave_result.output)
                self.assertEqual(unsave_again.exit_code, 0, unsave_again.output)

    def test_show_includes_original_request_and_rebuild_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}):
                store = TonepathStore()
                session_id = store.save_session(HistoryPersistenceTest.plan())
                store.close()

                result = CliRunner().invoke(app, ["history", "show", str(session_id)])

                self.assertEqual(result.exit_code, 0, result.output)
                self.assertIn("Request: focus", result.output)
                self.assertIn("uv run tonepath listen focus", result.output)
                self.assertIn("does not have a queue snapshot", result.output)

    def test_history_output_displays_rich_markup_as_literal_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}):
                store = TonepathStore()
                track_id = HistoryPersistenceTest.add_track(
                    store,
                    tmp,
                    "a.mp3",
                    title="[green]Track[/green]",
                    artist="[blue]Artist[/blue]",
                )
                plan = HistoryPersistenceTest.plan()
                session_id = store.save_session(
                    SessionPlan(
                        request=SessionRequest("[bold]focus[/bold]", "irritated", "focus", 1800),
                        phases=plan.phases,
                    )
                )
                track = store.get_track(track_id)
                self.assertIsNotNone(track)
                store.replace_session_queue(
                    session_id,
                    [CandidateScore(track, plan.phases[0], 1.0, "high", ("selected",))],
                )
                store.save_session_bookmark(session_id, "[red]Saved[/red]")
                store.close()

                list_result = CliRunner().invoke(app, ["history", "list", "--saved-only"])
                show_result = CliRunner().invoke(app, ["history", "show", str(session_id)])

                self.assertEqual(list_result.exit_code, 0, list_result.output)
                self.assertEqual(show_result.exit_code, 0, show_result.output)
                self.assertIn("[red]Save", list_result.output)
                self.assertIn("[bold]focus[/bold]", show_result.output)
                self.assertIn("[green]Track[/green]", show_result.output)

    def test_replay_dry_run_preserves_order_without_writing_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}):
                store = TonepathStore()
                first_id = HistoryPersistenceTest.add_track(store, tmp, "first.mp3")
                second_id = HistoryPersistenceTest.add_track(store, tmp, "second.mp3")
                session_id = HistoryDomainTest.save_queue(store, [first_id, second_id])
                before_count = store.conn.execute("SELECT COUNT(*) AS count FROM sessions").fetchone()["count"]
                store.close()

                result = CliRunner().invoke(
                    app,
                    ["history", "replay", str(session_id), "--dry-run"],
                )

                self.assertEqual(result.exit_code, 0, result.output)
                self.assertLess(result.output.index("first.mp3"), result.output.index("second.mp3"))
                self.assertIn("Dry-run only; replay session not saved.", result.output)
                reopened = TonepathStore()
                after_count = reopened.conn.execute("SELECT COUNT(*) AS count FROM sessions").fetchone()["count"]
                self.assertEqual(after_count, before_count)
                reopened.close()

    def test_background_replay_creates_new_session_and_records_first_play(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}):
                store = TonepathStore()
                first_id = HistoryPersistenceTest.add_track(store, tmp, "first.mp3")
                second_id = HistoryPersistenceTest.add_track(store, tmp, "second.mp3")
                source_id = HistoryDomainTest.save_queue(store, [first_id, second_id])
                store.close()

                with patch.object(MpvAdapter, "start", return_value=FakeProcess()), patch.object(
                    MpvAdapter, "wait_for_ipc"
                ):
                    result = CliRunner().invoke(
                        app,
                        ["history", "replay", str(source_id), "--background"],
                    )

                self.assertEqual(result.exit_code, 0, result.output)
                reopened = TonepathStore()
                current_id = reopened.current_session_id()
                self.assertIsNotNone(current_id)
                self.assertNotEqual(current_id, source_id)
                queue = reopened.session_queue_items(current_id)
                self.assertEqual([row["track_id"] for row in queue], [first_id, second_id])
                play = reopened.conn.execute(
                    "SELECT session_id, track_id FROM plays ORDER BY id DESC LIMIT 1"
                ).fetchone()
                self.assertEqual(play["session_id"], current_id)
                self.assertEqual(play["track_id"], first_id)
                reopened.close()

    def test_export_command_writes_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            output = Path(tmp) / "bundle"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}):
                store = TonepathStore()
                track_id = HistoryPersistenceTest.add_track(store, tmp, "a.mp3")
                session_id = HistoryDomainTest.save_queue(store, [track_id])
                store.close()

                result = CliRunner().invoke(
                    app,
                    ["history", "export", str(session_id), "--output", str(output)],
                )

                self.assertEqual(result.exit_code, 0, result.output)
                self.assertTrue((output / "session.json").is_file())
                self.assertTrue((output / "playlist.m3u8").is_file())
                self.assertIn("local file paths", result.output)

    def test_export_command_reports_data_and_filesystem_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}):
                for error in (ValueError("bad queue data"), OSError("disk full")):
                    with self.subTest(error=type(error).__name__), patch(
                        "tonepath.cli.export_history_bundle",
                        side_effect=error,
                    ):
                        result = CliRunner().invoke(
                            app,
                            ["history", "export", "1", "--output", str(Path(tmp) / "bundle")],
                        )

                    self.assertEqual(result.exit_code, 2, result.output)
                    self.assertIn(str(error), result.output)
                    self.assertNotIn("Traceback", result.output)


if __name__ == "__main__":
    unittest.main()
