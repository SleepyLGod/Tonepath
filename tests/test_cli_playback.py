import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from tonepath.cli import app
from tonepath.db import TonepathStore
from tonepath.models import Track, TrackFeatures
from tonepath.planner import plan_session
from tonepath.playback import MpvAdapter
from tonepath.playback_controller import CURRENT_MPV_IPC_PATH_KEY, CURRENT_MPV_PID_KEY, CURRENT_PLAY_ID_KEY
from tonepath.scanner import fingerprint
from tonepath.session import SessionRunner
from tests.test_reactions import add_track


class FakeProcess:
    pid = 4321


class CurrentPlaybackTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True))
        self.cli = CliRunner()
        self.store = TonepathStore()
        self.addCleanup(self.store.close)
        for name in ("first", "second", "third"):
            track_id = add_track(self.store, tmp, f"{name}.mp3", title=name)
            self.store.upsert_features(TrackFeatures(track_id, energy=.4, bpm=90, loudness=-16))
        runner = SessionRunner(self.store, "sleep", limit_per_phase=1)
        self.first, self.second = runner.queue[:2]
        self.session = runner.session_id
        self.play = self.store.start_play(self.session, self.first.track.id)
        self.store.set_app_state(CURRENT_PLAY_ID_KEY, str(self.play))
        self.store.set_app_state(CURRENT_MPV_IPC_PATH_KEY, str(Path(tmp) / "player.sock"))
        self.mpv = self.enterContext(
            patch.object(MpvAdapter, "send_command", return_value=str(self.second.track.path))
        )

    def test_playlist_advance_uses_live_track_and_the_playing_session_not_latest_request(self) -> None:
        latest = SessionRunner(self.store, "energize").session_id
        self.store.set_track_reaction(self.second.track.id, "disliked")
        self.assertIn(f"Current session: {self.session}", self.cli.invoke(app, ["current"]).output)
        with patch("tonepath.cli.select_path", side_effect=AssertionError("must not reselect")):
            result = self.cli.invoke(app, ["explain", "current"])
        self.assertEqual(result.exit_code, 0, result.exception)
        self.assertIn(self.second.track.title, result.output)
        self.assertIn(self.second.phase.label, result.output)
        self.assertIn(self.second.reasons[0], result.output)
        kinds = ["skip", "too-loud", "too-slow", "no-vocals"]
        for kind in kinds:
            result = self.cli.invoke(app, ["feedback", kind])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn(self.second.track.title, result.output)
            self.assertIn("Playback and queue unchanged", result.output)
        self.assertEqual(self.store.session_feedback_rows(latest), [])
        events = self.store.session_feedback_rows(self.session)
        self.assertEqual(
            [(row["type"], row["track_id"]) for row in events],
            [(kind, self.second.track.id) for kind in kinds],
        )
        self.assertEqual(self.store.profile_summary()["plays"], 1)
        self.assertTrue(all(call.args[1] == ["get_property", "path"] for call in self.mpv.call_args_list))

    def test_stale_player_never_falls_back_to_the_first_song(self) -> None:
        self.mpv.side_effect = RuntimeError("mpv exited")
        for args in (["explain", "current"], ["feedback", "skip"], ["feedback", "like"]):
            result = self.cli.invoke(app, args)
            self.assertNotEqual(result.exit_code, 0)
            self.assertIn("No active", result.output)
        self.assertEqual(self.store.profile_summary()["feedback"], 0)
        self.assertIsNone(self.store.get_track_reaction(self.first.track.id))

    def test_live_reaction_cannot_follow_replaced_path_to_another_recording(self) -> None:
        self.store.upsert_track(replace(self.second.track, file_hash="replacement"))
        result = self.cli.invoke(app, ["feedback", "like"])
        self.assertEqual(result.exit_code, 2)
        self.assertIn("no longer matches", result.output)
        self.assertIsNone(self.store.get_track_reaction(self.second.track.id))

    def test_live_reaction_cannot_follow_a_replaced_preview(self) -> None:
        track = self.second.track
        play = self.store.start_play(None, track.id)
        self.store.set_app_state(CURRENT_PLAY_ID_KEY, str(play))
        track.path.write_bytes(b"new recording")
        result = self.cli.invoke(app, ["feedback", "like"])
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIsNone(self.store.get_track_reaction(track.id))

        self.store.upsert_track(replace(track, file_hash=fingerprint(track.path)))
        self.store.set_track_reaction(track.id, "disliked")
        result = self.cli.invoke(app, ["feedback", "clear"])
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertEqual(self.store.get_track_reaction(track.id), "disliked")
        explicit = self.cli.invoke(app, ["feedback", "clear", str(track.id)])
        self.assertEqual(explicit.exit_code, 0, explicit.output)

    def test_preview_ended_play_and_missing_snapshot_cannot_borrow_an_explanation(self) -> None:
        preview = self.store.start_play(None, self.second.track.id)
        self.store.end_play(self.play)
        missing = self.store.save_session(plan_session("focus"))
        legacy = self.store.start_play(missing, self.second.track.id)
        for play in (preview, self.play, legacy):
            self.store.set_app_state(CURRENT_PLAY_ID_KEY, str(play))
            for args in (["explain", "current"], ["feedback", "too-loud"]):
                result = self.cli.invoke(app, args)
                self.assertEqual(result.exit_code, 1, result.output)
                self.assertIn("No saved selection", result.output)
        self.assertEqual(self.store.profile_summary()["feedback"], 0)
        self.assertEqual(self.cli.invoke(app, ["feedback", "like"]).exit_code, 0)
        self.assertEqual(self.store.get_track_reaction(self.second.track.id), "liked")

    def test_idle_player_cannot_record_or_explain_a_loaded_queue(self) -> None:
        self.store.delete_app_state(CURRENT_MPV_IPC_PATH_KEY)
        self.assertIn("Current session: none", self.cli.invoke(app, ["current"]).output)
        for args in (["explain", "current"], ["feedback", "skip"]):
            result = self.cli.invoke(app, args)
            self.assertEqual(result.exit_code, 1)
            self.assertIn("No active track", result.output)
        self.assertEqual(self.store.profile_summary()["feedback"], 0)

    def test_unrelated_live_file_is_not_assigned_to_the_saved_session(self) -> None:
        extra_id = add_track(self.store, str(self.store.path.parent), "extra.mp3")
        self.mpv.return_value = str(self.store.get_track(extra_id).path)
        for args in (["explain", "current"], ["feedback", "no-vocals"]):
            result = self.cli.invoke(app, args)
            self.assertEqual(result.exit_code, 1)
            self.assertIn("No saved selection", result.output)
        self.assertEqual(self.store.profile_summary()["feedback"], 0)


class CliPlaybackTest(unittest.TestCase):
    def test_offline_music_is_not_pending_or_played_and_returns_without_scanning(self) -> None:
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": str(tmp / "home")}, clear=True))
        music = tmp / "music"
        music.mkdir()
        store = TonepathStore()
        self.addCleanup(store.close)
        for name in ("first.mp3", "second.mp3"):
            track_id = add_track(store, str(music), name)
            store.upsert_features(TrackFeatures(track_id, energy=.4, bpm=90, loudness=-16))
        store.set_track_reaction(track_id, "liked")
        cli = CliRunner()
        second = music / "second.mp3"
        offline = second.rename(tmp / "second.mp3")
        status = cli.invoke(app, ["status"])
        self.assertIn("Partially ready", status.output)
        self.assertIn("1 ready, 1 unavailable", status.output)
        for command in ("listen", "start"):
            result = cli.invoke(app, [command, "focus", "--dry-run"])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("first.mp3", result.output)
            self.assertNotIn("second.mp3", result.output)

        drive = music.rename(tmp / "disconnected")
        with patch.object(MpvAdapter, "start") as start:
            for command in ("listen", "start"):
                result = cli.invoke(app, [command, "focus", "--background"])
                self.assertEqual(result.exit_code, 1, result.output)
                self.assertIn("Reconnect", result.output)
                self.assertNotIn("prepare", result.output)
            start.assert_not_called()
        self.assertEqual(store.profile_summary()["sessions"], 0)
        drive.rename(music)
        offline.rename(second)
        self.assertIn("second.mp3", cli.invoke(app, ["listen", "focus", "--dry-run"]).output)
        self.assertEqual(store.get_track_reaction(track_id), "liked")

    def test_file_disappearing_after_selection_is_not_saved_or_sent_to_mpv(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True))
        store = TonepathStore()
        self.addCleanup(store.close)
        for name in ("first.mp3", "second.mp3"):
            track_id = add_track(store, tmp, name)
            store.upsert_features(TrackFeatures(track_id, energy=.4, bpm=90, loudness=-16))
        queue = SessionRunner(store, "focus", save_history=False).queue
        queue[0].track.path.rename(Path(tmp) / "away")
        with patch("tonepath.cli.select_path", return_value=queue), patch.object(
            MpvAdapter, "start", return_value=FakeProcess()
        ) as start, patch.object(MpvAdapter, "wait_for_ipc"):
            result = CliRunner().invoke(app, ["start", "focus", "--background"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("File unavailable", result.output)
        self.assertEqual(start.call_args.args[0], [queue[1].track.path])
        rows = store.session_queue_items(store.current_session_id())
        self.assertEqual([row["track_id"] for row in rows], [queue[1].track.id])

    def test_start_does_not_launch_when_snapshot_fails(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": tmp}))
        self.add_track(tmp)
        store = TonepathStore()
        self.addCleanup(store.close)
        store.conn.execute("""
            CREATE TRIGGER reject_snapshot BEFORE INSERT ON session_queue_items
            BEGIN SELECT RAISE(ABORT, 'snapshot failed'); END
        """)
        with patch.object(MpvAdapter, "start") as start:
            result = CliRunner().invoke(app, ["start", "focus", "--background"])
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("snapshot failed", result.output)
        start.assert_not_called()
        self.assertIsNone(store.current_session_id())
        self.assertEqual(store.profile_summary()["sessions"], 0)

    def test_start_rejects_replacement_before_saving_or_launching(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": tmp}))
        self.add_track(tmp)
        (Path(tmp) / "song.mp3").write_bytes(b"replacement")
        with patch.object(MpvAdapter, "start") as start:
            result = CliRunner().invoke(app, ["start", "focus", "--background"])
        self.assertEqual(result.exit_code, 1, result.output)
        self.assertIn("Recording changed", result.output)
        start.assert_not_called()
        store = TonepathStore()
        self.addCleanup(store.close)
        self.assertIsNone(store.current_session_id())

    def test_denied_stop_keeps_control_and_blocks_replacement_until_retry(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        with patch.dict(os.environ, {"TONEPATH_HOME": tmp}):
            self.add_track(tmp)
            runner = CliRunner()
            with patch.object(MpvAdapter, "start", return_value=FakeProcess()), patch.object(MpvAdapter, "wait_for_ipc"):
                result = runner.invoke(app, ["start", "focus", "--background"])
            self.assertEqual(result.exit_code, 0, result.output)
            store = TonepathStore()
            self.addCleanup(store.close)
            ipc = Path(store.get_app_state(CURRENT_MPV_IPC_PATH_KEY))
            ipc.touch()
            play_id = store.get_app_state(CURRENT_PLAY_ID_KEY)
            session = store.current_session_id()
            track = store.list_tracks()[0]
            commands = (
                ["stop"],
                ["feedback", "play", str(track.id)],
                ["start", "focus"],
                ["history", "replay", str(session)],
            )
            with (
                patch("tonepath.playback.os.kill", side_effect=PermissionError),
                patch.object(MpvAdapter, "start") as start,
            ):
                for args in commands:
                    with self.subTest(args=args):
                        result = runner.invoke(app, args)
                        self.assertEqual(result.exit_code, 1, result.output)
                        self.assertIn("Permission denied", result.output)
                        self.assertNotIn("stale PID", result.output)
                        self.assertEqual(store.get_app_state(CURRENT_MPV_PID_KEY), "4321")
                        self.assertEqual(store.get_app_state(CURRENT_MPV_IPC_PATH_KEY), str(ipc))
                        self.assertTrue(ipc.exists())
                        self.assertEqual(store.get_app_state(CURRENT_PLAY_ID_KEY), play_id)
                        self.assertEqual(store.current_session_id(), session)
                        self.assertIsNone(store.conn.execute("SELECT ended_at FROM plays").fetchone()[0])
                start.assert_not_called()
            with patch("tonepath.playback.os.kill") as signal:
                result = runner.invoke(app, ["start", "focus"])
                self.assertEqual(result.exit_code, 1, result.output)
                self.assertIn("already playing", result.output)
                signal.assert_called_once_with(4321, 0)
            with patch("tonepath.playback.os.kill", side_effect=[None, ProcessLookupError]):
                result = runner.invoke(app, ["stop"])
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertFalse(ipc.exists())
            self.assertIsNone(store.get_app_state(CURRENT_MPV_PID_KEY))
            self.assertIsNotNone(store.conn.execute("SELECT ended_at FROM plays").fetchone()[0])

    def test_stop_without_active_pid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                result = CliRunner().invoke(app, ["stop"])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertIn("No active Tonepath playback.", result.output)

    def test_start_dry_run_does_not_store_pid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tonepath_home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(tonepath_home)}):
                self.add_track(tmp)
                result = CliRunner().invoke(app, ["start", "from irritated to focus in 30 minutes", "--dry-run"])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertIn("Dry-run mpv command:", result.output)
                store = TonepathStore()
                self.assertIsNone(store.get_app_state(CURRENT_MPV_PID_KEY))
                self.assertIsNone(store.current_session_id())
                store.close()

    def test_start_background_stores_pid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tonepath_home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(tonepath_home)}):
                self.add_track(tmp)
                with patch.object(MpvAdapter, "start", return_value=FakeProcess()), patch.object(
                    MpvAdapter, "wait_for_ipc"
                ):
                    result = CliRunner().invoke(app, ["start", "from irritated to focus in 30 minutes", "--background"])
                self.assertEqual(result.exit_code, 0, result.output)
                store = TonepathStore()
                self.assertEqual(store.get_app_state(CURRENT_MPV_PID_KEY), "4321")
                session_id = store.current_session_id()
                self.assertIsNotNone(session_id)
                snapshot = store.session_queue_items(session_id)
                self.assertEqual(len(snapshot), 1)
                play = store.conn.execute(
                    "SELECT session_id, track_id FROM plays ORDER BY id DESC LIMIT 1"
                ).fetchone()
                self.assertEqual(play["session_id"], session_id)
                self.assertEqual(play["track_id"], snapshot[0]["track_id"])
                store.close()

    def test_stop_clears_stored_pid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                store.set_app_state(CURRENT_MPV_PID_KEY, "4321")
                store.close()
                with patch.object(MpvAdapter, "stop_pid", return_value=True):
                    result = CliRunner().invoke(app, ["stop"])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertIn("Stopped Tonepath playback PID 4321.", result.output)
                store = TonepathStore()
                self.assertIsNone(store.get_app_state(CURRENT_MPV_PID_KEY))
                store.close()

    def add_track(self, tmp: str) -> None:
        store = TonepathStore()
        path = Path(tmp) / "song.mp3"
        path.write_bytes(b"not real audio")
        track_id = store.upsert_track(
            Track(
                id=None,
                path=path,
                file_hash=fingerprint(path),
                mtime=1.0,
                title="song",
                artist="artist",
                album=None,
                genre=None,
                duration=None,
                format="mp3",
            )
        )
        store.upsert_features(TrackFeatures(track_id, energy=.4, bpm=90, loudness=-16))
        store.close()


if __name__ == "__main__":
    unittest.main()
