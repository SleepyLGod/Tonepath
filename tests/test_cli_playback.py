import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from tonepath.cli import app
from tonepath.db import TonepathStore
from tonepath.models import Track
from tonepath.playback import MpvAdapter
from tonepath.playback_controller import CURRENT_MPV_IPC_PATH_KEY, CURRENT_MPV_PID_KEY, CURRENT_PLAY_ID_KEY


class FakeProcess:
    pid = 4321


class CliPlaybackTest(unittest.TestCase):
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
        store.upsert_track(
            Track(
                id=None,
                path=path,
                file_hash="hash",
                mtime=1.0,
                title="song",
                artist="artist",
                album=None,
                genre=None,
                duration=None,
                format="mp3",
            )
        )
        store.close()


if __name__ == "__main__":
    unittest.main()
