"""History opt-out across playback, feedback and replay."""

import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from typer.testing import CliRunner

from tonepath import config
from tonepath.cli import app
from tonepath.db import TonepathStore
from tonepath.history import create_replay_session, prepare_replay
from tonepath.memory import add_memory_log, read_memory_logs
from tonepath.models import TrackFeatures
from tonepath.playback import MpvAdapter
from tonepath.playback_controller import PlaybackController
from tonepath.session import SessionRunner
from tests.test_reactions import add_track


class HistoryPolicyTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": tmp}))
        self.settings = replace(config.default_config(), music_dirs=(tmp,))
        config.write_config(self.settings)
        self.store = TonepathStore()
        self.addCleanup(self.store.close)
        for i in range(8):
            track_id = add_track(self.store, tmp, f"song-{i}.mp3")
            self.store.upsert_features(TrackFeatures(track_id, energy=.4, bpm=90, loudness=-16))
        self.original = SessionRunner(self.store, "original focus").session_id
        config.write_config(replace(self.settings, privacy=config.PrivacyConfig(store_play_history=False)))

    def test_ephemeral_queue_and_replay_keep_only_explicit_choices(self) -> None:
        runner = SessionRunner(self.store, "private focus")
        self.assertIsNone(runner.session_id)
        self.assertIsNone(self.store.current_session_id())
        current = runner.current().track.id
        runner.toggle_track_reaction("liked")
        runner.apply_feedback("skip")
        self.assertNotEqual(runner.current().track.id, current)
        runner.apply_feedback("no-vocals")
        self.assertTrue(runner.force_no_vocals)
        replay = prepare_replay(self.store, self.original)
        self.assertIsNone(create_replay_session(self.store, replay))
        add_memory_log("only my note")
        config.write_config(self.settings)
        reopened = TonepathStore()
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.get_track_reaction(current), "liked")
        self.assertEqual(read_memory_logs()[0]["body"], "only my note")
        self.assertEqual(reopened.profile_summary()["sessions"], 1)
        self.assertEqual(reopened.conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0], 0)
        self.assertIsNone(reopened.current_session_id())
        self.assertIsNotNone(SessionRunner(reopened, "new focus").session_id)

    def test_history_toggle_does_not_backfill_an_active_queue(self) -> None:
        private = config.load_config()
        config.write_config(self.settings)
        runner = SessionRunner(self.store, "focus")
        session_id = runner.session_id
        snapshot = self.store.session_queue_items(session_id)
        config.write_config(private)
        runner.apply_feedback("skip")
        config.write_config(self.settings)
        runner.apply_feedback("too-loud")
        self.assertEqual(self.store.session_queue_items(session_id), snapshot)
        self.assertFalse(self.store.session_feedback_rows(session_id))

    def test_cli_playback_and_reactions_without_history(self) -> None:
        cli = CliRunner()
        with (
            patch.object(MpvAdapter, "start", return_value=Mock(pid=1234)),
            patch.object(MpvAdapter, "wait_for_ipc"),
            patch("tonepath.playback.os.kill", side_effect=ProcessLookupError),
        ):
            for args in (["start", "private focus"], ["history", "replay", str(self.original)]):
                result = cli.invoke(app, [*args, "--background"])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertNotIn("None", result.output)
        self.assertIsNone(self.store.get_app_state("current_play_id"))
        track = self.store.list_tracks()[1]
        with patch.object(MpvAdapter, "send_command", return_value=str(track.path)):
            for args in (["explain", "current"], ["feedback", "skip"]):
                result = cli.invoke(app, args)
                self.assertEqual(result.exit_code, 1, result.output)
                self.assertIn("History is off", result.output)
            result = cli.invoke(app, ["feedback", "dislike"])
            self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(self.store.get_track_reaction(track.id), "disliked")
        self.assertNotIn("Recorded feedback", cli.invoke(app, ["feedback", "skip"]).output)
        PlaybackController(self.store).clear()
        self.assertEqual(self.store.profile_summary()["sessions"], 1)
        self.assertEqual(self.store.conn.execute("SELECT COUNT(*) FROM plays").fetchone()[0], 0)
        self.assertFalse(self.store.conn.execute("SELECT * FROM feedback").fetchall())
