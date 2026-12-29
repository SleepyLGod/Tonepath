"""Local listening reviews are facts about a recording, never preferences."""

import json
import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from tonepath.cli import app
from tonepath.db import TonepathStore
from tonepath.models import TrackFeatures
from tonepath.scanner import read_track
from tonepath.sections import section_record


class VocalReviewTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.labels = self.root / "reviews" / "vocals.jsonl"
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": tmp.name}))
        self.store = TonepathStore()
        self.addCleanup(self.store.close)
        self.args = ["eval", "review", "vocals"]
        self.runner = CliRunner()
        self.enterContext(patch("tonepath.playback.MpvAdapter.available", return_value=True))
        self.player = self.enterContext(patch("tonepath.playback.subprocess.Popen"))
        self.player.return_value.poll.return_value = None
        self.keys = self.enterContext(patch("typer.getchar"))

    def add(self, name: str, sample: int, whole: float = 0.4, peak: float = 0.65) -> int:
        path = self.root / f"{name}.wav"
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 1, 8000, 0, "NONE", "NONE"))
            audio.writeframes(bytes([sample]) * 8000 * 30)
        tid = self.store.upsert_track(read_track(path))
        self.store.upsert_features(TrackFeatures(tid, vocalness=whole))
        self.section(tid, peak)
        return tid

    def section(self, tid: int, peak: float, start: float = 3.0) -> None:
        self.store.upsert_enrichment(section_record(tid, "essentia-tf", {
            "start_sec": start, "sustained_vocalness": peak,
        }))

    def test_list_only_conflicts_once_and_reports_missing_evidence(self) -> None:
        self.add("first", 1)
        self.add("duplicate", 1)
        self.add("high", 2, whole=0.41)
        self.add("weak", 3, peak=0.649)
        self.section(self.add("invalid", 4), 0.9, start=-1)
        self.add("offline", 5)
        (self.root / "offline.wav").rename(self.root / "away.wav")
        result = self.runner.invoke(app, [*self.args, "--list"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("1 pending", result.output)
        self.assertIn("0:03", result.output)
        self.assertIn("--features sections", result.output)
        self.assertNotIn("offline", result.output)
        self.player.assert_not_called()
        self.assertFalse(self.labels.parent.exists())

    def test_review_replay_resume_and_correct_without_db_writes(self) -> None:
        tid = self.add("recording", 1)
        db = self.store.path.read_bytes()
        self.keys.side_effect = list("r3")
        result = self.runner.invoke(app, self.args)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(self.player.call_count, 2)
        command = self.player.call_args.args[0]
        self.assertIn("--start=3", command)
        self.assertIn("--length=16.38", command)
        self.assertEqual(command[-1], str(self.root / "recording.wav"))
        self.assertEqual(json.loads(self.labels.read_text())["label"], "instrumental")
        self.assertNotIn(str(self.root), self.labels.read_text())
        self.assertEqual(self.labels.stat().st_mode & 0o077, 0)
        self.assertIn("0 pending", self.runner.invoke(app, self.args).output)
        self.assertEqual(self.player.call_count, 2)
        self.keys.side_effect = ["2"]
        result = self.runner.invoke(app, [*self.args, "--track", str(tid)])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("Wordless", self.runner.invoke(app, [*self.args, "--list"]).output)
        self.assertEqual(self.store.path.read_bytes(), db)
        self.section(tid, 0.9, start=6)
        self.assertIn("1 pending", self.runner.invoke(app, [*self.args, "--list"]).output)
        self.add("recording", 2)
        self.assertIn("1 pending", self.runner.invoke(app, [*self.args, "--list"]).output)

    def test_skip_quit_and_interrupt_do_not_label_or_leave_a_player(self) -> None:
        self.add("one", 1)
        self.add("two", 2)
        self.keys.side_effect = ["s", "q"]
        self.assertEqual(self.runner.invoke(app, self.args).exit_code, 0)
        self.keys.side_effect = KeyboardInterrupt
        self.assertNotEqual(self.runner.invoke(app, self.args).exit_code, 0)
        self.assertEqual(self.player.return_value.terminate.call_count, 3)
        self.assertFalse(self.labels.exists())

    def test_playback_failure_or_active_music_never_saves_a_guess(self) -> None:
        self.add("one", 1)
        self.keys.return_value = "1"
        self.player.return_value.poll.return_value = 2
        result = self.runner.invoke(app, self.args)
        self.assertNotEqual(result.exit_code, 0)
        self.assertIn("mpv", result.output)
        self.store.set_app_state("current_mpv_pid", str(os.getpid()))
        result = self.runner.invoke(app, self.args)
        self.assertIn("tonepath stop", result.output)
        self.assertEqual(self.player.call_count, 1)
        self.assertFalse(self.labels.exists())

    def test_missing_player_and_bad_label_file_do_not_overwrite_answers(self) -> None:
        self.add("one", 1)
        with patch("tonepath.playback.MpvAdapter.available", return_value=False):
            result = self.runner.invoke(app, self.args)
            self.assertEqual(result.exit_code, 1)
            self.assertIn("mpv is not installed", result.output)
        self.labels.parent.mkdir()
        self.labels.write_text('{"partial":')
        result = self.runner.invoke(app, self.args)
        self.assertEqual(result.exit_code, 1)
        self.assertIn("Invalid review", result.output)
        self.assertEqual(self.labels.read_text(), '{"partial":')
        self.player.assert_not_called()
