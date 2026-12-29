"""Section evidence must stay independent of whole-track recommendation inputs."""

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from tonepath.analysis import analyze_library
from tonepath.cli import app
from tonepath.db import TonepathStore
from tonepath.models import TrackFeatures
from tonepath.scanner import read_track
from tonepath.sections import extract_loudness_sections, loudness_summary, voice_summary


class SectionTest(unittest.TestCase):
    def test_sustained_middle_not_instantaneous_peak(self) -> None:
        # A 60 s track: 3 s windows at 0.1 s intervals, from t=0 through t=57.
        levels = [-24.0] * 571
        levels[:121] = [-32.0] * 121
        levels[150] = -1.0
        levels[300:421] = [-10.0] * 121
        levels[-121:] = [-40.0] * 121
        self.assertEqual(loudness_summary(levels), {
            "opening_lufs": -32, "body_lufs": -24, "ending_lufs": -40,
            "strongest_lufs": -10, "strongest_start_sec": 24, "previous_lufs": -24,
        })

    def test_previous_window_ends_where_the_strongest_window_starts(self) -> None:
        # A smooth rise gives a unique maximum at 45s. The preceding window
        # covers 30-45s, not the opening or the last 15s of the track.
        levels = [-60 + i / 10 for i in range(571)] + [-60.0] * 150
        summary = loudness_summary(levels)
        self.assertEqual(summary["strongest_start_sec"], 45)
        self.assertEqual(summary["previous_lufs"], -24)

    def test_short_tracks_do_not_invent_a_middle_window(self) -> None:
        with self.assertRaises(RuntimeError):
            loudness_summary([-20.0] * 270)
        self.assertEqual(loudness_summary([-20.0] * 271), {"opening_lufs": -20, "ending_lufs": -20})
        self.assertNotIn("strongest_lufs", loudness_summary([-20.0] * 420))
        self.assertEqual(loudness_summary([-20.0] * 421)["strongest_start_sec"], 15)

    def test_voice_needs_ten_consecutive_predictions(self) -> None:
        self.assertIsNone(voice_summary([0.5] * 9))
        self.assertEqual(voice_summary([1.0, 0.0] + [0.7] * 10),
                         {"sustained_vocalness": 0.7, "start_sec": 3.0})
        self.assertIsNone(voice_summary([float("nan")] * 10))

    def test_ffmpeg_preserves_silent_time_and_rejects_incomplete_decode(self) -> None:
        readings = ["-120.7"] * 29 + ["-30.0"] * 150 + ["-12.0"] * 121 + ["-40.0"] * 90 + ["nan"] * 60
        with patch("tonepath.sections.subprocess.run") as run:
            run.return_value.stderr = "".join(
                f"t: {i / 10} TARGET:-23 LUFS M: -20.0 S: {v} I: -15.4 LUFS\n" for i, v in enumerate(readings)
            )
            summary = extract_loudness_sections(Path("test.flac"), 45.0)
            self.assertEqual(summary["ending_lufs"], -40)
            self.assertEqual(summary["strongest_lufs"], -12)
            self.assertEqual(summary["integrated_lufs"], -15.4)
            with self.assertRaisesRegex(RuntimeError, "duration"):
                extract_loudness_sections(Path("test.flac"), 90.0)
            run.return_value.stderr = "Not an audio stream"
            with self.assertRaisesRegex(RuntimeError, "no EBU"):
                extract_loudness_sections(Path("test.flac"), None)

    def test_tag_pass_reuses_predictions_without_persisting_the_series(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "track.mp3"
            path.write_bytes(b"fixture")
            store = TonepathStore(Path(tmp) / "test.db")
            self.addCleanup(store.close)
            tid = store.upsert_track(read_track(path))
            payload = {"voice_scores": [0.0] * 10 + [0.8] * 10, "tags": [["voice", 0.4]], "vocalness": 0.4}
            with patch("tonepath.analysis.ensure_essentia_tf_runtime"), patch(
                "tonepath.analysis.run_essentia_tf_tags", return_value=payload
            ) as tags, patch("tonepath.analysis.run_essentia_tf_voice") as voice:
                self.assertEqual(analyze_library(store, "tags", "essentia-tf"), (1, 0))
                self.assertEqual(analyze_library(store, "sections", "essentia-tf", changed_only=True), (0, 1))
                tags.assert_called_once()
                voice.assert_not_called()
            self.assertEqual(store.get_features(tid).vocalness, 0.4)
            rows = {r.field: r.value for r in store.list_enrichment(tid)}
            self.assertEqual(float(rows["tag:voice"]), 0.4)
            self.assertEqual(json.loads(rows["sections:voice"]), {"sustained_vocalness": 0.8, "start_sec": 14.9})

    def test_sections_are_independent_and_reusable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}):
            path = Path(tmp) / "music.mp3"
            path.write_bytes(b"original")
            store = TonepathStore()
            self.addCleanup(store.close)
            track = replace(read_track(path), audio_hash="recording")
            tid = store.upsert_track(track)
            original = TrackFeatures(tid, energy=0.6, vocalness=0.2)
            store.upsert_features(original)
            args = ["analyze", "--features", "sections", "--only-missing"]
            with patch("tonepath.analysis.shutil.which", return_value="ffmpeg"), patch(
                "tonepath.analysis.extract_loudness_sections", return_value={"opening_lufs": -30, "ending_lufs": -40}
            ) as extract:
                result = CliRunner().invoke(app, args)
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertIn("opening_lufs", result.output)
                self.assertEqual(analyze_library(store, "sections", changed_only=True), (0, 1))
                self.assertEqual(extract.call_count, 1)
                extract.side_effect = RuntimeError("decode failed")
                self.assertEqual(analyze_library(store, "sections", force=True), (0, 1))
            with patch("tonepath.analysis.ensure_essentia_tf_runtime"), patch(
                "tonepath.analysis.run_essentia_tf_voice", return_value=[0.8] * 12
            ) as predict:
                self.assertEqual(analyze_library(store, "sections", "essentia-tf", only_missing=True), (1, 0))
                self.assertEqual(analyze_library(store, "sections", "essentia-tf", only_missing=True), (0, 1))
                predict.assert_called_once()
            self.assertEqual(store.get_features(tid), original)
            rows = {record.field: json.loads(record.value) for record in store.list_enrichment(tid)}
            self.assertEqual(rows["sections:loudness"]["opening_lufs"], -30)
            self.assertEqual(rows["sections:voice"]["sustained_vocalness"], 0.8)
            edited = replace(track, file_hash="edited tags")
            store.upsert_track(edited)
            moved = replace(edited, path=path.with_name("renamed.mp3"))
            self.assertEqual(store.upsert_track(moved, moved_from=replace(edited, id=tid)), tid)
            self.assertEqual(len(store.list_enrichment(tid)), 2)
            store.upsert_track(replace(moved, audio_hash="replacement", file_hash="new"))
            self.assertEqual(store.list_enrichment(tid), [])
