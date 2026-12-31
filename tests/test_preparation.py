import os
import shutil
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from tonepath import config
from tonepath.db import TonepathStore
from tonepath.display import METADATA_ARTIST_FIELD, METADATA_TITLE_FIELD
from tonepath.models import ESSENTIA_VOICE_FEATURE_SOURCE, EnrichmentRecord, TrackFeatures
from tonepath.preparation import PreparationOptions, ScanSummary, resolve_prepare_mode, run_preparation, scan_library
from tonepath.readiness import prepared_ids
from tests.test_analysis import write_wave


class ScanMoveTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.store = self.enterContext(closing(TonepathStore(self.root / "test.db")))
        self.a, self.b = self.root / "a", self.root / "b"
        self.a.mkdir()
        self.b.mkdir()
        self.old = self.a / "old.wav"
        self.new = self.b / "new.wav"
        write_wave(self.old, amplitude=9000)
        scan_library(self.store, (self.a,))
        self.track_id = self.store.track_id_for_path(str(self.old))
        self.store.set_track_reaction(self.track_id, "liked")

    def test_unreadable_subdirectory_preserves_index_until_complete_scan(self) -> None:
        self.store.upsert_metadata_override(self.track_id, METADATA_TITLE_FIELD, "My title")
        self.store.upsert_features(TrackFeatures(self.track_id, energy=0.4))
        write_wave(self.new, amplitude=100)
        self.a.chmod(0)
        try:
            if os.access(self.a, os.R_OK):
                self.skipTest("This account can read directories without permission bits.")
            with self.assertRaisesRegex(RuntimeError, "Scan incomplete"):
                scan_library(self.store, (self.root,))
        finally:
            self.a.chmod(0o700)
        self.assertIsNone(self.store.track_id_for_path(str(self.new)))
        self.assertEqual(self.store.get_track_reaction(self.track_id), "liked")
        self.assertEqual(self.store.get_track(self.track_id, effective_metadata=True).title, "My title")
        self.assertEqual(self.store.get_features(self.track_id).energy, 0.4)
        self.assertEqual(scan_library(self.store, (self.root,)).pruned, 0)

        self.old.rename(self.root / "outside.wav")
        self.assertEqual(scan_library(self.store, (self.a, self.b)).pruned, 1)
        self.assertIsNone(self.store.get_track(self.track_id))
        self.assertEqual(self.store.list_track_reactions(), [])

    def test_offline_indexed_root_does_not_split_a_move_across_scans(self) -> None:
        self.old.rename(self.new)
        offline = self.a.rename(self.root / "offline")
        with self.assertRaisesRegex(RuntimeError, "Scan incomplete"):
            scan_library(self.store, (self.b, self.a))
        self.assertIsNone(self.store.track_id_for_path(str(self.new)))
        offline.rename(self.a)
        scan_library(self.store, (self.b, self.a))
        self.assertEqual(self.store.get_track(self.track_id).path, self.new)
        self.assertEqual(self.store.get_track_reaction(self.track_id), "liked")

    def test_replacement_clears_manual_metadata_only_when_scan_commits(self) -> None:
        self.store.upsert_metadata_override(self.track_id, METADATA_TITLE_FIELD, "My title")
        self.store.upsert_metadata_override(self.track_id, METADATA_ARTIST_FIELD, "My artist")
        write_wave(self.old, amplitude=100)

        with patch.object(self.store, "_write_track", side_effect=RuntimeError("write failed")):
            with self.assertRaisesRegex(RuntimeError, "write failed"):
                scan_library(self.store, (self.a,))
        original = self.store.get_track(self.track_id, effective_metadata=True)
        self.assertEqual((original.title, original.artist), ("My title", "My artist"))

        scan_library(self.store, (self.a,))
        replacement = self.store.get_track(self.track_id, effective_metadata=True)
        self.assertNotEqual(replacement.audio_hash, original.audio_hash)
        self.assertEqual((replacement.title, replacement.artist), ("old", None))
        self.assertEqual(self.store.metadata_overrides(self.track_id), {})

    def test_move_between_roots_in_either_order_and_retag(self) -> None:
        from mutagen.id3 import TIT2
        from mutagen.wave import WAVE

        self.store.upsert_metadata_override(self.track_id, METADATA_TITLE_FIELD, "My title")
        self.old.rename(self.new)
        audio = WAVE(self.new)
        audio.add_tags()
        audio.tags.add(TIT2(encoding=3, text="Corrected"))
        audio.save()
        self.assertEqual(scan_library(self.store, (self.a, self.b)).pruned, 0)
        self.assertEqual(self.store.get_track(self.track_id).path, self.new)
        self.assertEqual(self.store.get_track_reaction(self.track_id), "liked")

        self.new.rename(self.old)
        self.assertEqual(scan_library(self.store, (self.a, self.b)).pruned, 0)
        self.assertEqual(self.store.get_track(self.track_id).path, self.old)
        self.assertEqual(self.store.get_track_reaction(self.track_id), "liked")
        self.assertEqual(self.store.get_track(self.track_id, effective_metadata=True).title, "My title")
        self.assertEqual(len(self.store.list_tracks()), 1)

    def test_failed_metadata_write_rolls_back_the_move(self) -> None:
        self.old.rename(self.new)
        with patch.object(self.store, "_write_track", side_effect=RuntimeError("write failed")):
            with self.assertRaisesRegex(RuntimeError, "write failed"):
                scan_library(self.store, (self.a, self.b))
        self.assertEqual(self.store.get_track(self.track_id).path, self.old)
        self.assertEqual(self.store.get_track_reaction(self.track_id), "liked")

    def test_hard_link_keeps_both_paths(self) -> None:
        self.new.hardlink_to(self.old)
        scan_library(self.store, (self.a, self.b))
        self.assertEqual(self.store.get_track(self.track_id).path, self.old)
        self.assertEqual(len(self.store.list_tracks()), 2)

    def test_case_only_rename_preserves_identity(self) -> None:
        target = self.old.rename(self.a / "OLD.wav")
        scan_library(self.store, (self.a,))
        self.assertEqual(self.store.get_track(self.track_id).path, target)
        self.assertEqual(self.store.get_track_reaction(self.track_id), "liked")

    def test_move_with_overlapping_scan_roots_has_one_destination(self) -> None:
        self.old.rename(self.new)
        summary = scan_library(self.store, (self.root, self.b))
        self.assertEqual((summary.total, summary.pruned), (1, 0))
        self.assertEqual(self.store.get_track(self.track_id).path, self.new)

    def test_source_replaced_at_same_time_does_not_transfer_reaction(self) -> None:
        self.old.rename(self.new)
        write_wave(self.old, amplitude=100)
        scan_library(self.store, (self.a, self.b))
        self.assertEqual(len(self.store.list_tracks()), 2)
        self.assertEqual(self.store.list_track_reactions(), [])

    def test_copy_is_independent_and_keeps_original_preference(self) -> None:
        shutil.copy2(self.old, self.new)
        scan_library(self.store, (self.a, self.b))
        self.assertEqual(self.store.track_id_for_path(str(self.old)), self.track_id)
        self.assertEqual(self.store.get_track_reaction(self.track_id), "liked")
        copy_id = self.store.track_id_for_path(str(self.new))
        self.assertIsNotNone(copy_id)
        self.assertNotEqual(copy_id, self.track_id)
        self.assertIsNone(self.store.get_track_reaction(copy_id))

    def test_ambiguous_destinations_do_not_inherit_reaction(self) -> None:
        self.old.rename(self.new)
        shutil.copy2(self.new, self.a / "another.wav")
        self.assertEqual(scan_library(self.store, (self.a, self.b)).pruned, 1)
        self.assertEqual(self.store.list_track_reactions(), [])

    def test_ambiguous_sources_do_not_transfer_either_reaction(self) -> None:
        duplicate = self.a / "duplicate.wav"
        shutil.copy2(self.old, duplicate)
        scan_library(self.store, (self.a,))
        self.store.set_track_reaction(self.store.track_id_for_path(str(duplicate)), "disliked")
        duplicate.rename(self.root / "outside.wav")
        self.old.rename(self.new)
        self.assertEqual(scan_library(self.store, (self.a, self.b)).pruned, 2)
        self.assertEqual(self.store.list_track_reactions(), [])

    def test_unscanned_source_is_untouched(self) -> None:
        self.old.rename(self.new)
        scan_library(self.store, (self.b,))
        self.assertEqual(self.store.get_track(self.track_id).path, self.old)
        self.assertEqual(len(self.store.list_tracks()), 2)

    def test_no_audio_fingerprint_does_not_use_sampled_file_hash(self) -> None:
        self.store.conn.execute("UPDATE tracks SET audio_hash = NULL")
        self.store.conn.commit()
        self.old.rename(self.new)
        self.assertEqual(scan_library(self.store, (self.a, self.b)).pruned, 1)
        self.assertEqual(self.store.list_track_reactions(), [])


class PreparationServiceTest(unittest.TestCase):
    def test_prepare_repairs_incomplete_tag_evidence_without_reprocessing_ready_tracks(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": str(root / "home")}))
        music = root / "music"
        music.mkdir()
        for name in ("missing-tags", "missing-voice", "complete"):
            (music / f"{name}.mp3").write_bytes(b"audio")
        with closing(TonepathStore()) as store:
            scan_library(store, (music,))
            for track in store.list_tracks():
                store.upsert_features(TrackFeatures(
                    track.id, bpm=100, loudness=-15, energy=0.5, feature_source=ESSENTIA_VOICE_FEATURE_SOURCE,
                    vocalness=None if track.title == "missing-voice" else 0.0,
                ))
                if track.title != "missing-tags":
                    store.upsert_enrichment(EnrichmentRecord(track.id, "tag:voice", "0", "features", "model", "high"))
            self.assertEqual(len(prepared_ids(store, store.list_tracks(), require_tags=True)), 1)
            self.assertEqual(len(prepared_ids(store, store.list_tracks(), require_tags=False)), 3)

        with patch("tonepath.preparation.model_runtime_status", return_value=SimpleNamespace(ready=True, affect_ready=False)), patch(
            "tonepath.analysis.ensure_essentia_tf_runtime"
        ), patch("tonepath.analysis.run_essentia_tf_tags", return_value={"vocalness": 0.0, "tags": [["voice", 0.0]]}) as tags:
            options = PreparationOptions(paths=(music,))
            self.assertEqual(run_preparation(options).status.tagged_mir, 3)
            self.assertEqual(run_preparation(options).status.tagged_mir, 3)
            self.assertCountEqual([call.args[0].stem for call in tags.call_args_list], ["missing-tags", "missing-voice"])
        with closing(TonepathStore()) as store:
            self.assertEqual(len(prepared_ids(store, store.list_tracks(), require_tags=True)), 3)

    def test_prepare_skips_retired_directory_even_when_it_needs_analysis(self) -> None:
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": str(tmp / "home")}))
        music = tmp / "Music"
        old = tmp / "Music-old"
        for root in (music, old):
            root.mkdir()
            (root / "song.mp3").write_bytes(b"audio")
        config.write_config(config.preset_config("private", music_dir=music))
        with closing(TonepathStore()) as store:
            scan_library(store, (old,))
            old_id = store.list_tracks()[0].id
            store.upsert_enrichment(EnrichmentRecord(old_id, "tag:voice", "0.9", "features", "model", "high"))
        with patch("tonepath.analysis.import_essentia_standard"), patch(
            "tonepath.preparation.model_runtime_status", return_value=SimpleNamespace(ready=False)
        ), patch("tonepath.analysis.extract_mir_with_essentia", return_value={"bpm": 90, "loudness": -20}) as extract:
            status = run_preparation(PreparationOptions(paths=(music,), mode="fast", limit=1)).status
        extract.assert_called_once_with((music / "song.mp3").resolve())
        self.assertEqual((status.tracks, status.mir, status.features, status.tags), (1, 1, 1, 0))
        self.assertEqual(status.tracks_outside_music_dirs, 1)
        self.assertEqual(status.missing_analysis_tracks, ())
        with closing(TonepathStore()) as store:
            self.assertIsNone(store.get_features(old_id))
            self.assertEqual(len(store.list_tracks()), 2)

    def test_prepare_reanalyzes_only_replaced_content_even_with_identical_size_and_mtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}):
            root = Path(tmp) / "music"
            root.mkdir()
            changed = root / "changed.mp3"
            stable = root / "stable.mp3"
            changed.write_bytes(b"old")
            stable.write_bytes(b"same")
            options = PreparationOptions(paths=(root,), mode="fast")
            with patch("tonepath.analysis.import_essentia_standard"), patch(
                "tonepath.preparation.model_runtime_status", return_value=SimpleNamespace(ready=False)
            ), patch("tonepath.analysis.extract_mir_with_essentia") as extract:
                extract.return_value = {"bpm": 120, "loudness": -15, "key": "C"}
                run_preparation(options)
                extract.reset_mock()
                before = changed.stat()
                changed.write_bytes(b"new")
                os.utime(changed, ns=(before.st_atime_ns, before.st_mtime_ns))
                os.utime(stable, (1, 1))
                extract.return_value = {"bpm": 80, "loudness": -30}
                run_preparation(options)
                run_preparation(options)
                extract.assert_called_once_with(changed.resolve())
            with closing(TonepathStore()) as store:
                tracks = {track.title: track.id for track in store.list_tracks()}
                self.assertEqual(store.get_features(tracks["changed"]).loudness, -30)
                self.assertEqual(store.list_enrichment(tracks["changed"]), [])
                self.assertEqual(store.get_features(tracks["stable"]).loudness, -15)
                self.assertEqual(store.list_enrichment(tracks["stable"])[0].value, "C")

    def test_file_change_without_audio_fingerprints_keeps_manual_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, closing(TonepathStore(Path(tmp) / "test.db")) as store:
            root = Path(tmp)
            path = root / "song.mp3"
            path.write_bytes(b"old recording")
            scan_library(store, (root,))
            track_id = store.list_tracks()[0].id
            store.upsert_features(TrackFeatures(track_id, vocalness=0.8, valence_estimate=0.2))
            store.upsert_enrichment(EnrichmentRecord(track_id, "tag:voice", "0.8", "features", "model", "high"))
            store.upsert_enrichment(EnrichmentRecord(track_id, "genre", "rock", "local", "local-metadata", "medium"))
            store.upsert_metadata_override(track_id, METADATA_TITLE_FIELD, "My title")
            store.set_track_reaction(track_id, "liked")
            path.write_bytes(b"new recording")
            scan_library(store, (root,))
            self.assertIsNone(store.get_features(track_id))
            self.assertEqual([item.field for item in store.list_enrichment(track_id)], [METADATA_TITLE_FIELD])
            self.assertEqual(store.get_track(track_id, effective_metadata=True).title, "My title")
            self.assertIsNone(store.get_track_reaction(track_id))

    def test_resolve_prepare_mode_rejects_conflicting_flags(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be used together"):
            resolve_prepare_mode("balanced", fast=True, full=True)

    def test_balanced_prepare_runs_scan_mir_tags_and_affect(self) -> None:
        store = MagicMock()
        events: list[str] = []
        with patch("tonepath.preparation.TonepathStore", return_value=store), patch(
            "tonepath.preparation.scan_library",
            return_value=ScanSummary(total=2, scanned_dirs=1, skipped=0, pruned=0),
        ), patch(
            "tonepath.preparation.analyze_library",
            side_effect=[(2, 0), (2, 0), (2, 0)],
        ) as analyze, patch(
            "tonepath.preparation.model_runtime_status",
            return_value=SimpleNamespace(ready=True, affect_ready=True),
        ), patch(
            "tonepath.preparation.library_status",
            return_value=SimpleNamespace(tracks=2),
        ):
            result = run_preparation(
                PreparationOptions(paths=(Path("/music"),), mode="balanced", limit=5),
                on_event=lambda event: events.append(event.message),
            )

        self.assertEqual(analyze.call_count, 3)
        self.assertEqual(analyze.call_args_list[0].kwargs["features"], "mir")
        self.assertEqual(analyze.call_args_list[1].kwargs["features"], "tags")
        self.assertEqual(analyze.call_args_list[2].kwargs["features"], "affect")
        self.assertTrue(result.runtime_ready)
        self.assertIn("Prepare: scan", events)
        self.assertIn("Scanned 2 track(s) from 1 directory.", events)
        store.close.assert_called_once()

    def test_missing_models_still_runs_base_mir_without_download(self) -> None:
        store = MagicMock()
        with patch("tonepath.preparation.TonepathStore", return_value=store), patch(
            "tonepath.preparation.scan_library",
            return_value=ScanSummary(total=1, scanned_dirs=1, skipped=0, pruned=0),
        ), patch(
            "tonepath.preparation.analyze_library",
            return_value=(1, 0),
        ) as analyze, patch(
            "tonepath.preparation.model_runtime_status",
            return_value=SimpleNamespace(ready=False, affect_ready=False),
        ), patch("tonepath.preparation.setup_essentia_tf_runtime") as setup, patch(
            "tonepath.preparation.library_status",
            return_value=SimpleNamespace(tracks=1),
        ):
            result = run_preparation(PreparationOptions(paths=(Path("/music"),), mode="balanced"))

        self.assertEqual(analyze.call_count, 1)
        self.assertEqual(analyze.call_args.kwargs["features"], "mir")
        setup.assert_not_called()
        self.assertFalse(result.runtime_ready)

    def test_model_setup_is_an_explicit_option(self) -> None:
        store = MagicMock()
        with patch("tonepath.preparation.TonepathStore", return_value=store), patch(
            "tonepath.preparation.scan_library",
            return_value=ScanSummary(total=1, scanned_dirs=1, skipped=0, pruned=0),
        ), patch(
            "tonepath.preparation.analyze_library",
            side_effect=[(1, 0), (1, 0), (1, 0)],
        ), patch(
            "tonepath.preparation.model_runtime_status",
            return_value=SimpleNamespace(ready=False, affect_ready=False),
        ), patch(
            "tonepath.preparation.setup_essentia_tf_runtime",
            return_value=SimpleNamespace(ready=True, affect_ready=True),
        ) as setup, patch(
            "tonepath.preparation.library_status",
            return_value=SimpleNamespace(tracks=1),
        ):
            run_preparation(
                PreparationOptions(paths=(Path("/music"),), mode="full", setup_models=True)
            )

        setup.assert_called_once()


if __name__ == "__main__":
    unittest.main()
