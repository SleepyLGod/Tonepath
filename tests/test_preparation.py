import os
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from tonepath import config
from tonepath.db import TonepathStore
from tonepath.display import METADATA_TITLE_FIELD
from tonepath.models import EnrichmentRecord, TrackFeatures
from tonepath.preparation import PreparationOptions, ScanSummary, resolve_prepare_mode, run_preparation, scan_library


class PreparationServiceTest(unittest.TestCase):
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

    def test_rescan_invalidates_old_evidence_before_analysis_but_keeps_user_choices(self) -> None:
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
            self.assertEqual(store.get_track_reaction(track_id), "liked")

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
