import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from tonepath.cli import app
from tonepath.db import TonepathStore
from tonepath.models import SessionPhase, SessionPlan, SessionRequest, Track, TrackFeatures
from tonepath.playback import MpvAdapter
from tonepath.playback_controller import CURRENT_MPV_IPC_PATH_KEY, CURRENT_PLAY_ID_KEY, PlaybackController
from tonepath.scanner import fingerprint, read_track
from tonepath.selector import empty_path_guidance, score_track, select_path
from tonepath.session import SessionRunner
from tests.test_analysis import write_wave


runner = CliRunner()


class FakeProcess:
    pid = 4321


class TrackReactionPersistenceTest(unittest.TestCase):
    def test_reaction_is_stable_and_clear_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tonepath.db"
            store = TonepathStore(path)
            track_id = add_track(store, tmp, "a.mp3")

            store.set_track_reaction(track_id, "liked")
            store.set_track_reaction(track_id, "disliked")
            self.assertEqual(store.get_track_reaction(track_id), "disliked")

            store.clear_track_reaction(track_id)
            store.clear_track_reaction(track_id)
            self.assertIsNone(store.get_track_reaction(track_id))
            store.close()

    def test_legacy_track_like_is_migrated_once_and_does_not_revive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tonepath.db"
            store = TonepathStore(path)
            track_id = add_track(store, tmp, "legacy.mp3")
            store.record_feedback("like", track_id=track_id)
            store.conn.execute("DROP TABLE track_reactions")
            store.conn.execute("DELETE FROM app_state WHERE key = 'track_reactions_v1_migrated'")
            store.conn.commit()
            store.close()

            migrated = TonepathStore(path)
            self.assertEqual(migrated.get_track_reaction(track_id), "liked")
            migrated.clear_track_reaction(track_id)
            migrated.close()

            reopened = TonepathStore(path)
            self.assertIsNone(reopened.get_track_reaction(track_id))
            reopened.close()

    def test_track_deletion_cascades_reaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            track_id = add_track(store, tmp, "a.mp3")
            store.set_track_reaction(track_id, "liked")

            store.conn.execute("DELETE FROM tracks WHERE id = ?", (track_id,))
            store.conn.commit()

            self.assertEqual(store.list_track_reactions(), [])
            store.close()

    def test_reaction_listing_uses_effective_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            liked_id = add_track(store, tmp, "liked.mp3", title="Liked", artist="Artist")
            disliked_id = add_track(store, tmp, "disliked.mp3", title="Disliked", artist="Other")
            store.upsert_metadata_override(disliked_id, "metadata:title", "Restored Title")
            store.upsert_metadata_override(disliked_id, "metadata:artist", "Restored Artist")
            store.set_track_reaction(liked_id, "liked")
            store.set_track_reaction(disliked_id, "disliked")

            rows = store.list_track_reactions("disliked")

            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["track_id"], disliked_id)
            self.assertEqual(rows[0]["reaction"], "disliked")
            self.assertEqual(rows[0]["title"], "Restored Title")
            self.assertEqual(rows[0]["artist"], "Restored Artist")
            store.close()


class TrackReactionSelectorTest(unittest.TestCase):
    def test_dislike_hides_identical_copies_only_for_future_requests(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        store = TonepathStore(Path(tmp) / "tonepath.db")
        self.addCleanup(store.close)
        track = store.get_track(add_track(store, tmp, "a.mp3"))
        copy_path = Path(tmp) / "b.mp3"
        copy_path.write_bytes(track.path.read_bytes())
        copy_id = store.upsert_track(replace(track, id=None, path=copy_path, title="Another label"))
        for track_id in (track.id, copy_id):
            store.upsert_features(TrackFeatures(track_id, energy=.4, bpm=90, loudness=-16))
        runner = SessionRunner(store, "focus", plan=plan(), save_history=False)
        before = list(runner.queue)
        self.assertCountEqual([c.track.id for c in before], [track.id, copy_id])
        current, other = (c.track.id for c in before)

        runner.toggle_track_reaction("disliked")
        self.assertEqual(runner.queue, before)
        self.assertEqual(select_path(store, plan(), preferences=runner.preferences), before)
        self.assertEqual(select_path(store, plan()), [])
        self.assertIn("feedback clear TRACK_ID", empty_path_guidance(store))
        self.assertEqual(dict(store.preference_snapshot().reactions), {current: "disliked"})

        store.set_track_reaction(other, "liked")
        self.assertEqual(select_path(store, plan()), [])
        store.clear_track_reaction(current)
        self.assertCountEqual([c.track.id for c in select_path(store, plan())], [current, other])
        self.assertEqual(store.get_track_reaction(other), "liked")
        with store.conn:
            store.conn.execute("DELETE FROM track_features WHERE track_id = ?", (current,))
        store.set_track_reaction(current, "disliked")
        self.assertEqual(select_path(store, plan()), [])
        self.assertIn("feedback clear TRACK_ID", empty_path_guidance(store))

    def test_missing_disliked_source_cannot_hide_an_unverified_copy(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        store = TonepathStore(Path(tmp) / "tonepath.db")
        self.addCleanup(store.close)
        visible = store.get_track(add_track(store, tmp, "visible.mp3"))
        store.upsert_features(TrackFeatures(visible.id, energy=.4, bpm=90, loudness=-16))
        missing = store.upsert_track(replace(visible, id=None, path=Path(tmp) / "missing.mp3"))
        store.set_track_reaction(missing, "disliked")
        self.assertEqual([c.track.id for c in select_path(store, plan())], [visible.id])

    def test_dislike_does_not_hide_same_metadata_and_partial_fingerprint(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        store = TonepathStore(Path(tmp) / "tonepath.db")
        self.addCleanup(store.close)
        edge = b"x" * (1024 * 1024)
        tracks = []
        for name in ("a.mp3", "b.mp3"):
            track = store.get_track(add_track(store, tmp, name, title="Same title"))
            track.path.write_bytes(edge + name.encode() + edge)
            track = replace(track, file_hash=fingerprint(track.path))
            store.upsert_track(track)
            store.upsert_features(TrackFeatures(track.id, energy=.4, bpm=90, loudness=-16))
            tracks.append(track)
        self.assertEqual(tracks[0].file_hash, tracks[1].file_hash)
        store.set_track_reaction(tracks[0].id, "disliked")
        self.assertEqual([c.track.id for c in select_path(store, plan())], [tracks[1].id])

    def test_like_adds_one_fixed_bonus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            track_id = add_track(store, tmp, "liked.mp3")
            track = store.get_track(track_id)
            self.assertIsNotNone(track)
            phase = SessionPhase("focus", 0, 600, 0.5, 0.55, 0.5)
            baseline = score_track(store, track, phase)

            store.set_track_reaction(track_id, "liked")
            liked = score_track(store, track, phase)
            store.set_track_reaction(track_id, "liked")
            liked_again = score_track(store, track, phase)

            self.assertGreater(liked.score, baseline.score)
            self.assertEqual(liked_again.score, liked.score)
            self.assertIn("you liked this track", liked.reasons)
            store.close()

    def test_like_breaks_a_near_tie_but_not_a_clear_phase_fit_gap(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        store = TonepathStore(Path(tmp) / "tonepath.db")
        self.addCleanup(store.close)
        best = add_track(store, tmp, "best.mp3")
        favorite = add_track(store, tmp, "favorite.mp3")
        store.upsert_features(TrackFeatures(best, energy=0.5, bpm=90, loudness=-16))
        store.upsert_features(TrackFeatures(favorite, energy=0.47, bpm=90, loudness=-16))
        self.assertEqual(select_path(store, plan())[0].track.id, best)

        store.set_track_reaction(favorite, "liked")
        self.assertEqual(select_path(store, plan())[0].track.id, favorite)

        store.upsert_features(TrackFeatures(favorite, energy=0.35, bpm=90, loudness=-16))
        queue = select_path(store, plan())
        self.assertFalse(any(item.request_conflict for item in queue))
        self.assertEqual([item.track.id for item in queue], [best, favorite])

    def test_disliked_track_is_excluded_from_new_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            hidden_id = add_track(store, tmp, "hidden.mp3")
            visible_id = add_track(store, tmp, "visible.mp3")
            for track_id in (hidden_id, visible_id):
                store.upsert_features(TrackFeatures(track_id, energy=.4, bpm=90, loudness=-16))
            store.set_track_reaction(hidden_id, "disliked")

            selected = select_path(store, plan(), limit_per_phase=2)

            self.assertEqual([candidate.track.id for candidate in selected], [visible_id])
            store.close()

    def test_all_disliked_tracks_produce_an_empty_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            track_id = add_track(store, tmp, "hidden.mp3")
            store.upsert_features(TrackFeatures(track_id, energy=.4, bpm=90, loudness=-16))
            store.set_track_reaction(track_id, "disliked")

            self.assertEqual(select_path(store, plan(), limit_per_phase=2), [])
            guidance = empty_path_guidance(store)
            self.assertIn("All ready tracks are Disliked", guidance)
            self.assertIn("feedback clear TRACK_ID", guidance)
            store.close()


class TrackReactionCliTest(unittest.TestCase):
    def test_preview_checks_audio_before_replacing_playback(self) -> None:
        from mutagen.id3 import TIT2
        from mutagen.wave import WAVE

        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True))
        store = TonepathStore()
        self.addCleanup(store.close)
        path = Path(tmp) / "song.wav"
        write_wave(path, amplitude=100)
        track_id = store.upsert_track(read_track(path))
        args = ["feedback", "play", str(track_id), "--background"]
        audio = WAVE(path)
        audio.add_tags()
        audio.tags.add(TIT2(encoding=3, text="Corrected"))
        audio.save()
        with patch.object(PlaybackController, "replace", return_value=FakeProcess()) as play:
            retagged = runner.invoke(app, args)
            self.assertEqual(retagged.exit_code, 0, retagged.output)
            write_wave(path, amplitude=500)
            changed = runner.invoke(app, args)
            self.assertEqual(changed.exit_code, 2, changed.output)
            self.assertIn("tonepath scan", changed.output)
            path.rename(path.with_suffix(".offline"))
            missing = runner.invoke(app, args)
            self.assertEqual(missing.exit_code, 2, missing.output)
            self.assertIn("missing", missing.output)
            play.assert_called_once()

    def test_cli_sets_lists_and_clears_explicit_track_reaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                store = TonepathStore()
                track_id = add_track(store, tmp, "a.mp3", title="A", artist="Artist")
                store.close()

                liked = runner.invoke(app, ["feedback", "like", str(track_id)])
                listed = runner.invoke(app, ["feedback", "reactions", "--state", "liked"])
                cleared = runner.invoke(app, ["feedback", "clear", str(track_id)])

                self.assertEqual(liked.exit_code, 0, liked.output)
                self.assertIn("Liked", liked.output)
                self.assertEqual(listed.exit_code, 0, listed.output)
                self.assertIn(str(track_id), listed.output)
                self.assertIn("A", listed.output)
                self.assertEqual(cleared.exit_code, 0, cleared.output)
                self.assertIn("Reaction cleared", cleared.output)
                check = TonepathStore()
                self.assertIsNone(check.get_track_reaction(track_id))
                check.close()

    def test_cli_without_track_id_uses_active_playback_track(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                store = TonepathStore()
                track_id = add_track(store, tmp, "a.mp3")
                play_id = store.start_play(session_id=None, track_id=track_id)
                store.set_app_state(CURRENT_PLAY_ID_KEY, str(play_id))
                stale = runner.invoke(app, ["feedback", "dislike"])
                self.assertEqual(stale.exit_code, 2, stale.output)
                self.assertIsNone(store.get_track_reaction(track_id))
                store.set_app_state(CURRENT_MPV_IPC_PATH_KEY, str(home / "mpv.sock"))
                store.close()

                with patch.object(MpvAdapter, "send_command", return_value=str(Path(tmp) / "a.mp3")):
                    result = runner.invoke(app, ["feedback", "dislike"])

                self.assertEqual(result.exit_code, 0, result.output)
                check = TonepathStore()
                self.assertEqual(check.get_track_reaction(track_id), "disliked")
                check.close()

    def test_cli_without_track_id_or_active_playback_is_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                TonepathStore().close()

                result = runner.invoke(app, ["feedback", "dislike"])

                self.assertEqual(result.exit_code, 2)
                self.assertIn("No active track", result.output)
                self.assertNotIn("Traceback", result.output)

    def test_cli_preview_plays_one_track_without_creating_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                store = TonepathStore()
                track_id = add_track(store, tmp, "a.mp3")
                store.close()

                with patch.object(PlaybackController, "replace", return_value=FakeProcess()) as replace:
                    result = runner.invoke(app, ["feedback", "play", str(track_id), "--background"])

                self.assertEqual(result.exit_code, 0, result.output)
                replace.assert_called_once()
                args, kwargs = replace.call_args
                self.assertEqual(args[0], [Path(tmp) / "a.mp3"])
                self.assertIsNone(kwargs["session_id"])
                self.assertEqual(kwargs["track_id"], track_id)
                check = TonepathStore()
                self.assertEqual(check.profile_summary()["sessions"], 0)
                check.close()

def add_track(
    store: TonepathStore,
    tmp: str,
    name: str,
    *,
    title: str | None = None,
    artist: str | None = "Artist",
) -> int:
    path = Path(tmp) / name
    path.write_bytes(name.encode())
    return store.upsert_track(
        Track(
            id=None,
            path=path,
            file_hash=fingerprint(path),
            mtime=1.0,
            title=title or name,
            artist=artist,
            album=None,
            genre=None,
            duration=120.0,
            format="mp3",
        )
    )


def plan() -> SessionPlan:
    request = SessionRequest("steady focus", "irritated", "focus", 1200)
    return SessionPlan(request, (SessionPhase("focus", 0, 1200, 0.5, 0.55, 0.5),))


if __name__ == "__main__":
    unittest.main()
