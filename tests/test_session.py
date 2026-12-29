import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tonepath.db import TonepathStore
from tonepath.models import Track, TrackFeatures
from tonepath.scanner import fingerprint
from tonepath.session import SessionRunner


class SessionRunnerTest(unittest.TestCase):
    def test_feedback_excludes_unavailable_music_without_erasing_it(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        store = TonepathStore(Path(tmp) / "tonepath.db")
        self.addCleanup(store.close)
        for name in ("a.mp3", "b.mp3", "c.mp3"):
            self.add_track(store, tmp, name)
        runner = SessionRunner(store, "focus")
        unavailable = runner.upcoming()[0].track
        unavailable.path.rename(Path(tmp) / "away")
        runner.apply_feedback("no-vocals")
        self.assertEqual(len(runner.upcoming()), 1)
        self.assertNotEqual(runner.upcoming()[0].track.id, unavailable.id)
        self.assertIsNotNone(store.get_features(unavailable.id))

    def test_failed_selection_or_snapshot_does_not_publish_a_session(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        store = TonepathStore(Path(tmp) / "tonepath.db")
        self.addCleanup(store.close)
        self.add_track(store, tmp, "a.mp3")
        current = SessionRunner(store, "focus")
        before = store.profile_summary()
        with patch("tonepath.session.select_path", side_effect=RuntimeError("selection failed")):
            with self.assertRaisesRegex(RuntimeError, "selection failed"):
                SessionRunner(store, "sleep")
        self.assertEqual(store.profile_summary(), before)
        self.assertEqual(store.get_app_state("current_session_id"), str(current.session_id))

        store.conn.execute("""
            CREATE TRIGGER reject_snapshot BEFORE INSERT ON session_queue_items
            BEGIN SELECT RAISE(ABORT, 'snapshot failed'); END
        """)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "snapshot failed"):
            SessionRunner(store, "sleep")
        self.assertEqual(store.profile_summary(), before)
        self.assertEqual(store.get_app_state("current_session_id"), str(current.session_id))

    def test_rebuild_preserves_remaining_slots_and_current_track(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            for index in range(14):
                self.add_track(store, tmp, f"{index}.mp3")
            runner = SessionRunner(store, "from irritated to focus in 30 minutes")
            runner.current_index = 3
            before = list(runner.queue)
            runner.apply_feedback("too-loud")
            self.assertEqual(runner.queue[:4], before[:4])
            self.assertEqual(len(runner.queue), 6)
            self.assertEqual([c.phase.label for c in runner.queue[4:]], ["focus", "focus"])
            runner.apply_feedback("no-vocals")
            self.assertEqual(len(runner.queue), 6)
            self.assertEqual([c.phase.label for c in runner.queue[4:]], ["focus", "focus"])
            self.assertTrue(all(c.phase.vocal_policy == "avoid" for c in runner.queue[4:]))
            store.close()

    def test_skip_reselects_next_slot_and_does_not_demote_future_requests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            for index in range(12):
                self.add_track(store, tmp, f"{index}.mp3")
            runner = SessionRunner(store, "from irritated to focus in 30 minutes")
            runner.current_index = 3
            original = list(runner.queue)
            runner.apply_feedback("skip")
            self.assertEqual(runner.current_index, 4)
            self.assertEqual(runner.queue[:4], original[:4])
            self.assertEqual([c.phase.label for c in runner.queue[4:]], ["focus", "focus"])
            self.assertEqual(len(runner.queue), 6)
            events = store.session_feedback_rows(runner.session_id)
            self.assertEqual([(event["track_id"], event["type"]) for event in events], [(original[3].track.id, "skip")])
            fresh = SessionRunner(store, runner.prompt)
            self.assertEqual([c.track.id for c in fresh.queue], [c.track.id for c in original])
            store.close()

    def test_skip_persistence_failure_keeps_current_index_and_queue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            for index in range(8):
                self.add_track(store, tmp, f"{index}.mp3")
            runner = SessionRunner(store, "focus")
            before = list(runner.queue)
            snapshot = store.session_queue_items(runner.session_id)
            store.conn.execute(
                "CREATE TEMP TRIGGER reject_queue BEFORE INSERT ON session_queue_items "
                "BEGIN SELECT RAISE(ABORT, 'write failed'); END"
            )
            with self.assertRaisesRegex(sqlite3.IntegrityError, "write failed"):
                runner.apply_feedback("skip")
            self.assertEqual(runner.current_index, 0)
            self.assertEqual(runner.queue, before)
            self.assertEqual(store.session_queue_items(runner.session_id), snapshot)
            self.assertEqual(store.session_feedback_rows(runner.session_id), [])
            store.close()

    def test_repeated_rebuild_uses_base_targets_and_rolls_back_failed_adjustments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            self.addCleanup(store.close)
            for index in range(12):
                self.add_track(store, tmp, f"{index}.mp3")
            runner = SessionRunner(store, "from irritated to focus in 30 minutes")
            runner.apply_feedback("too-loud")
            runner.apply_feedback("no-vocals")
            self.assertAlmostEqual(runner.queue[-1].phase.target_energy, .35)
            before = (runner.energy_delta, runner.force_no_vocals, list(runner.queue))
            with patch.object(store, "replace_session_queue", side_effect=RuntimeError("write failed")):
                with self.assertRaisesRegex(RuntimeError, "write failed"):
                    runner.apply_feedback("too-loud")
            self.assertEqual((runner.energy_delta, runner.force_no_vocals, runner.queue), before)

    def test_skip_moves_current_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            self.add_track(store, tmp, "a.mp3")
            self.add_track(store, tmp, "b.mp3")
            runner = SessionRunner(store, "from irritated to focus in 30 minutes")
            before = runner.current()
            runner.apply_feedback("skip")
            after = runner.current()
            self.assertIsNotNone(before)
            self.assertIsNotNone(after)
            self.assertNotEqual(before.track.id, after.track.id)
            snapshot = store.session_queue_items(runner.session_id)
            self.assertEqual(
                [row["track_id"] for row in snapshot],
                [candidate.track.id for candidate in runner.queue],
            )
            store.close()

    def test_navigation_moves_without_feedback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            self.add_track(store, tmp, "a.mp3")
            self.add_track(store, tmp, "b.mp3")
            runner = SessionRunner(store, "from irritated to focus in 30 minutes")
            before = runner.current()
            moved_next = runner.move_next()
            after = runner.current()
            moved_previous = runner.move_previous()
            back = runner.current()
            feedback_rows = store.conn.execute("SELECT COUNT(*) AS count FROM feedback").fetchone()["count"]

            self.assertTrue(moved_next)
            self.assertTrue(moved_previous)
            self.assertIsNotNone(before)
            self.assertIsNotNone(after)
            self.assertIsNotNone(back)
            self.assertNotEqual(before.track.id, after.track.id)
            self.assertEqual(before.track.id, back.track.id)
            self.assertEqual(feedback_rows, 0)
            store.close()

    def test_initial_queue_is_saved_with_the_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            self.add_track(store, tmp, "a.mp3")
            self.add_track(store, tmp, "b.mp3")

            runner = SessionRunner(store, "from irritated to focus in 30 minutes")
            snapshot = store.session_queue_items(runner.session_id)

            self.assertEqual(
                [row["track_id"] for row in snapshot],
                [candidate.track.id for candidate in runner.queue],
            )
            store.close()

    def test_no_vocals_updates_session_constraint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            self.add_track(store, tmp, "a.mp3")
            runner = SessionRunner(store, "from irritated to focus in 30 minutes")
            runner.apply_feedback("no-vocals")
            self.assertTrue(runner.active_plan().request.no_vocals)
            self.assertTrue(all(phase.vocal_policy == "avoid" for phase in runner.active_plan().phases))
            store.close()

    def test_too_loud_reduces_later_energy_preference(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            self.add_track(store, tmp, "a.mp3")
            runner = SessionRunner(store, "from irritated to focus in 30 minutes")
            before = runner.active_plan().phases[0].target_energy
            runner.apply_feedback("too-loud")
            after = runner.active_plan().phases[0].target_energy
            self.assertLess(after, before)
            store.close()

    def test_track_reaction_toggles_without_changing_current_queue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            self.add_track(store, tmp, "a.mp3")
            self.add_track(store, tmp, "b.mp3")
            runner = SessionRunner(store, "from irritated to focus in 30 minutes")
            current = runner.current()
            self.assertIsNotNone(current)
            track_id = current.track.id
            original_queue = list(runner.queue)
            original_index = runner.current_index

            liked = runner.toggle_track_reaction("liked")
            disliked = runner.toggle_track_reaction("disliked")
            cleared = runner.toggle_track_reaction("disliked")

            self.assertEqual(liked, "Liked; future Requests will remember this track.")
            self.assertEqual(disliked, "Disliked; future Requests will hide this track.")
            self.assertEqual(cleared, "Reaction cleared.")
            self.assertIsNone(store.get_track_reaction(track_id))
            self.assertEqual(runner.queue, original_queue)
            self.assertEqual(runner.current_index, original_index)
            store.close()

    def test_legacy_like_feedback_uses_stable_reaction_without_rebuilding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            self.add_track(store, tmp, "a.mp3")
            self.add_track(store, tmp, "b.mp3")
            runner = SessionRunner(store, "from irritated to focus in 30 minutes")
            current = runner.current()
            self.assertIsNotNone(current)
            original_queue = list(runner.queue)
            original_index = runner.current_index

            message = runner.apply_feedback("like")

            self.assertEqual(message, "Liked; future Requests will remember this track.")
            self.assertEqual(store.get_track_reaction(current.track.id), "liked")
            self.assertEqual(runner.queue, original_queue)
            self.assertEqual(runner.current_index, original_index)
            feedback_count = store.conn.execute(
                "SELECT COUNT(*) AS count FROM feedback WHERE type = 'like'"
            ).fetchone()["count"]
            self.assertEqual(feedback_count, 0)
            store.close()

    def test_rebuild_failure_keeps_active_queue_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            self.add_track(store, tmp, "a.mp3")
            self.add_track(store, tmp, "b.mp3")
            runner = SessionRunner(store, "from irritated to focus in 30 minutes")
            original_queue = list(runner.queue)

            with patch("tonepath.session.select_path", return_value=[]), patch.object(
                store,
                "replace_session_queue",
                side_effect=RuntimeError("database write failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "database write failed"):
                    runner.rebuild_future()

            self.assertEqual(runner.queue, original_queue)
            store.close()

    def add_track(self, store: TonepathStore, tmp: str, name: str) -> int:
        path = Path(tmp) / name
        path.write_bytes(name.encode())
        track_id = store.upsert_track(
            Track(
                id=None,
                path=path,
                file_hash=fingerprint(path),
                mtime=1.0,
                title=name,
                artist="artist",
                album=None,
                genre=None,
                duration=None,
                format="mp3",
            )
        )
        store.upsert_features(TrackFeatures(track_id, energy=.4, bpm=90, loudness=-16))
        return track_id


if __name__ == "__main__":
    unittest.main()
