import os
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from textual.widgets import Input, TextArea

from tonepath import config
from tonepath.db import TonepathStore
from tonepath.models import Track, TrackFeatures
from tonepath.playback import MpvAdapter
from tonepath.preparation import scan_library
from tonepath.scanner import fingerprint, read_track
from tonepath.tui import TonepathApp
from tonepath.tui_reactions import DislikedTracksScreen
from tests.test_analysis import write_wave


class FakeProcess:
    pid = 2468

    def poll(self) -> int | None:
        return None

    def terminate(self) -> None:
        return None

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        return None


class DislikedSnapshotTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp).resolve()
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": str(self.root / "home")}, clear=True))
        self.ids = seed_home(str(self.root))
        self.other = self.enterContext(closing(TonepathStore()))
        self.start = self.enterContext(patch.object(MpvAdapter, "start", side_effect=lambda *a, **kw: FakeProcess()))
        self.stop = self.enterContext(patch.object(MpvAdapter, "stop_process"))
        self.enterContext(patch.object(MpvAdapter, "wait_for_ipc"))
        self.enterContext(patch.object(MpvAdapter, "send_command", return_value=False))

    async def test_stale_restore_preserves_another_terminals_like(self) -> None:
        hidden_id = self.ids[-1]
        self.other.set_track_reaction(hidden_id, "disliked")
        app = TonepathApp("focus")
        async with app.run_test() as pilot:
            await pilot.press("h")
            self.other.set_track_reaction(hidden_id, "liked")
            await pilot.press("enter")
            self.assertEqual(self.other.get_track_reaction(hidden_id), "liked")
            self.assertFalse(app.screen.rows)
            self.assertIn("changed", app.screen.status_message)

    async def test_stale_disliked_row_cannot_preview_or_restore_replacement(self) -> None:
        hidden_id = self.ids[-1]
        self.other.set_track_reaction(hidden_id, "disliked")
        app = TonepathApp("focus")
        async with app.run_test() as pilot:
            await pilot.press("space", "h")
            path = self.other.get_track(hidden_id).path
            path.write_bytes(b"new recording")
            await pilot.press("space")
            self.assertIn("tonepath scan", app.screen.status_message)
            self.assertEqual(self.other.upsert_track(read_track(path)), hidden_id)
            self.other.set_track_reaction(hidden_id, "disliked")
            await pilot.press("space")
            self.assertIn("changed", app.screen.status_message)
            await pilot.press("enter")
            self.assertEqual(self.other.get_track_reaction(hidden_id), "disliked")
            self.assertIn("changed", app.screen.status_message)
            self.assertEqual(app.playback_status, "Playing")
            self.start.assert_called_once()
            self.stop.assert_not_called()

    async def test_preview_survives_unavailable_selection_and_does_not_pause_a_reused_id(self) -> None:
        for track_id in self.ids[1:]:
            self.other.set_track_reaction(track_id, "disliked")
        app = TonepathApp("focus")
        async with app.run_test() as pilot:
            await pilot.press("h", "space")
            playing = app.screen.selected_track_id
            await pilot.press("j")
            offline = app.screen.selected_track_id
            self.other.get_track(offline).path.rename(self.root / "offline")
            await pilot.press("space")
            self.assertEqual(app.screen.preview_track_id, playing)
            self.start.assert_called_once()
            await pilot.press("enter")
            self.assertIsNone(self.other.get_track_reaction(offline))
            path = self.other.get_track(playing).path
            path.write_bytes(b"different")
            self.other.upsert_track(read_track(path))
            self.other.set_track_reaction(playing, "disliked")
            await pilot.press("enter")  # Stale restore reloads the list.
            self.assertEqual(self.other.get_track_reaction(playing), "disliked")
            await pilot.press("space")
            self.assertEqual(self.start.call_count, 2)
            await pilot.press("space")
            self.assertEqual(app.playback_status, "Paused")
            await pilot.press("x")
            self.assertEqual(app.playback_status, "Ready")

    async def test_disliked_row_follows_scanned_move_and_retag(self) -> None:
        from mutagen.id3 import TIT2
        from mutagen.wave import WAVE

        root = self.root / "album"
        root.mkdir()
        original = root / "before.wav"
        write_wave(original, amplitude=100)
        hidden_id = self.other.upsert_track(read_track(original))
        self.other.set_track_reaction(hidden_id, "disliked")
        app = TonepathApp("focus")
        async with app.run_test() as pilot:
            await pilot.press("h")
            moved = original.rename(root / "after.wav")
            audio = WAVE(moved)
            audio.add_tags()
            audio.tags.add(TIT2(encoding=3, text="Corrected"))
            audio.save()
            scan_library(self.other, (root,))
            await pilot.press("space")
            self.assertEqual(self.start.call_args.args[0], [moved])
            await pilot.press("enter")
            self.assertIsNone(self.other.get_track_reaction(hidden_id))


class TrackReactionTuiTest(unittest.IsolatedAsyncioTestCase):

    async def test_like_and_dislike_toggle_without_changing_queue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                seed_home(tmp)
                app = TonepathApp("focus for 20 minutes")
                async with app.run_test() as pilot:
                    self.assertIsNotNone(app.runner)
                    current = app.runner.current()
                    self.assertIsNotNone(current)
                    track_id = current.track.id
                    original_queue = list(app.runner.queue)
                    original_index = app.runner.current_index

                    await pilot.press("u")

                    self.assertEqual(app.store.get_track_reaction(track_id), "disliked")
                    self.assertEqual(app.runner.queue, original_queue)
                    self.assertEqual(app.runner.current_index, original_index)
                    self.assertIn("Disliked", app.now_playing_text())
                    table = app.query_one("#queue")
                    self.assertEqual(table.row_count, len(original_queue) - 1)
                    self.assertNotIn("×", "".join(cell.plain for cell in table.get_row_at(0)))

                    await pilot.press("u")
                    self.assertIsNone(app.store.get_track_reaction(track_id))
                    await pilot.press("l")
                    self.assertEqual(app.store.get_track_reaction(track_id), "liked")
                    self.assertIn("Liked", app.now_playing_text())
                    await pilot.press(">", "u", "<")
                    self.assertIn("×", "".join(cell.plain for cell in table.get_row_at(0)))
                    await pilot.press(*([">"] * (len(original_queue) - 1)))
                    self.assertEqual(table.row_count, 0)
                    self.assertIn("End of path", app.query_one("#queue-heading").render().plain)
                    await pilot.press("ctrl+q")

    async def test_reaction_shortcuts_are_plain_text_in_request_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                seed_home(tmp)
                app = TonepathApp()
                async with app.run_test() as pilot:
                    prompt = app.query_one("#prompt-input", Input)
                    self.assertTrue(prompt.has_focus)
                    await pilot.press("h", "l", "u")
                    self.assertEqual(prompt.value, "hlu")
                    self.assertNotIsInstance(app.screen, DislikedTracksScreen)
                    await pilot.press("ctrl+q")

    async def test_reaction_shortcuts_are_plain_text_in_memory_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                seed_home(tmp)
                app = TonepathApp()
                async with app.run_test() as pilot:
                    await pilot.press("ctrl+o")
                    memory = app.query_one("#memory-input", TextArea)
                    self.assertTrue(memory.has_focus)
                    await pilot.press("h", "l", "u")
                    self.assertEqual(memory.text, "hlu")
                    self.assertNotIsInstance(app.screen, DislikedTracksScreen)
                    await pilot.press("ctrl+q")

    async def test_disliked_screen_browses_previews_and_restores_without_changing_queue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                track_ids = seed_home(tmp)
                store = TonepathStore()
                hidden_id = track_ids[-1]
                store.set_track_reaction(hidden_id, "disliked")
                store.close()
                app = TonepathApp("focus for 20 minutes")

                with patch.object(MpvAdapter, "start", return_value=FakeProcess()) as start, patch.object(
                    MpvAdapter,
                    "wait_for_ipc",
                ), patch.object(MpvAdapter, "send_command", return_value=False), patch.object(
                    MpvAdapter,
                    "stop_process",
                ) as stop:
                    async with app.run_test() as pilot:
                        self.assertIsNotNone(app.runner)
                        runner = app.runner
                        queue = list(runner.queue)
                        session_count = app.store.profile_summary()["sessions"]
                        await pilot.press("space")
                        await pilot.press("h")

                        self.assertIsInstance(app.screen, DislikedTracksScreen)
                        self.assertEqual(app.runner.queue, queue)
                        stop.assert_not_called()

                        await pilot.press("space")
                        self.assertEqual(start.call_count, 2)
                        self.assertEqual(app.runner.queue, queue)
                        self.assertEqual(app.store.profile_summary()["sessions"], session_count)
                        self.assertEqual(app.reaction_preview_track.id, hidden_id)

                        await pilot.press("enter")
                        self.assertIsNone(app.store.get_track_reaction(hidden_id))
                        await pilot.press("escape")

                        self.assertNotIsInstance(app.screen, DislikedTracksScreen)
                        self.assertIs(app.runner, runner)
                        self.assertEqual(app.runner.queue, queue)
                        self.assertEqual(app.playback_status, "Ready")
                        self.assertGreaterEqual(stop.call_count, 2)
                        await pilot.press("ctrl+q")


def seed_home(tmp: str) -> list[int]:
    home = Path(os.environ["TONEPATH_HOME"])
    current = config.default_config()
    config.write_config(
        config.TonepathConfig(
            music_dirs=(tmp,),
            data_dir=current.data_dir,
            player=current.player,
            network_mode=current.network_mode,
            privacy=current.privacy,
            models=current.models,
            experience=current.experience,
            ui=current.ui,
            llm=current.llm,
        )
    )
    store = TonepathStore(home / "tonepath.db")
    track_ids: list[int] = []
    for index, name in enumerate(("first.mp3", "second.mp3", "hidden.mp3")):
        path = Path(tmp) / name
        path.write_bytes(name.encode())
        track_id = store.upsert_track(
            Track(
                id=None,
                path=path,
                file_hash=fingerprint(path),
                mtime=1.0,
                title=path.stem,
                artist="Artist",
                album=None,
                genre="instrumental",
                duration=120.0,
                format="mp3",
            )
        )
        store.upsert_features(
            TrackFeatures(
                track_id=track_id,
                bpm=96.0 + index,
                loudness=-16.0,
                energy=0.4,
                vocalness=0.1,
                feature_source="test",
                confidence="high",
            )
        )
        track_ids.append(track_id)
    store.close()
    return track_ids


if __name__ == "__main__":
    unittest.main()
