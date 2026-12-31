import json
import os
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tonepath import config
from tonepath.db import TonepathStore
from tonepath.memory import memory_log_path, memory_profile_path
from tonepath.models import CandidateScore, SessionPhase, Track, TrackFeatures
from tonepath.playback import MpvAdapter, MpvCommandError
from tonepath.playback_controller import PlaybackController, PlaybackState
from tonepath.planner import plan_session
from tonepath.privacy import execute_privacy_delete, plan_privacy_delete
from tonepath.profile import build_profile_evidence, deterministic_suggestions, save_suggestions
from tonepath.scanner import fingerprint
from tonepath.tui import (
    TonepathApp,
    format_clock,
    playback_symbol,
    profile_learning_hint,
    pulse_meter,
)
from tonepath.tui_path import queue_changes
from tonepath.tui_theme import PALETTES
from textual import events
from textual.theme import Theme
from textual.worker import WorkerState
from textual.widgets import DataTable, Input, Static, TextArea


class FakeProcess:
    pid = 9876
    returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        return None

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        return None


class FinishedProcess(FakeProcess):
    def poll(self) -> int | None:
        return 0


class TonepathTuiTest(unittest.IsolatedAsyncioTestCase):
    async def test_path_uses_queued_music_and_follows_the_live_playhead(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            store = TonepathStore()
            for i in range(4):
                self.add_ready_track(store, tmp, f"{i}.mp3")
            store.close()
            app = TonepathApp("我现在很烦，想半小时后进入写代码状态，不要人声")
            async with app.run_test(size=(120, 36)) as pilot:
                runner = app.runner
                phases = runner.active_plan().phases
                # Use deliberately uneven spans, unrelated to the planner's target times.
                runner.queue = [
                    replace(item, phase=phases[phase], track=replace(item.track, duration=duration))
                    for item, phase, duration in zip(runner.queue, (0, 0, 1, 2), (60, 120, 300, 30), strict=True)
                ]
                app.refresh_session_view()
                timeline = app.query_one("#timeline", Static)
                ready = timeline.render().plain
                self.assertIn("▶ Decompress", ready)
                self.assertIn("Stabilize  3:00", ready)
                self.assertIn("Focus  8:00", ready)
                self.assertIn("Goal at 30m", ready)
                self.assertIn("Queue 8:30", ready)
                await pilot.press(">")
                second = timeline.render().plain
                self.assertGreater(second.index("◆"), ready.index("◆"))
                app.live_playback_state = PlaybackState(True, True, 60, 120, 55)
                app.playback_status = "Paused"
                app.refresh_playback_surfaces()
                paused = timeline.render().plain
                self.assertGreater(paused.index("◆"), second.index("◆"))
                self.assertIn("Paused", app.now_playing_text())
                self.assertIn("●", app.progress_text())
                app.refresh_playback_surfaces()
                self.assertEqual(paused, timeline.render().plain)
                await pilot.press(">")
                self.assertIn("▶ Stabilize", timeline.render().plain)
                await pilot.press("<")
                self.assertEqual(timeline.render().plain, second)
                runner.queue = [replace(runner.queue[0], track=replace(runner.queue[0].track, duration=None)), runner.queue[-1]]
                app.refresh_session_view()
                unknown = timeline.render().plain
                self.assertIn("Queue unknown", unknown)
                self.assertIn("▶ Focus", unknown)
                self.assertNotIn("8:00", unknown)
                self.assertNotIn("Stabilize", unknown)
                self.assertNotIn("●", app.progress_text())

    async def test_player_reflows_without_clipping_or_replacing_the_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            store = TonepathStore()
            for i in range(9):
                self.add_ready_track(store, tmp, f"{i}.mp3")
            store.conn.execute(
                "UPDATE tracks SET title = ? || id, artist = ?, duration = 240",
                ("春天里的音乐" * 12, "A very long artist name " * 4),
            )
            store.conn.commit()
            store.close()
            app = TonepathApp("from irritated to focus in 30 minutes")
            async with app.run_test(size=(160, 45)) as pilot:
                runner = app.runner
                queue = list(runner.queue)
                app.live_playback_state = PlaybackState(True, True, 92, 240, 65)
                app.playback_status = "Paused"
                app.refresh_playback_surfaces()
                table = app.query_one("#queue", DataTable)
                for width, height in [(80, 24), (103, 24), (104, 24), (120, 36), (160, 45), (120, 24), (80, 36)]:
                    await pilot.resize_terminal(width, height)
                    await pilot.pause()
                    with self.subTest(size=(width, height)):
                        frame = "\n".join(strip.text for strip in app.screen._compositor.render_strips())
                        self.assertIn("春天里的音乐", frame)
                        self.assertIn("1:32", frame)
                        self.assertIn("4:00", frame)
                        self.assertIn("65%", frame)
                        self.assertIn(f"▶ {runner.current().phase.label.capitalize()}", frame)
                        self.assertIn("◆", frame)
                        self.assertIn("Paused", frame)
                        self.assertIn("Help", frame.splitlines()[-1])
                        self.assertIn("Queue", frame)
                        self.assertGreaterEqual(table.content_size.height, 6)
                        self.assertEqual(table.max_scroll_x, 0)
                        self.assertLessEqual(app.query_one("#event-log").size.height, 2)
                        self.assertIn(f"UP NEXT  {len(queue) - 1} tracks", frame)
                        self.assertEqual("WHY THIS TRACK" in frame, width >= 104)
                        row = next(row for row in frame.splitlines() if "02  │" in row)
                        self.assertIn("春天", row)
                        self.assertIn("4:00", row)
                        self.assertIn(queue[1].phase.label.capitalize(), row)
                        # A full-width queue at 103 columns is wider than the split view at 120.
                        self.assertEqual("A very long" in row, width in {103, 160})
                        self.assertTrue(frame.splitlines()[-1].rstrip().endswith("?  Help"))
                        self.assertIs(app.runner, runner)
                        self.assertEqual(app.runner.queue, queue)
                        self.assertEqual(app.runner.current_index, 0)
                await pilot.press("e")
                self.assertGreater(app.query_one("#event-log").size.height, 2)
                await pilot.resize_terminal(80, 24)
                self.assertGreater(table.content_size.height, 1)
                await pilot.press("e")
                self.assertGreaterEqual(table.content_size.height, 6)

    async def test_resizing_preserves_editors_and_compact_panel_access(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            store = TonepathStore()
            self.add_ready_track(store, tmp, "a.mp3")
            store.close()
            app = TonepathApp("focus")
            async with app.run_test(size=(120, 36)) as pilot:
                request = app.query_one("#prompt-input", Input)
                await pilot.press("/", "a", "b", "left")
                draft = (request.value, request.cursor_position)
                await pilot.resize_terminal(80, 24)
                self.assertTrue(request.has_focus)
                self.assertEqual((request.value, request.cursor_position), draft)
                await pilot.press("escape", "ctrl+o", "m", "y", "left")
                editor = app.query_one("#memory-input", TextArea)
                for size in [(160, 45), (80, 24)]:
                    await pilot.resize_terminal(*size)
                    self.assertTrue(editor.has_focus)
                    self.assertEqual(editor.text, "my")
                    self.assertEqual(editor.cursor_location, (0, 1))
                    self.assertGreater(editor.region.height, 3)
                await pilot.press("ctrl+o", "w")
                self.assertGreater(app.query_one("#why-panel").region.height, 3)
                self.assertEqual(app.query_one("#why-text").render().plain.strip(), app.runner.current_explanation().strip())
                await pilot.press("escape", "?")
                self.assertEqual(app.right_panel, "help")
                await pilot.press("pagedown")
                await pilot.pause()
                self.assertGreater(app.query_one("#why-panel").scroll_y, 0)
                await pilot.press("escape")
                self.assertGreater(app.query_one("#queue").region.height, 3)
                self.assertEqual((request.value, request.cursor_position), draft)
                self.assertEqual(app.memory_draft, "my")

    async def test_closing_events_then_history_returns_keys_to_player(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            store = TonepathStore()
            self.add_ready_track(store, tmp, "a.mp3")
            self.add_ready_track(store, tmp, "b.mp3")
            store.close()
            app = TonepathApp("focus")
            async with app.run_test(size=(80, 24)) as pilot:
                prompt = app.query_one("#prompt-input", Input)
                original = prompt.value
                await pilot.press("e", "e", "ctrl+l", "escape", ">")
                self.assertEqual(prompt.value, original)
                self.assertEqual(app.runner.current_index, 1)
                await pilot.press("?", "e", "escape", "pagedown")
                await pilot.pause()
                self.assertGreater(app.query_one("#why-panel").scroll_y, 0)

    async def test_preference_buttons_dismiss_and_remove_without_changing_loaded_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}, clear=True):
                config.write_config(config.preset_config("private"))
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                self.add_ready_track(store, tmp, "b.mp3")
                save_suggestions(build_profile_evidence(store), [{
                    "suggestion_id": "focus-low-vocal", "scope": "focus", "rule_type": "prefer_lower_vocalness",
                    "target": "vocalness", "threshold": 0.35, "weight": 0.6, "confidence": "medium",
                    "rationale": "Less voice while writing.", "evidence_count": 1,
                }], "memory-llm")
                store.close()
                app = TonepathApp("focus 30m")
                async with app.run_test(size=(140, 50)) as pilot:
                    before = list(app.runner.queue)
                    session_id = app.runner.session_id
                    await pilot.press("ctrl+g")
                    await pilot.pause()
                    await pilot.click("#memory-suggestions", offset=(5, 2))
                    await pilot.pause()
                    self.assertEqual(app.store.list_profile_rules(), [])
                    await pilot.click("#dismiss-suggestion")
                    await pilot.pause()
                    self.assertEqual(app.memory_suggestions, [])
                    self.assertEqual(app.store.list_profile_rules(), [])
                    # A newly generated suggestion remains reviewable.
                    save_suggestions(build_profile_evidence(app.store), [{
                        "suggestion_id": "fresh-vocal", "scope": "focus", "rule_type": "prefer_lower_vocalness",
                        "target": "vocalness", "threshold": 0.35, "weight": 0.6,
                        "rationale": "Less voice while writing.",
                    }], "memory-llm")
                    await pilot.press("ctrl+g", "enter")
                    await pilot.pause()
                    self.assertEqual(len(app.store.list_profile_rules()), 1)
                    await pilot.resize_terminal(100, 30)
                    await pilot.press("ctrl+p")
                    await pilot.pause()
                    self.assertLessEqual(app.query_one("#remove-preference").region.bottom, app.query_one("#event-log").region.y)
                    table = app.query_one("#profile-rules", DataTable)
                    preview = "\n".join(table.render_line(i).text for i in range(table.size.height))
                    self.assertIn("Focus   Less voice", preview)
                    await pilot.click("#remove-preference")
                    await pilot.pause()
                    await pilot.press("escape")
                    self.assertEqual(len(app.store.list_profile_rules()), 1)
                    await pilot.press("ctrl+p", "tab", "enter")
                    await pilot.pause()
                    app.store.conn.execute("UPDATE profile_rules SET confidence = 'high'")
                    app.store.conn.commit()
                    await pilot.click("#confirm-remove")
                    await pilot.pause()
                    self.assertEqual(len(app.store.list_profile_rules()), 1)
                    await pilot.click("#remove-preference")
                    await pilot.pause()
                    await pilot.click("#confirm-remove")
                    await pilot.pause()
                    self.assertEqual(app.store.list_profile_rules(), [])
                    self.assertEqual(app.runner.queue, before)
                    self.assertEqual(app.runner.session_id, session_id)
                    await pilot.press("ctrl+o")
                    await pilot.press("d", "r", "m", "q")
                    self.assertEqual(app.query_one("#memory-input", TextArea).text, "drmq")
                    await pilot.press("ctrl+q")

    async def test_queue_marks_match_why_for_adjustments_uncertainty_and_conflicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            store = TonepathStore()
            for index in range(4):
                self.add_ready_track(store, tmp, f"{index}.mp3")
            store.close()
            app = TonepathApp("focus, no vocals")
            async with app.run_test(size=(80, 24)) as pilot:
                cases = [
                    ("phase stimulation penalty adjusted the score", ""),
                    ("no-vocals requested but vocalness is unknown", "?"),
                    ("vocalness feature conflicts with no-vocals constraint", "!"),
                ]
                for i, (reason, _) in enumerate(cases, 1):
                    app.runner.queue[i] = replace(app.runner.queue[i], reasons=(reason,))
                app.refresh_session_view()
                table = app.query_one("#queue", DataTable)
                self.assertEqual([table.get_row_at(i)[-2].plain for i in range(3)], ["", "?", "!"])
                for _, mark in cases:
                    await pilot.press(">")
                    preview = app.why_panel_text().splitlines()[0]
                    self.assertEqual(preview[0] if preview[0] in "!?" else "", mark)
                    await pilot.press("w")
                    self.assertEqual(app.why_panel_text().splitlines()[0], preview)
                    await pilot.press("escape")

    async def test_why_does_not_claim_penalized_tracks_are_safe_or_uplifting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}, clear=True):
                config.write_config(config.preset_config("private"))
                store = TonepathStore()
                track_id = self.add_ready_track(store, tmp, "a.mp3")
                store.close()
                app = TonepathApp("focus 30m")
                async with app.run_test() as pilot:
                    candidate = CandidateScore(app.store.get_track(track_id), SessionPhase("focus", 0, 600, .5, .6, .5), 1, "high", (
                        "sleep/calm safety penalty adjusted the score",
                        "uplift phase valence is low for gentle lift",
                    ))
                    app.runner.queue[0] = candidate
                    reason = app.why_panel_text().splitlines()[0]
                    self.assertFalse(reason.startswith("!"))
                    self.assertIn("may", reason.lower())
                    self.assertNotIn("safe", reason)
                    self.assertNotIn("Good fit", reason)
                    self.assertIn("Target 30m", app.timeline_renderable().plain)
                    await pilot.press("ctrl+q")

    def setUp(self) -> None:
        # Startup prompts in Memory tests must not send text to a real provider.
        parse = patch("tonepath.experience.parse_prompt_with_llm", return_value={})
        self.parse_prompt = parse.start()
        self.addCleanup(parse.stop)
        self.mpv_properties: dict[str, object] = {
            "time-pos": 12.0,
            "duration": 180.0,
            "volume": 100.0,
        }
        self.mpv_commands: list[list[object]] = []

        def ipc_ready(_ipc_path: Path, _process: FakeProcess) -> None:
            # Pause belongs to the mpv process, not the whole listening session.
            self.mpv_properties["pause"] = False

        self.ipc_ready = patch.object(MpvAdapter, "wait_for_ipc", side_effect=ipc_ready)
        self.ipc_ready.start()
        self.addCleanup(self.ipc_ready.stop)

        def send_command(_adapter: MpvAdapter, _ipc_path: Path, command: list[object]) -> object:
            self.mpv_commands.append(command)
            if command[0] == "get_property":
                return self.mpv_properties[str(command[1])]
            if command[0] == "set_property":
                self.mpv_properties[str(command[1])] = command[2]
                return None
            if command[0] == "seek":
                if self.mpv_properties["time-pos"] is None:
                    raise MpvCommandError("error running command")
                self.mpv_properties["time-pos"] = float(self.mpv_properties["time-pos"]) + float(command[1])
                return None
            raise AssertionError(f"Unexpected mpv command: {command}")

        self.ipc_commands = patch.object(MpvAdapter, "send_command", autospec=True, side_effect=send_command)
        self.ipc_commands.start()
        self.addCleanup(self.ipc_commands.stop)

    async def wait_for_memory_idle(self, app: TonepathApp, pilot: object) -> None:
        for _ in range(80):
            if not app.memory_busy:
                return
            await pilot.pause(0.05)
        self.fail("memory worker did not finish")

    def test_builtin_palettes_register_as_textual_themes(self) -> None:
        for palette in PALETTES:
            theme = Theme(
                name=palette.key,
                primary=palette.primary,
                secondary=palette.secondary,
                warning=palette.warning,
                success=palette.success,
                accent=palette.accent,
                foreground=palette.text,
                background=palette.background,
                surface=palette.surface,
                panel=palette.panel,
                dark=palette.dark,
            )
            self.assertEqual(theme.name, palette.key)

    def test_tui_profile_learning_hint_points_to_suggest_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                self.assertIn("profile suggest", profile_learning_hint())

    def test_tui_profile_learning_hint_points_to_inspect_when_suggestions_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                track_id = self.add_track(store, tmp, "a.mp3")
                store.upsert_features(
                    TrackFeatures(
                        track_id=track_id,
                        bpm=100.0,
                        loudness=-8.0,
                        energy=0.5,
                        vocalness=0.2,
                        feature_source="test",
                        confidence="medium",
                    )
                )
                session_id = store.save_session(plan_session("focus 30m"))
                store.record_feedback("too-loud", session_id=session_id, track_id=track_id)
                evidence = build_profile_evidence(store)
                save_suggestions(evidence, deterministic_suggestions(evidence), "deterministic")
                store.close()

                self.assertIn("profile inspect", profile_learning_hint())

    async def test_tui_launches_intake_without_session_or_playback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                self.add_ready_track(store, tmp, "b.mp3")
                store.close()

                app = TonepathApp()
                with patch.object(MpvAdapter, "start", return_value=FakeProcess()) as start:
                    async with app.run_test() as pilot:
                        self.assertIsNotNone(app.query_one("#prompt-input", Input))
                        self.assertIsNone(app.runner)
                        await pilot.press("space")
                        await pilot.press("s")
                        await pilot.press("q")
                self.assertEqual(start.call_count, 0)

    async def test_tui_prompt_submit_creates_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                self.add_ready_track(store, tmp, "b.mp3")
                store.close()

                app = TonepathApp()
                async with app.run_test() as pilot:
                    prompt_input = app.query_one("#prompt-input", Input)
                    prompt_input.value = "我现在很烦，想半小时后进入写代码状态，不要人声"
                    await pilot.press("enter")
                    self.assertIsNotNone(app.runner)
                    self.assertIn("irritated", app.timeline_text())
                    await pilot.press("q")

    async def test_tui_smart_mode_uses_smart_planner_fallback_note(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home), "TONEPATH_LLM_PROVIDER": "deepseek"}, clear=True):
                config.write_config(config.preset_config("smart", send_to_llm=True))
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp()
                async with app.run_test() as pilot:
                    prompt_input = app.query_one("#prompt-input", Input)
                    prompt_input.value = "focus 30m no vocals"
                    await pilot.press("enter")
                    self.assertIsNotNone(app.runner)
                    self.assertIn("DEEPSEEK_API_KEY missing", app.intent_note or "")
                    self.assertIn("Smart", app.query_one("#status-bar", Static).render().plain)
                    await pilot.press("i")
                    self.assertIn("AI Assist Missing Key: deepseek", app.query_one("#why-text", Static).render().plain)
                    await pilot.press("q")

    async def test_tui_codex_keys_do_not_run_background_work(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch.object(MpvAdapter, "start", return_value=FakeProcess()) as start:
                    async with app.run_test() as pilot:
                        await pilot.press("a")
                        await pilot.press("r")
                        await pilot.press("q")
                self.assertEqual(start.call_count, 0)

    async def test_tui_rerank_reads_latest_codex_result_preview(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                home = Path(tmp) / "home"
                result_dir = home / "cache" / "audit" / "run-1"
                result_dir.mkdir(parents=True)
                (result_dir / "evidence.json").write_text(
                    json.dumps(
                        {
                            "run_id": "run-1",
                            "prompt": "from irritated to focus in 30 minutes",
                            "candidates": [
                                {"phase": "focus", "track": {"id": 1, "title": "Calm Track", "artist": "artist"}, "score": 1.0},
                                {"phase": "focus", "track": {"id": 2, "title": "Busy Track", "artist": "artist"}, "score": 0.8},
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                (result_dir / "codex-result.json").write_text(
                    json.dumps(
                        {
                            "summary": "Codex reviewed the path.",
                            "decisions": [
                                {
                                    "track_id": 1,
                                    "decision": "keep",
                                    "fit_score": 0.9,
                                    "risk_flags": [],
                                    "reason": "local evidence fits",
                                    "evidence_used": [{"type": "local", "field": "bpm", "value": 90}],
                                },
                                {
                                    "track_id": 2,
                                    "decision": "demote",
                                    "fit_score": 0.4,
                                    "risk_flags": ["too stimulating"],
                                    "reason": "web and local evidence suggest demotion",
                                    "evidence_used": [{"type": "local", "field": "energy", "value": 0.8}],
                                },
                            ],
                        }
                    ),
                    encoding="utf-8",
                )
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                async with app.run_test(size=(120, 36)) as pilot:
                    await pilot.press("r", "e")
                    frame = "\n".join(strip.text for strip in app.screen._compositor.render_strips())
                    self.assertIn("Rerank preview: keep 1 · demote 1 · reject 0 · not audited 0", frame)
                    self.assertIn("keep: Calm Track - artist · keep", frame)
                    self.assertIn("demote: Busy Track - artist · move later", frame)
                    await pilot.press("q")

    async def test_tui_rerank_ignores_codex_result_for_other_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                home = Path(tmp) / "home"
                result_dir = home / "cache" / "audit" / "run-1"
                result_dir.mkdir(parents=True)
                (result_dir / "evidence.json").write_text(
                    json.dumps({"prompt": "evening relaxation"}),
                    encoding="utf-8",
                )
                (result_dir / "codex-result.json").write_text(
                    json.dumps(
                        {
                            "summary": "Wrong prompt.",
                            "decisions": [{"decision": "keep"}],
                        }
                    ),
                    encoding="utf-8",
                )
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                async with app.run_test() as pilot:
                    await pilot.press("r")
                    self.assertIn("Run Codex audit first", app.query_one("#event-summary", Static).render().plain)
                    await pilot.press("q")

    async def test_tui_intake_guides_prepare_when_features_are_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp()
                async with app.run_test() as pilot:
                    renderable = app.query_one("#now-playing").render()
                    self.assertIn("tonepath prepare", renderable.plain)
                    self.assertEqual(app.library_status.missing_features, 1)
                    await pilot.press("q")

    async def test_partial_library_keeps_pending_songs_out_of_requests_and_feedback(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}))
        store = TonepathStore()
        self.addCleanup(store.close)
        ready = {self.add_ready_track(store, tmp, name) for name in ("a.mp3", "b.mp3")}
        pending = self.add_track(store, tmp, "pending.mp3")
        app = TonepathApp()
        async with app.run_test() as pilot:
            self.assertIn("2 ready, 1 pending", app.query_one("#now-playing").render().plain)
            app.query_one("#prompt-input", Input).value = "focus"
            await pilot.press("enter")
            self.assertEqual({c.track.id for c in app.runner.queue}, ready)
            await pilot.press("v")
            self.assertTrue(app.runner.force_no_vocals)
            self.assertEqual({c.track.id for c in app.runner.queue}, ready)
            store.upsert_features(TrackFeatures(pending, energy=.4, bpm=90, loudness=-16))
            await pilot.press("/", "enter")
            self.assertEqual({c.track.id for c in app.runner.queue}, ready | {pending})

    async def test_tui_review_files_blocks_prompt_submit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp()
                async with app.run_test() as pilot:
                    prompt_input = app.query_one("#prompt-input", Input)
                    prompt_input.value = "我现在很烦，想半小时后进入写代码状态，不要人声"
                    await pilot.press("enter")
                    self.assertIsNone(app.runner)
                    renderable = app.query_one("#now-playing").render()
                    self.assertIn("Library is not ready", renderable.plain)
                    await pilot.press("q")

    async def test_tui_intake_guides_model_setup_when_runtime_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                track_id = self.add_track(store, tmp, "a.mp3")
                store.upsert_features(
                    TrackFeatures(
                        track_id=track_id,
                        bpm=100.0,
                        loudness=-14.0,
                        energy=0.5,
                        feature_source="test",
                        confidence="medium",
                    )
                )
                store.close()

                app = TonepathApp()
                async with app.run_test(size=(80, 36)) as pilot:
                    renderable = app.query_one("#now-playing").render()
                    self.assertIn("models setup essentia-tf", renderable.plain)
                    frame = "\n".join(strip.text for strip in app.screen._compositor.render_strips())
                    self.assertIn("models setup essentia-tf", frame)
                    self.assertNotIn("Example:", frame)
                    await pilot.press("q")

    async def test_tui_launches_session_screen_with_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                self.add_ready_track(store, tmp, "b.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch.object(MpvAdapter, "start", return_value=FakeProcess()) as start:
                    async with app.run_test() as pilot:
                        self.assertIsNotNone(app.query_one("#timeline"))
                        self.assertIn("PATH", app.timeline_text())
                        self.assertIsNotNone(app.query_one("#queue"))
                        self.assertIsNotNone(app.query_one("#why-panel"))
                        self.assertIsNotNone(app.query_one("#event-log"))
                        self.assertIsNotNone(app.query_one("#command-bar"))
                        table = app.query_one("#queue", DataTable)
                        self.assertEqual(table.row_count, 1)
                        self.assertIn(app.runner.queue[1].track.title, table.get_row_at(0)[1].plain)
                        self.assertIn("Energy", app.why_panel_text())
                        self.assertIn("Vocals", app.why_panel_text())
                        self.assertNotIn("Missing evidence: none", app.why_panel_text())
                        self.assertIn("irritated → focus", app.timeline_text())
                        self.assertIn("▶", app.timeline_renderable().plain)
                        status = app.query_one("#status-bar", Static).render().plain
                        self.assertIn("Private", status)
                        self.assertIn("AI off", status)
                        self.assertIn("Continue Path", status)
                        self.assertNotIn("Mode Continue Path", status)
                        self.assertFalse(status.startswith(" "))
                        command_bar = app.command_bar_renderable().plain
                        self.assertIn("Space", command_bar)
                        self.assertIn("Play", command_bar)
                        self.assertIn(">  Next", command_bar)
                        self.assertIn("?  Help", command_bar)
                        await pilot.press("w")
                        await pilot.press("s")
                        await pilot.press("q")
                self.assertEqual(start.call_count, 0)

    async def test_tui_evidence_uses_features_or_placeholder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                track_id = self.add_track(store, tmp, "a.mp3")
                store.upsert_features(
                    TrackFeatures(
                        track_id=track_id,
                        energy=0.42,
                        bpm=118.0,
                        loudness=-18.0,
                        feature_source="test",
                        confidence="medium",
                    )
                )
                store.close()

                app = TonepathApp("我现在很烦，想半小时后进入写代码状态，不要人声")
                async with app.run_test() as pilot:
                    self.assertRegex(app.why_panel_text(), r"Energy.*0\.42")
                    self.assertEqual(format_clock(64.9), "1:04")
                    self.assertEqual(playback_symbol("Paused"), "Ⅱ")
                    self.assertNotEqual(pulse_meter(0.5, 0), pulse_meter(0.5, 1))
                    self.assertIsNotNone(app.store)
                    track = app.store.get_track(track_id) if app.store is not None else None
                    self.assertIsNotNone(track)
                    candidate = CandidateScore(
                        track=track,
                        phase=SessionPhase("focus", 0, 600, 0.5, 0.6, 0.5, "avoid"),
                        score=1.0,
                        confidence="high",
                        reasons=("semantic risk: dramatic for low-stimulation phase", "vocalness feature supports no-vocals constraint"),
                    )
                    app.runner.queue[0] = candidate
                    self.assertTrue(app.why_panel_text().startswith("! Focus:"))
                    self.assertIn("dramatic", app.why_panel_text())
                    with patch.object(app.store, "get_features", return_value=None):
                        summary = app.why_panel_text()
                        self.assertIn("No audio measurements", summary)
                        self.assertNotIn("0.00", summary)
                    await pilot.press("q")

    async def test_tui_play_starts_playback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch.object(MpvAdapter, "start", return_value=FakeProcess()) as start:
                    async with app.run_test() as pilot:
                        await pilot.press("space")
                        await pilot.press("q")
                self.assertEqual(start.call_count, 1)

    async def test_tui_space_pauses_and_resumes_without_restarting_or_new_play(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch.object(MpvAdapter, "start", return_value=FakeProcess()) as start:
                    async with app.run_test() as pilot:
                        await pilot.press("space")
                        self.assertEqual(app.playback_status, "Playing")
                        self.mpv_commands.clear()
                        await pilot.press("space")
                        self.assertEqual(app.playback_status, "Paused")
                        self.assertEqual(self.mpv_commands, [["set_property", "pause", True]])
                        self.mpv_commands.clear()
                        await pilot.press("space")
                        self.assertEqual(app.playback_status, "Playing")
                        self.assertEqual(self.mpv_commands, [["set_property", "pause", False]])
                        self.assertEqual(start.call_count, 1)
                        await pilot.press("q")

                store = TonepathStore()
                self.assertEqual(store.conn.execute("SELECT COUNT(*) FROM plays").fetchone()[0], 1)
                store.close()

    async def test_tui_arrow_keys_seek_and_adjust_volume_without_changing_queue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                self.add_ready_track(store, tmp, "b.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch.object(MpvAdapter, "start", return_value=FakeProcess()):
                    async with app.run_test() as pilot:
                        await pilot.press("space")
                        original_queue = list(app.runner.queue) if app.runner is not None else []
                        await pilot.press("right")
                        await pilot.press("left")
                        await pilot.press("up")
                        await pilot.press("down")
                        self.assertIn(["seek", 10.0, "relative+exact"], self.mpv_commands)
                        self.assertIn(["seek", -10.0, "relative+exact"], self.mpv_commands)
                        self.assertIn(["set_property", "volume", 100.0], self.mpv_commands)
                        self.assertIn(["set_property", "volume", 95.0], self.mpv_commands)
                        self.assertEqual(app.runner.queue if app.runner is not None else [], original_queue)
                        await pilot.press("q")

                store = TonepathStore()
                self.assertEqual(store.conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0], 0)
                store.close()

    async def test_early_seeks_combine_once_when_the_track_is_ready(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            store = TonepathStore()
            self.add_ready_track(store, tmp, "a.mp3")
            store.close()
            self.mpv_properties["time-pos"] = None
            app = TonepathApp("focus")
            with patch.object(MpvAdapter, "start", return_value=FakeProcess()) as start:
                async with app.run_test() as pilot:
                    # A terminal can deliver play and several arrows in one read.
                    for key in ("space", "right", "right", "left"):
                        app.post_message(events.Key(key, " " if key == "space" else None))
                    await pilot.pause()
                    app.playback_timer.pause()
                    queue = list(app.runner.queue)
                    play_id = app.playback.current_play_id()
                    self.assertIn("+10s", app.query_one("#event-summary", Static).render().plain)
                    await pilot.press("space")
                    self.assertEqual(app.playback_status, "Paused")
                    self.assertFalse(any(cmd[0] == "seek" for cmd in self.mpv_commands))
                    self.mpv_properties["time-pos"] = 0.0
                    for _ in range(2):
                        app.poll_playback_finished()
                        await app.workers.wait_for_complete()
                        await pilot.pause()
                    seeks = [cmd for cmd in self.mpv_commands if cmd[0] == "seek"]
                    self.assertEqual(seeks, [["seek", 10.0, "relative+exact"]])
                    self.assertEqual(app.live_playback_state.position_sec, 10.0)
                    self.assertEqual(app.playback_status, "Paused")
                    self.assertEqual(app.playback.current_play_id(), play_id)
                    self.assertEqual(app.runner.queue, queue)
                    start.assert_called_once()

    async def test_loading_seek_does_not_follow_a_track_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            store = TonepathStore()
            self.add_ready_track(store, tmp, "a.mp3")
            self.add_ready_track(store, tmp, "b.mp3")
            store.close()
            self.mpv_properties["time-pos"] = None
            app = TonepathApp("focus")
            with patch.object(MpvAdapter, "start", side_effect=[FakeProcess(), FakeProcess()]):
                async with app.run_test() as pilot:
                    await pilot.press("space", "right")
                    app.playback_timer.pause()
                    self.mpv_properties["time-pos"] = 0.0
                    await pilot.press(">")
                    app.poll_playback_finished()
                    await app.workers.wait_for_complete()
                    await pilot.pause()
                    self.assertEqual(app.runner.current_index, 1)
                    self.assertEqual(app.playback_status, "Playing")
                    self.assertFalse(any(cmd[0] == "seek" for cmd in self.mpv_commands))

    async def test_rejected_seek_is_not_a_broken_playback_connection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            store = TonepathStore()
            self.add_ready_track(store, tmp, "a.mp3")
            store.close()
            app = TonepathApp("focus")
            with patch.object(MpvAdapter, "start", return_value=FakeProcess()):
                async with app.run_test() as pilot:
                    await pilot.press("space")
                    play_id = app.playback.current_play_id()
                    with patch.object(app.playback, "seek_relative", side_effect=MpvCommandError("error running command")):
                        await pilot.press("right")
                    self.assertIn("Could not seek", app.query_one("#event-summary", Static).render().plain)
                    self.assertEqual(app.playback_status, "Playing")
                    self.assertEqual(app.playback.current_play_id(), play_id)
                    await pilot.press("left")
                    self.assertEqual(app.live_playback_state.position_sec, 2.0)
                    with patch.object(app.playback, "seek_relative", side_effect=RuntimeError("IPC disconnected")):
                        await pilot.press("right")
                    self.assertEqual(app.playback_status, "Stopped")
                    self.assertIsNone(app.playback.current_play_id())

    async def test_tui_arrow_keys_do_not_control_player_while_prompt_is_focused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch.object(MpvAdapter, "start", return_value=FakeProcess()):
                    async with app.run_test() as pilot:
                        await pilot.press("space")
                        await pilot.press("/")
                        prompt_input = app.query_one("#prompt-input", Input)
                        prompt_input.value = "focus"
                        prompt_input.cursor_position = 3
                        before_controls = [
                            command for command in self.mpv_commands if command[0] in {"seek", "set_property"}
                        ]
                        await pilot.press("left")
                        await pilot.press("right")
                        await pilot.press("up")
                        await pilot.press("down")
                        after_controls = [
                            command for command in self.mpv_commands if command[0] in {"seek", "set_property"}
                        ]
                        self.assertEqual(after_controls, before_controls)
                        self.assertEqual(prompt_input.value, "focus")
                        await pilot.press("space", "p")
                        self.assertEqual(prompt_input.value, "foc pus")
                        await pilot.press("escape", "ctrl+o", "p", "space", "p")
                        self.assertEqual(app.query_one("#memory-input", TextArea).text, "p p")
                        self.assertEqual(app.playback_status, "Playing")
                        await pilot.press("ctrl+q")

    async def test_denied_background_stop_does_not_lose_control_or_start_another_player(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}):
            store = TonepathStore()
            self.add_ready_track(store, tmp, "a.mp3")
            store.set_app_state("current_mpv_pid", "4321")
            store.close()
            app = TonepathApp("focus")
            with patch("tonepath.playback.os.kill", side_effect=PermissionError) as signal, patch.object(
                MpvAdapter, "start"
            ) as start, patch.object(app, "log_event") as log:
                async with app.run_test() as pilot:
                    signal.assert_not_called()
                    for key in ("x", "space"):
                        await pilot.press(key)
                        self.assertIn("Permission denied", log.call_args.args[0])
                        self.assertEqual(app.playback.current_pid(), 4321)
                        self.assertEqual(app.playback_status, "Ready")
                    await pilot.press("ctrl+q")
                self.assertEqual(signal.call_count, 2)
                start.assert_not_called()

    async def test_tui_quit_stops_playback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch.object(MpvAdapter, "start", return_value=FakeProcess()), patch.object(
                    MpvAdapter, "stop_process"
                ) as stop:
                    async with app.run_test() as pilot:
                        await pilot.press("space")
                        await pilot.press("q")
                self.assertTrue(stop.called)

    def test_queue_changes_compare_identity_and_disambiguate_titles(self) -> None:
        track = Track(1, Path("a.mp3"), "a", 1.0, "Echo", "One", None, None, None, "mp3")
        pick = CandidateScore(track, plan_session("focus").phases[0], 1.0, "high")
        rescored = replace(pick, score=2.0)
        other = replace(pick, track=replace(track, id=2, artist="Two"))
        self.assertEqual(queue_changes([pick], [rescored], 3), {})
        self.assertEqual(queue_changes([pick], [other], 3), {3: ("Echo - One", "Echo - Two")})

    async def test_path_feedback_shows_changes_without_interrupting_playback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            store = TonepathStore()
            for name in ("One", "Two", "Three", "Four"):
                self.add_ready_track(store, tmp, name)
            store.close()
            app = TonepathApp("focus")
            with patch.object(MpvAdapter, "start", return_value=FakeProcess()) as start:
                async with app.run_test(size=(120, 36)) as pilot:
                    await pilot.press("space")
                    runner = app.runner
                    first, second, third, fourth = runner.queue
                    summary = app.query_one("#event-summary", Static)
                    table = app.query_one("#queue", DataTable)
                    with patch("tonepath.session.select_path", return_value=[third, second, fourth]) as select:
                        await pilot.press("+")
                        select.assert_called_once()
                    self.assertEqual(app.playback_status, "Playing")
                    self.assertEqual(start.call_count, 1)
                    self.assertEqual(runner.current(), first)
                    self.assertIn("2 positions changed", summary.render().plain)
                    self.assertIn("This path only", summary.render().plain)
                    self.assertIn("→", table.get_row_at(0)[0].plain)
                    self.assertNotIn("→", table.get_row_at(2)[0].plain)
                    await pilot.press("e")
                    frame = "\n".join(row.text for row in app.screen._compositor.render_strips())
                    self.assertIn(f"02  {second.track.title} → {third.track.title}", frame)
                    self.assertIn(f"03  {third.track.title} → {second.track.title}", frame)
                    await pilot.press("escape")
                    with patch("tonepath.session.select_path", return_value=[third, second, fourth]):
                        await pilot.press("v")
                    self.assertIn("Same track order", summary.render().plain)
                    self.assertNotIn("→", table.get_row_at(0)[0].plain)
                    await pilot.press("e")
                    frame = "\n".join(row.text for row in app.screen._compositor.render_strips())
                    self.assertIn("Avoid vocals · Same track order", frame)
                    await pilot.press("escape")
                    with patch("tonepath.session.select_path", return_value=[second, third, fourth]):
                        await pilot.press("s")
                    self.assertEqual(app.runner.current(), second)
                    self.assertIn("Skipped · 2 positions changed", summary.render().plain)
                    self.assertIn("03  →", table.get_row_at(0)[0].plain)
                    self.assertEqual(app.playback_status, "Playing")
                    await pilot.press("ctrl+q")

    async def test_feedback_handles_shorter_queue_failure_and_last_song(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            store = TonepathStore()
            for name in ("First", "Second", "Third"):
                self.add_ready_track(store, tmp, name)
            store.close()
            app = TonepathApp("focus")
            async with app.run_test(size=(80, 24)) as pilot:
                summary = app.query_one("#event-summary", Static)
                original = list(app.runner.queue)
                with patch.object(app.store, "replace_session_queue", side_effect=RuntimeError("write failed")):
                    await pilot.press("-")
                self.assertIn("write failed", summary.render().plain)
                self.assertEqual(original, app.runner.queue)
                with patch("tonepath.session.select_path", return_value=[original[1]]):
                    await pilot.press("-")
                self.assertIn("1 position changed", summary.render().plain)
                await pilot.press("e")
                frame = "\n".join(row.text for row in app.screen._compositor.render_strips())
                self.assertIn(f"03  {original[2].track.title} → Removed", frame)
                await pilot.press("escape", ">", "v")
                self.assertIn("No tracks left", summary.render().plain)
                self.assertEqual(app.runner.current(), original[1])

    async def test_tui_skip_replaces_playback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                self.add_ready_track(store, tmp, "b.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch.object(MpvAdapter, "start", return_value=FakeProcess()) as start, patch.object(
                    MpvAdapter, "stop_process"
                ) as stop:
                    async with app.run_test() as pilot:
                        await pilot.press("space")
                        await pilot.press("s")
                        summary = app.query_one("#event-summary", Static).render().plain
                        self.assertIn("Skipped", summary)
                        self.assertIn("Same track order", summary)
                        self.assertNotIn("profile suggest", summary)
                        await pilot.press("q")
                self.assertGreaterEqual(start.call_count, 2)
                self.assertTrue(stop.called)

    async def test_skip_while_paused_and_at_end_releases_the_old_player(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}):
            store = TonepathStore()
            self.add_ready_track(store, tmp, "a.mp3")
            self.add_ready_track(store, tmp, "b.mp3")
            store.close()
            app = TonepathApp("focus")
            with patch.object(MpvAdapter, "start", side_effect=[FakeProcess(), FakeProcess(), FakeProcess()]) as start:
                async with app.run_test() as pilot:
                    await pilot.press("space", "space", "s")
                    self.assertEqual(app.playback_status, "Ready")
                    self.assertIsNone(app.playback.process)
                    await pilot.press("space")
                    self.assertEqual(start.call_args.args[0], [app.runner.current().track.path])
                    self.assertFalse(app.live_playback_state.paused)
                    await pilot.press("s", "s")
                    self.assertIsNone(app.runner.current())
                    self.assertEqual(app.playback_status, "Finished")
                    self.assertIn("End of path", app.now_playing_text())
                    self.assertIn("Skipped", app.now_playing_text())
                    self.assertNotIn("Path complete", app.now_playing_text())
                    self.assertNotIn("▶", app.timeline_text())
                    self.assertIn("○ " + app.runner.queue[-1].phase.label.capitalize(), app.timeline_text())
                    self.assertNotIn("Choose a path", app.why_panel_text())
                    self.assertNotIn("Like", app.command_bar_renderable().plain)
                    await pilot.press("w")
                    self.assertIn(app.runner.queue[-1].track.title, app.why_panel_text())
                    self.assertIsNone(app.playback.process)
                    await pilot.press("space")
                    self.assertEqual(app.runner.current_index, 0)
                    self.assertFalse(app.live_playback_state.paused)
                    self.assertEqual(app.playback_status, "Playing")
                    self.assertEqual(len(app.store.session_feedback_rows(app.runner.session_id)), 2)

    async def test_tui_next_and_previous_do_not_record_feedback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                self.add_ready_track(store, tmp, "b.mp3")
                self.add_ready_track(store, tmp, "c.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                async with app.run_test() as pilot:
                    self.assertIsNotNone(app.runner)
                    before = app.runner.current() if app.runner is not None else None
                    await pilot.press(">")
                    after_next = app.runner.current() if app.runner is not None else None
                    await pilot.press("<")
                    after_previous = app.runner.current() if app.runner is not None else None
                    await pilot.press("q")

                store = TonepathStore()
                feedback_rows = store.conn.execute("SELECT COUNT(*) AS count FROM feedback").fetchone()["count"]
                store.close()
                self.assertIsNotNone(before)
                self.assertIsNotNone(after_next)
                self.assertIsNotNone(after_previous)
                self.assertNotEqual(before.track.id, after_next.track.id)
                self.assertEqual(before.track.id, after_previous.track.id)
                self.assertEqual(feedback_rows, 0)

    async def test_tui_next_replaces_playback_without_feedback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                self.add_ready_track(store, tmp, "b.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch.object(MpvAdapter, "start", return_value=FakeProcess()) as start, patch.object(
                    MpvAdapter, "stop_process"
                ) as stop:
                    async with app.run_test() as pilot:
                        await pilot.press("space")
                        await pilot.press(">")
                        await pilot.press("q")

                store = TonepathStore()
                feedback_rows = store.conn.execute("SELECT COUNT(*) AS count FROM feedback").fetchone()["count"]
                store.close()
                self.assertGreaterEqual(start.call_count, 2)
                self.assertTrue(stop.called)
                self.assertEqual(feedback_rows, 0)

    async def test_tui_playback_mode_cycles_and_help_toggles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                async with app.run_test() as pilot:
                    self.assertEqual(app.playback_mode, "Continue Path")
                    for mode in ("Manual", "Repeat One", "Repeat Path", "Continue Path"):
                        await pilot.press("m")
                        self.assertEqual(app.playback_mode, mode)
                    await pilot.press("?")
                    self.assertEqual(app.right_panel, "help")
                    self.assertIn("Playback", app.why_panel_text())
                    self.assertIn("Feedback", app.why_panel_text())
                    self.assertIn("Tools", app.why_panel_text())
                    self.assertIn("Theme", app.why_panel_text())
                    self.assertIn("cycle Warmline", app.why_panel_text())
                    self.assertIn("Solarized", app.why_panel_text())
                    self.assertIn("Catppuccin", app.why_panel_text())
                    self.assertIn("Dracula", app.why_panel_text())
                    self.assertIn("Jukebox", app.why_panel_text())
                    self.assertIn("next track, no feedback", app.why_panel_text())
                    self.assertIn("finish prompt editing", app.why_panel_text())
                    self.assertIn("quit when prompt is not focused", app.why_panel_text())
                    self.assertIn("quit anytime", app.why_panel_text())
                    with patch.object(app, "log_event") as log_event:
                        await pilot.press("e")
                        self.assertTrue(app.events_expanded)
                    log_event.assert_not_called()
                    await pilot.press("q")

    async def test_tui_memory_shortcut_is_distinct_from_playback_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                async with app.run_test() as pilot:
                    self.assertEqual(app.playback_mode, "Continue Path")
                    self.assertEqual(app.right_panel, "why")

                    await pilot.press("m")
                    self.assertEqual(app.playback_mode, "Manual")
                    self.assertEqual(app.right_panel, "why")

                    await pilot.press("ctrl+o")
                    self.assertEqual(app.playback_mode, "Manual")
                    self.assertEqual(app.right_panel, "memory")

                    command_bar = app.command_bar_renderable().plain
                    self.assertIn("Ctrl+O", command_bar)
                    self.assertIn("Memory", command_bar)

                    app.action_toggle_help()
                    help_text = app.why_panel_text()
                    self.assertIn("Ctrl+O", help_text)
                    self.assertIn("letter o", help_text)
                    self.assertIn("memory notes panel", help_text)
                    self.assertIn("Ctrl+P", help_text)
                    self.assertIn("Ctrl+G", help_text)
                    self.assertNotIn("P          show memory profile", help_text)
                    self.assertNotIn("G          generate memory suggestions", help_text)
                    await pilot.press("ctrl+q")

    async def test_tui_ai_assist_panel_is_read_only_and_redacted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(
                os.environ,
                {"TONEPATH_HOME": str(home), "TONEPATH_LLM_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "secret-token"},
                clear=True,
            ):
                config.write_config(config.preset_config("smart", send_to_llm=True))
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()
                before = config.render_config(config.load_config())

                app = TonepathApp()
                async with app.run_test() as pilot:
                    app.query_one("#prompt-input", Input).blur()
                    await pilot.press("i")
                    panel = app.why_panel_text()
                    self.assertEqual(app.right_panel, "ai_assist")
                    self.assertIn("AI Assist", panel)
                    self.assertIn("Status: AI Assist Ready: deepseek", panel)
                    self.assertIn("Request: deepseek · Memory: on request", panel)
                    self.assertNotIn("secret-token", panel)
                    self.assertIn("AI deepseek", app.query_one("#status-bar", Static).render().plain)
                    await pilot.press("q")

                after = config.render_config(config.load_config())
                self.assertEqual(before, after)

    async def test_custom_ai_only_runs_for_requested_memory_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "TONEPATH_HOME": tmp, "TONEPATH_LLM_PROVIDER": "qwen", "QWEN_API_KEY": "private-value",
        }, clear=True), patch(
            "tonepath.tui.consolidate_memory_with_llm", return_value="# Profile"
        ) as summarize:
            store = TonepathStore()
            self.add_ready_track(store, tmp, "a.mp3")
            store.close()
            config.write_config(config.preset_config("custom", music_dir=Path(tmp), send_to_llm=True))
            app = TonepathApp()
            async with app.run_test(size=(124, 38)) as pilot:
                await pilot.press(*"focus", "enter", "escape", "i")
                self.assertIsNotNone(app.runner)
                self.assertIn("Memory AI", app.status_renderable().plain)
                panel = app.why_panel_text()
                self.assertIn("Request: local", panel)
                self.assertIn("Memory: on request", panel)
                self.assertIn("environment override", panel)
                self.assertNotIn("private-value", panel)
                await pilot.press("escape", "c")
                review = app.screen.query_one("#setup-details", Static).render().plain
                self.assertIn("Qwen ready", review)
                self.assertIn("Request: local", review)
                await pilot.press("escape", "ctrl+o", "a", "ctrl+s")
                summarize.assert_not_called()
                await pilot.press("ctrl+enter")
                await self.wait_for_memory_idle(app, pilot)
                summarize.assert_called_once()
                self.assertEqual(summarize.call_args.kwargs["provider"], "qwen")
                self.parse_prompt.assert_not_called()

    async def test_tui_memory_panel_toggle_preserves_draft(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp()
                async with app.run_test() as pilot:
                    await pilot.press("ctrl+o")
                    memory_input = app.query_one("#memory-input", TextArea)
                    self.assertEqual(app.right_panel, "memory")
                    self.assertTrue(memory_input.display)
                    self.assertEqual(memory_input.border_title, "Memory")
                    self.assertIn("private note", str(memory_input.placeholder))
                    self.assertIn("可以写吐槽", str(memory_input.placeholder))
                    memory_input.load_text("最近写代码时不想听人声")
                    await pilot.press("ctrl+o")
                    self.assertEqual(app.right_panel, "why")
                    await pilot.press("ctrl+o")
                    self.assertEqual(app.query_one("#memory-input", TextArea).text, "最近写代码时不想听人声")
                    await pilot.press("ctrl+q")

    async def test_tui_memory_panel_switch_preserves_latest_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp()
                async with app.run_test() as pilot:
                    await pilot.press("ctrl+o")
                    app.query_one("#memory-input", TextArea).load_text("draft typed before switching panels")
                    app.right_panel = "memory_profile"
                    app.refresh_session_view()
                    await pilot.press("ctrl+o")
                    self.assertEqual(app.query_one("#memory-input", TextArea).text, "draft typed before switching panels")
                    await pilot.press("ctrl+q")

    async def test_tui_memory_save_writes_log_without_profile_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp()
                async with app.run_test() as pilot:
                    app.action_toggle_memory()
                    app.query_one("#memory-input", TextArea).load_text("树洞：写代码时人声会让我更乱")
                    app.action_save_memory()
                    self.assertTrue(memory_log_path().exists())
                    self.assertIn("写代码", memory_log_path().read_text(encoding="utf-8"))
                    self.assertEqual(app.query_one("#memory-input", TextArea).text, "")
                    self.assertIn("Memory saved locally", app.memory_status_message)
                    await pilot.press("ctrl+q")

                store = TonepathStore()
                try:
                    summary = store.profile_summary()
                finally:
                    store.close()
                self.assertEqual(summary["feedback"], 0)
                self.assertEqual(summary["sessions"], 0)
                self.assertEqual(summary["profile_rules"], 0)

    async def test_memory_draft_and_ai_errors_stay_with_their_panel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            config.write_config(config.preset_config("private"))
            save_suggestions({"run_id": "saved"}, [
                {"scope": "focus", "rule_type": "prefer_lower_energy", "rationale": "Keep it calm."}
            ], "deterministic")
            app = TonepathApp()
            async with app.run_test(size=(80, 24)) as pilot:
                await pilot.press("ctrl+o", "a")
                editor = app.query_one("#memory-input", TextArea)
                notice = app.query_one("#memory-notice", Static)
                self.assertIn("Unsaved", str(editor.border_subtitle))
                await pilot.press("ctrl+s")
                self.assertIn("saved locally", notice.render().plain)
                await pilot.press("b", "ctrl+g")
                self.assertNotIn("saved locally", notice.render().plain)
                self.assertNotIn("No pending", notice.render().plain)
                await pilot.press("g")
                self.assertIn("AI Assist", notice.render().plain)
                self.assertTrue(notice.display)
                self.assertEqual(len(app.memory_suggestions), 1)
                self.assertIn("Keep it calm", app.query_one("#preference-detail", Static).render().plain)
                await pilot.press("ctrl+o")
                self.assertEqual(editor.text, "b")
                self.assertIn("Unsaved", str(editor.border_subtitle))
                self.assertNotIn("AI Assist", notice.render().plain)
                self.assertEqual(json.loads(memory_log_path().read_text())["body"], "a")
                self.assertEqual(app.store.list_profile_rules(), [])

    async def test_profile_edit_wins_while_memory_worker_runs(self) -> None:
        def edit(_evidence: dict[str, object], *, provider: str) -> str:
            memory_profile_path().write_text("# Edited")
            return "# Obsolete"

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            config.write_config(config.preset_config("custom", send_to_llm=True))
            app = TonepathApp()
            with patch.dict(os.environ, DEEPSEEK_API_KEY="test"), patch(
                "tonepath.tui.consolidate_memory_with_llm", side_effect=edit
            ):
                async with app.run_test() as pilot:
                    await pilot.press("ctrl+o", "a", "ctrl+enter")
                    await self.wait_for_memory_idle(app, pilot)
                    self.assertIn("Discarded", app.memory_status_message)
                    self.assertIn("Ctrl+Enter", app.memory_status_message)
                    await pilot.press("ctrl+p")
                    self.assertIn("Edited", app.query_one("#memory-profile", Static).render().plain)

    async def test_personalization_reset_during_generation_clears_stale_choices(self) -> None:
        def reset(_evidence: dict[str, object], *, provider: str) -> list[dict[str, object]]:
            self.assertFalse(execute_privacy_delete(plan_privacy_delete(("personalization",))).failed)
            return []

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            config.write_config(config.preset_config("custom", send_to_llm=True))
            save_suggestions({"run_id": "local"}, [
                {"scope": "focus", "rule_type": "prefer_lower_energy", "rationale": "Keep it calm."}
            ], "deterministic")
            app = TonepathApp()
            with patch.dict(os.environ, DEEPSEEK_API_KEY="test"), patch(
                "tonepath.tui.memory_suggestions_from_llm", side_effect=reset
            ):
                async with app.run_test() as pilot:
                    await pilot.press("ctrl+g")
                    table = app.query_one("#memory-suggestions", DataTable)
                    self.assertEqual(len(app.memory_suggestions), 1)
                    await pilot.press("g")
                    await self.wait_for_memory_idle(app, pilot)
                    self.assertIn("Discarded", app.query_one("#memory-notice", Static).render().plain)
                    self.assertIn("No pending suggestions", table.get_row_at(0)[0].plain)
                    self.assertTrue(app.query_one("#apply-suggestion").disabled)
                    self.assertEqual(app.memory_suggestions, [])

    async def test_suggestion_failure_is_visible_without_replacing_local_choices(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            config.write_config(config.preset_config("custom", send_to_llm=True))
            save_suggestions({"run_id": "local"}, [
                {"scope": "focus", "rule_type": "prefer_lower_energy", "rationale": "Keep it calm. " * 12}
            ], "deterministic")
            app = TonepathApp()
            with patch.dict(os.environ, DEEPSEEK_API_KEY="test"), patch(
                "tonepath.tui.memory_suggestions_from_llm", side_effect=RuntimeError("Provider offline")
            ):
                async with app.run_test(size=(104, 24)) as pilot:
                    await pilot.press("ctrl+g", "g")
                    await self.wait_for_memory_idle(app, pilot)
                    await pilot.pause()
                    table = app.query_one("#memory-suggestions", DataTable)
                    self.assertGreater(table.scrollable_content_region.height, 0)
                    self.assertLessEqual(app.query_one("#preference-actions").region.bottom, app.query_one("#event-log").region.y)
                    notice = app.query_one("#memory-notice", Static)
                    self.assertTrue(notice.display)
                    self.assertIn("Provider offline", notice.render().plain)
                    self.assertEqual(len(app.memory_suggestions), 1)
                    self.assertEqual(app.store.list_profile_rules(), [])
                    await pilot.press("ctrl+p")
                    self.assertFalse(notice.display)
                    self.assertIn("No summary", app.query_one("#memory-profile", Static).render().plain)

    async def test_tui_memory_save_and_learn_updates_profile_when_ai_ready(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            env = {"TONEPATH_HOME": str(home), "TONEPATH_LLM_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "secret"}
            with patch.dict(os.environ, env, clear=True):
                config.write_config(config.preset_config("smart", send_to_llm=True))
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                self.add_ready_track(store, tmp, "b.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch("tonepath.tui.consolidate_memory_with_llm", return_value="# Tonepath Memory Profile\n\nPrefers low vocals while coding.\n"):
                    async with app.run_test() as pilot:
                        before_queue = [candidate.track.id for candidate in app.runner.queue] if app.runner is not None else []
                        app.action_toggle_memory()
                        app.query_one("#memory-input", TextArea).load_text("Coding needs low vocals and low stimulation.")
                        app.action_save_and_learn_memory()
                        await self.wait_for_memory_idle(app, pilot)
                        after_queue = [candidate.track.id for candidate in app.runner.queue] if app.runner is not None else []
                        self.assertEqual(before_queue, after_queue)
                        self.assertTrue(memory_profile_path().exists())
                        self.assertIn("low vocals", memory_profile_path().read_text(encoding="utf-8"))
                        self.assertIn("Memory profile updated", app.memory_status_message)
                        await pilot.press("q")

    async def test_tui_memory_save_and_learn_saves_log_when_ai_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}, clear=True):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp()
                async with app.run_test() as pilot:
                    app.action_toggle_memory()
                    app.query_one("#memory-input", TextArea).load_text("Save this even if AI is off.")
                    app.action_save_and_learn_memory()
                    self.assertTrue(memory_log_path().exists())
                    self.assertFalse(memory_profile_path().exists())
                    self.assertIn("AI Assist is not ready", app.memory_status_message)
                    self.assertIn("AI Assist is not ready", app.query_one("#memory-notice", Static).render().plain)
                    await pilot.press("ctrl+q")

    async def test_tui_memory_learn_stops_when_nonempty_draft_fails_to_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            env = {"TONEPATH_HOME": str(home), "TONEPATH_LLM_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "secret"}
            with patch.dict(os.environ, env, clear=True):
                config.write_config(config.preset_config("smart", send_to_llm=True))
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp()
                async with app.run_test() as pilot:
                    app.action_toggle_memory()
                    app.query_one("#memory-input", TextArea).load_text("this should not learn when save fails")
                    with patch("tonepath.tui.add_memory_log", side_effect=OSError("disk full")), patch.object(app, "start_memory_worker") as worker:
                        app.action_save_and_learn_memory()
                    worker.assert_not_called()
                    self.assertIn("disk full", app.memory_status_message)
                    self.assertIn("disk full", app.query_one("#memory-notice", Static).render().plain)
                    self.assertIn("Unsaved", str(app.query_one("#memory-input", TextArea).border_subtitle))
                    await pilot.press("ctrl+q")

    async def test_tui_memory_learn_allows_empty_draft_with_existing_logs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            env = {"TONEPATH_HOME": str(home), "TONEPATH_LLM_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "secret"}
            with patch.dict(os.environ, env, clear=True):
                config.write_config(config.preset_config("smart", send_to_llm=True))
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()
                memory_log_path().parent.mkdir(parents=True, exist_ok=True)
                memory_log_path().write_text(
                    '{"body":"existing saved memory","created_at":"2026-01-01T00:00:00+00:00","id":"mem-000001","sequence":1,"source":"test"}\n',
                    encoding="utf-8",
                )

                app = TonepathApp()
                with patch("tonepath.tui.consolidate_memory_with_llm", return_value="# Tonepath Memory Profile\n\nExisting saved memory.\n"):
                    async with app.run_test() as pilot:
                        app.action_toggle_memory()
                        self.assertEqual(app.query_one("#memory-input", TextArea).text, "")
                        app.action_save_and_learn_memory()
                        await self.wait_for_memory_idle(app, pilot)
                        self.assertTrue(memory_profile_path().exists())
                        self.assertIn("Memory profile updated", app.memory_status_message)
                        await pilot.press("ctrl+q")

    async def test_tui_memory_learn_runs_in_background(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            env = {"TONEPATH_HOME": str(home), "TONEPATH_LLM_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "secret"}
            with patch.dict(os.environ, env, clear=True):
                config.write_config(config.preset_config("smart", send_to_llm=True))
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                self.add_ready_track(store, tmp, "b.mp3")
                store.close()
                started = threading.Event()
                release = threading.Event()

                def slow_consolidate(_evidence: dict[str, object], *, provider: str) -> str:
                    started.set()
                    release.wait(2)
                    return "# Tonepath Memory Profile\n\nKeep coding calm.\n"

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch("tonepath.tui.consolidate_memory_with_llm", side_effect=slow_consolidate):
                    async with app.run_test() as pilot:
                        app.action_toggle_memory()
                        app.query_one("#memory-input", TextArea).load_text("Long memory update should not block playback controls.")
                        app.action_save_and_learn_memory()
                        for _ in range(40):
                            if started.is_set():
                                break
                            await pilot.pause(0.05)
                        self.assertTrue(started.is_set())
                        self.assertTrue(app.memory_busy)
                        self.assertIn("background", app.memory_status_message)
                        await pilot.press("ctrl+o")
                        self.assertEqual(app.right_panel, "why")
                        await pilot.press("m")
                        self.assertEqual(app.playback_mode, "Manual")
                        release.set()
                        await self.wait_for_memory_idle(app, pilot)
                        self.assertIn("Memory profile updated", app.memory_status_message)
                        await pilot.press("q")

    async def test_tui_memory_profile_does_not_clear_draft(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                memory_profile_path().parent.mkdir(parents=True)
                memory_profile_path().write_text(
                    "# Tonepath Memory Profile\n\n" + "Keep coding calm.\n" * 24 + "## Last Consolidated Sequence: 1\n",
                    encoding="utf-8",
                )
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp()
                async with app.run_test(size=(80, 24)) as pilot:
                    await pilot.press("ctrl+o")
                    app.query_one("#memory-input", TextArea).load_text("draft survives")
                    await pilot.press("ctrl+p")
                    self.assertEqual(app.right_panel, "memory_profile")
                    profile = app.query_one("#memory-profile", Static).render().plain
                    self.assertIn("Keep coding calm", profile)
                    self.assertNotIn("Last Consolidated", profile)
                    await pilot.press("pagedown")
                    self.assertGreater(app.query_one("#profile-scroll").scroll_y, 0)
                    await pilot.press("ctrl+o")
                    self.assertEqual(app.query_one("#memory-input", TextArea).text, "draft survives")
                    await pilot.press("ctrl+q")

    async def test_tui_memory_suggestions_apply_for_future_requests_only(self) -> None:
        suggestion = {
            "suggestion_id": "focus-low-vocal",
            "scope": "focus",
            "rule_type": "prefer_lower_vocalness",
            "target": "vocalness",
            "threshold": 0.35,
            "weight": 0.6,
            "confidence": "medium",
            "rationale": "Writing memory prefers low-vocal music.",
            "evidence_count": 2,
        }
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            env = {"TONEPATH_HOME": str(home), "TONEPATH_LLM_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "secret"}
            with patch.dict(os.environ, env, clear=True):
                config.write_config(config.preset_config("smart", send_to_llm=True))
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                self.add_ready_track(store, tmp, "b.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch("tonepath.tui.memory_suggestions_from_llm", return_value=[suggestion]) as generate:
                    async with app.run_test() as pilot:
                        before_queue = [candidate.track.id for candidate in app.runner.queue] if app.runner is not None else []
                        await pilot.press("ctrl+g")
                        await pilot.pause()
                        generate.assert_not_called()
                        self.assertFalse(app.memory_busy)
                        await pilot.press("g")
                        await self.wait_for_memory_idle(app, pilot)
                        self.assertEqual(app.right_panel, "memory_suggestions")
                        self.assertTrue(app.memory_suggestions)
                        self.assertTrue(app.query_one("#memory-suggestions", DataTable).has_focus)
                        await pilot.press("enter")
                        await pilot.pause()
                        after_queue = [candidate.track.id for candidate in app.runner.queue] if app.runner is not None else []
                        self.assertEqual(before_queue, after_queue)
                        self.assertIn("future requests", app.memory_status_message)
                        await pilot.press("q")

                store = TonepathStore()
                try:
                    self.assertEqual(store.profile_summary()["profile_rules"], 1)
                finally:
                    store.close()

    async def test_tui_request_worker_preserves_new_prompt_draft_and_focus(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            env = {"TONEPATH_HOME": str(home), "TONEPATH_LLM_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "secret"}
            with patch.dict(os.environ, env, clear=True):
                config.write_config(config.preset_config("smart", music_dir=Path(tmp), send_to_llm=True))
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                self.add_ready_track(store, tmp, "b.mp3")
                store.close()
                started = threading.Event()
                release = threading.Event()

                def slow_plan(prompt: str, _settings: config.TonepathConfig) -> tuple[object, str]:
                    started.set()
                    release.wait(2)
                    return plan_session(prompt), "LLM intent: test"

                app = TonepathApp()
                with patch("tonepath.tui.smart_plan_session", side_effect=slow_plan):
                    async with app.run_test() as pilot:
                        prompt_input = app.query_one("#prompt-input", Input)
                        prompt_input.value = "first request"
                        await pilot.press("enter")
                        for _ in range(40):
                            if started.is_set():
                                break
                            await pilot.pause(0.05)
                        self.assertTrue(started.is_set())

                        prompt_input.focus()
                        await pilot.press("end", *(["backspace"] * len("first request")))
                        await pilot.press(*list("second request"))
                        self.assertEqual(prompt_input.value, "second request")

                        release.set()
                        for _ in range(80):
                            if not app.request_busy:
                                break
                            await pilot.pause(0.05)

                        self.assertFalse(app.request_busy)
                        self.assertIsNotNone(app.runner)
                        self.assertEqual(app.runner.active_plan().request.prompt, "first request")
                        self.assertEqual(prompt_input.value, "second request")
                        self.assertTrue(prompt_input.has_focus)
                        await pilot.press("ctrl+q")

    async def test_tui_request_worker_focuses_player_when_prompt_is_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            env = {"TONEPATH_HOME": str(home), "TONEPATH_LLM_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "secret"}
            with patch.dict(os.environ, env, clear=True):
                config.write_config(config.preset_config("smart", music_dir=Path(tmp), send_to_llm=True))
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp()
                with patch("tonepath.tui.smart_plan_session", return_value=(plan_session("focus 30m"), "LLM intent: test")):
                    async with app.run_test() as pilot:
                        prompt_input = app.query_one("#prompt-input", Input)
                        prompt_input.value = "focus 30m"
                        await pilot.press("enter")
                        for _ in range(80):
                            if not app.request_busy:
                                break
                            await pilot.pause(0.05)

                        self.assertTrue(app.query_one("#queue", DataTable).has_focus)
                        await pilot.press("ctrl+q")

    async def test_tui_full_screen_tools_do_not_stack(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                config.write_config(config.preset_config("private", music_dir=Path(tmp)))
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp()
                async with app.run_test() as pilot:
                    app.query_one("#prompt-input", Input).blur()
                    await pilot.press("c")
                    await pilot.pause()
                    setup_screen = app.screen
                    stack_size = len(app.screen_stack)

                    await pilot.press("d", "h", "ctrl+l")
                    await pilot.pause()

                    self.assertIs(app.screen, setup_screen)
                    self.assertEqual(len(app.screen_stack), stack_size)
                    await pilot.press("escape")

    async def test_full_screen_tools_do_not_pass_keys_to_player(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            store = TonepathStore()
            self.add_ready_track(store, tmp, "a.mp3")
            self.add_ready_track(store, tmp, "b.mp3")
            store.close()
            app = TonepathApp("focus")
            async with app.run_test() as pilot:
                runner = app.runner
                queue = list(runner.queue)
                for key in ("ctrl+l", "c", "d", "h"):
                    with self.subTest(key=key):
                        await pilot.press(key)
                        self.assertEqual(len(app.screen_stack), 2)
                        await pilot.press("l", "u", "s", "m", "ctrl+o")
                        self.assertEqual(app.store.list_track_reactions(), [])
                        self.assertEqual(app.store.session_feedback_rows(runner.session_id), [])
                        self.assertIs(app.runner, runner)
                        self.assertEqual(runner.queue, queue)
                        self.assertEqual(app.playback_mode, "Continue Path")
                        self.assertEqual(app.right_panel, "why")
                    await pilot.press("escape")

    async def test_typing_immediately_after_opening_memory_stays_in_editor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            store = TonepathStore()
            self.add_ready_track(store, tmp, "a.mp3")
            store.close()
            app = TonepathApp("focus")
            async with app.run_test() as pilot:
                # One terminal read can deliver the shortcut and text without a refresh.
                app.post_message(events.Key("ctrl+o", None))
                for letter in "lums":
                    app.post_message(events.Key(letter, letter))
                await pilot.pause()
                self.assertEqual(app.query_one("#memory-input", TextArea).text, "lums")
                self.assertEqual(app.store.list_track_reactions(), [])
                await pilot.press("ctrl+o", "ctrl+l", "escape", "m")
                self.assertEqual(app.playback_mode, "Manual")
                await pilot.press("ctrl+o")
                self.assertEqual(app.query_one("#memory-input", TextArea).text, "lums")

    async def test_request_shortcuts_capture_immediate_typing_but_are_text_in_editors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            store = TonepathStore()
            self.add_ready_track(store, tmp, "a.mp3")
            store.close()
            app = TonepathApp("focus")
            async with app.run_test() as pilot:
                prompt = app.query_one("#prompt-input", Input)
                for key, character in (("slash", "/"), ("n", "n")):
                    app.post_message(events.Key(key, character))
                    for letter in "lums":
                        app.post_message(events.Key(letter, letter))
                    await pilot.pause()
                    self.assertIn("lums", prompt.value)
                    self.assertEqual(app.playback_mode, "Continue Path")
                    self.assertEqual(app.store.list_track_reactions(), [])
                    await pilot.press("escape")
                await pilot.press("/", "end", "n")
                app.post_message(events.Key("slash", "/"))
                await pilot.pause()
                self.assertEqual(prompt.value, "lumsn/")
                await pilot.press("ctrl+o", "n")
                app.post_message(events.Key("slash", "/"))
                await pilot.pause()
                self.assertEqual(app.query_one("#memory-input", TextArea).text, "n/")

    async def test_memory_save_follows_buffered_typing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            config.write_config(config.preset_config("private"))
            app = TonepathApp()
            async with app.run_test() as pilot:
                await pilot.press("ctrl+o")
                for note, shortcut in (("abc", "ctrl+s"), ("xyz", "ctrl+enter")):
                    for letter in note:
                        app.post_message(events.Key(letter, letter))
                    app.post_message(events.Key(shortcut, None))
                    await pilot.pause()
                    self.assertEqual(app.query_one("#memory-input", TextArea).text, "")
                logs = memory_log_path().read_text().splitlines()
                self.assertEqual([json.loads(row)["body"] for row in logs], ["abc", "xyz"])

    async def test_only_memory_editor_can_save_or_learn_a_draft(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            store = TonepathStore()
            self.add_ready_track(store, tmp, "a.mp3")
            store.close()
            app = TonepathApp("focus")
            async with app.run_test() as pilot:
                await pilot.press("ctrl+o", "a", "b", "ctrl+o")
                with patch.object(app, "start_memory_worker") as start:
                    await pilot.press("ctrl+l", "ctrl+s", "ctrl+enter", "escape")
                    await pilot.press("ctrl+s", "ctrl+enter")
                    await pilot.press("ctrl+o", "ctrl+l", "ctrl+s", "ctrl+enter", "escape")
                    app.query_one("#prompt-input", Input).focus()
                    await pilot.press("ctrl+s", "ctrl+enter")
                    bar = app.query_one("#command-bar", Static)
                    self.assertNotIn("Ctrl+Enter", bar.render().plain)
                    start.assert_not_called()
                    self.assertFalse(memory_log_path().exists())
                    editor = app.query_one("#memory-input", TextArea)
                    self.assertEqual(editor.text, "ab")
                    editor.focus()
                    await pilot.press("ctrl+s")
                    self.assertIn("AI summary", bar.render().plain)
                    self.assertEqual(json.loads(memory_log_path().read_text())["body"], "ab")
                    await pilot.press("ctrl+enter")
                    start.assert_called_once()

    async def test_tui_memory_suggestions_do_not_start_duplicate_workers(self) -> None:
        suggestion = {
            "suggestion_id": "focus-low-vocal",
            "scope": "focus",
            "rule_type": "prefer_lower_vocalness",
            "target": "vocalness",
            "threshold": 0.35,
            "weight": 0.6,
            "confidence": "medium",
            "rationale": "Writing memory prefers low-vocal music.",
            "evidence_count": 2,
        }
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            env = {"TONEPATH_HOME": str(home), "TONEPATH_LLM_PROVIDER": "deepseek", "DEEPSEEK_API_KEY": "secret"}
            with patch.dict(os.environ, env, clear=True):
                config.write_config(config.preset_config("smart", send_to_llm=True))
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                self.add_ready_track(store, tmp, "b.mp3")
                store.close()
                started = threading.Event()
                release = threading.Event()
                call_count = 0

                def slow_suggestions(_evidence: dict[str, object], *, provider: str) -> list[dict[str, object]]:
                    nonlocal call_count
                    call_count += 1
                    started.set()
                    release.wait(2)
                    return [suggestion]

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch("tonepath.tui.memory_suggestions_from_llm", side_effect=slow_suggestions):
                    async with app.run_test() as pilot:
                        await pilot.press("ctrl+g", "g")
                        for _ in range(40):
                            if started.is_set():
                                break
                            await pilot.pause(0.05)
                        self.assertTrue(started.is_set())
                        await pilot.press("g")
                        self.assertEqual(call_count, 1)
                        self.assertIn("already running", app.memory_status_message)
                        await pilot.press("m")
                        self.assertEqual(app.playback_mode, "Manual")
                        await pilot.press("ctrl+o", "a")
                        release.set()
                        await self.wait_for_memory_idle(app, pilot)
                        self.assertEqual(call_count, 1)
                        self.assertTrue(app.memory_suggestions)
                        await pilot.press("b")
                        self.assertEqual(app.query_one("#memory-input", TextArea).text, "ab")
                        self.assertFalse(app.query_one("#memory-notice").display)
                        await pilot.press("ctrl+q")

    async def test_default_path_stops_at_end_and_replays_the_same_queue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            store = TonepathStore()
            for name in ("first.mp3", "second.mp3"):
                self.add_ready_track(store, tmp, name)
            store.close()
            app = TonepathApp("focus")
            with patch.object(MpvAdapter, "start", side_effect=lambda *args, **kwargs: FakeProcess()) as start:
                async with app.run_test(size=(80, 24)) as pilot:
                    runner = app.runner
                    paths = [item.track.path for item in runner.queue]
                    self.assertEqual(len(paths), 2)
                    start.assert_not_called()
                    await pilot.press("space")
                    for path in paths:
                        self.assertEqual(start.call_args.args[0], [path])
                        app.playback.process.returncode = 0
                        app.poll_playback_finished()
                    app.poll_playback_finished()
                    self.assertEqual(start.call_count, 2)
                    self.assertIsNone(app.playback.process)
                    self.assertIn("Path complete", app.now_playing_text())
                    self.assertIn("Last track", app.now_playing_text())
                    self.assertIn(paths[-1].name, app.now_playing_text())
                    self.assertIn("artist", app.now_playing_text())
                    self.assertNotIn("2 tracks", app.now_playing_text())
                    self.assertNotIn("Replay path", app.now_playing_text())
                    self.assertIn("2 tracks", app.query_one("#queue-heading").render().plain)
                    self.assertIn("Queue unknown", app.timeline_text())
                    self.assertNotIn("--:--", app.now_playing_text())
                    self.assertNotIn("▶", app.timeline_text())
                    self.assertIn("Replay path", app.command_bar_renderable().plain)
                    self.assertNotIn("Skip", app.command_bar_renderable().plain)
                    self.assertEqual(app.query_one("#queue", DataTable).row_count, 2)
                    await pilot.press("x")
                    self.assertIn("Path complete", app.now_playing_text())
                    await pilot.press("/", "space")
                    self.assertTrue(app.query_one("#prompt-input", Input).has_focus)
                    self.assertEqual(start.call_count, 2)
                    await pilot.press("escape", "space")
                    self.assertEqual(start.call_args.args[0], [paths[0]])
                    self.assertIs(app.runner, runner)
                    self.assertEqual(app.store.profile_summary()["sessions"], 1)
                    self.assertEqual(app.store.profile_summary()["plays"], 3)
                    self.assertEqual(app.store.profile_summary()["feedback"], 0)

    async def test_finished_path_keeps_last_reaction_visible_without_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            store = TonepathStore()
            self.add_ready_track(store, tmp, "雨后" * 40 + ".mp3")
            store.close()
            settings = config.load_config()
            config.write_config(replace(settings, privacy=replace(settings.privacy, store_play_history=False)))
            app = TonepathApp("focus")
            with patch.object(MpvAdapter, "start", return_value=FinishedProcess()) as start:
                async with app.run_test(size=(80, 24)) as pilot:
                    queue = list(app.runner.queue)
                    await pilot.press("space")
                    app.poll_playback_finished()
                    self.assertIn("Dislike", app.command_bar_renderable().plain)
                    for key, expected in (("l", "♥ Liked"), ("u", "× Disliked"), ("u", "")):
                        await pilot.press(key)
                        now = app.query_one("#now-playing").render()
                        self.assertIn("雨后", now.plain)
                        if expected:
                            self.assertIn(expected, now.plain)
                        else:
                            self.assertNotIn("Disliked", now.plain)
                        self.assertTrue(all(line.cell_length <= 74 for line in now.split("\n")))
                    self.assertEqual(app.runner.queue, queue)
                    self.assertEqual(app.store.profile_summary()["plays"], 0)
                    start.assert_called_once()

    async def test_manual_finish_replays_current_and_stop_never_advances(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            store = TonepathStore()
            self.add_ready_track(store, tmp, "a.mp3")
            self.add_ready_track(store, tmp, "b.mp3")
            store.close()
            app = TonepathApp("focus")
            with patch.object(MpvAdapter, "start", side_effect=[FakeProcess(), FakeProcess()]) as start:
                async with app.run_test() as pilot:
                    await pilot.press("m", "space")
                    app.playback.process.returncode = 0
                    app.poll_playback_finished()
                    self.assertEqual(app.runner.current_index, 0)
                    self.assertIn(f"Track ended  {app.runner.current().track.title}", app.now_playing_text())
                    await pilot.press("p", "x")
                    app.poll_playback_finished()
                    self.assertEqual(start.call_count, 2)
                    self.assertEqual(start.call_args_list[0].args, start.call_args_list[1].args)
                    self.assertIn("Stopped", app.now_playing_text())

    async def test_external_stop_is_not_a_natural_end_even_with_zero_exit(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True))
        store = TonepathStore()
        self.addCleanup(store.close)
        for name in ("a.mp3", "b.mp3"):
            self.add_ready_track(store, tmp, name)
        app = TonepathApp("focus")
        with patch.object(MpvAdapter, "start", side_effect=lambda *a, **kw: FakeProcess()) as start, patch.object(
            MpvAdapter, "stop_pid", return_value=True
        ):
            async with app.run_test() as pilot:
                await pilot.press("space")
                self.assertTrue(PlaybackController(store).stop_recorded())
                app.playback.process.returncode = 0
                app.poll_playback_finished()
                self.assertEqual(app.playback_status, "Stopped")
                self.assertEqual(app.runner.current_index, 0)
                self.assertIn("another", app.query_one("#event-summary", Static).render().plain)
                start.assert_called_once()

    async def test_takeover_during_first_state_read_is_not_reported_as_mpv_failure(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True))
        store = TonepathStore()
        self.addCleanup(store.close)
        self.add_ready_track(store, tmp, "a.mp3")
        app = TonepathApp("focus")
        other = PlaybackController(store)

        def take_over() -> None:
            other.replace([Path("b.mp3")])
            raise RuntimeError("mpv closed its local control socket")

        with (
            patch.object(MpvAdapter, "start", side_effect=[FakeProcess(), FakeProcess()]),
            patch.object(MpvAdapter, "stop_pid", return_value=True),
            patch.object(PlaybackController, "state", side_effect=take_over),
        ):
            async with app.run_test() as pilot:
                await pilot.press("space")
                self.assertEqual(app.playback_status, "Stopped")
                self.assertIn("another terminal", app.query_one("#event-summary", Static).render().plain)
                await pilot.press("ctrl+q")
            self.assertEqual(store.get_app_state("current_mpv_ipc_path"), str(other.ipc_path))
            other.stop_current()

    async def test_failed_mpv_exit_does_not_continue_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            store = TonepathStore()
            self.add_ready_track(store, tmp, "a.mp3")
            self.add_ready_track(store, tmp, "b.mp3")
            store.close()
            app = TonepathApp("focus")
            with patch.object(MpvAdapter, "start", return_value=FakeProcess()) as start:
                async with app.run_test() as pilot:
                    await pilot.press("space")
                    app.playback.process.returncode = 2
                    app.poll_playback_finished()
                    self.assertIsNone(app.playback.process)
                    self.assertEqual(start.call_count, 1)
                    self.assertEqual(app.runner.current_index, 0)
                    self.assertIn("Stopped", app.now_playing_text())
                    self.assertIn("mpv", app.query_one("#event-summary", Static).render().plain)

    async def test_loaded_path_bypasses_missing_entries_without_feedback_or_queue_edits(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True))
        store = TonepathStore()
        self.addCleanup(store.close)
        for name in ("a.mp3", "b.mp3", "c.mp3"):
            self.add_ready_track(store, tmp, name)
        app = TonepathApp("focus")
        start = self.enterContext(patch.object(MpvAdapter, "start", return_value=FakeProcess()))
        self.enterContext(patch.object(MpvAdapter, "stop_process"))
        async with app.run_test() as pilot:
            paths = [item.track.path for item in app.runner.queue]
            snapshot = store.session_queue_items(app.runner.session_id)
            await pilot.press("space")
            away = paths[1].rename(Path(tmp) / "away")
            start.return_value = FakeProcess()
            app.playback.process.returncode = 0
            app.poll_playback_finished()
            self.assertEqual(app.runner.current_index, 2)
            self.assertEqual(start.call_args.args[0], [paths[2]])
            self.assertIn("unavailable", app.query_one("#event-summary").render().plain)
            await pilot.press("<")
            self.assertEqual(app.runner.current_index, 0)
            last = paths[2].rename(Path(tmp) / "last")
            process = app.playback.process
            await pilot.press(">")
            self.assertIs(app.playback.process, process)
            self.assertEqual(app.runner.current_index, 0)
            self.assertEqual(app.playback_status, "Playing")
            last.rename(paths[2])
            await pilot.press(">")
            self.assertEqual(app.runner.current_index, 2)
            away.rename(paths[1])
            await pilot.press("<")
            self.assertEqual(start.call_args.args[0], [paths[1]])
            self.assertEqual(store.profile_summary()["feedback"], 0)
            self.assertEqual(store.session_queue_items(app.runner.session_id), snapshot)

    async def test_offline_repeat_stops_and_request_waits_for_reconnection(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True))
        store = TonepathStore()
        self.addCleanup(store.close)
        self.add_ready_track(store, tmp, "a.mp3")
        self.add_ready_track(store, tmp, "b.mp3")
        app = TonepathApp("focus")
        start = self.enterContext(patch.object(MpvAdapter, "start", return_value=FakeProcess()))
        async with app.run_test() as pilot:
            await pilot.press("m", "m", "m", "space")
            original = app.runner
            paths = [item.track.path for item in original.queue]
            offline = [path.rename(path.with_suffix(".away")) for path in paths]
            await pilot.press("n", *"sleep", "enter")
            self.assertIs(app.runner, original)
            self.assertIn("Reconnect", app.query_one("#event-summary").render().plain)
            app.playback.process.returncode = 0
            app.poll_playback_finished()
            self.assertEqual(app.playback_status, "Stopped")
            start.assert_called_once()
            self.assertEqual(store.profile_summary()["sessions"], 1)
            self.assertEqual(original.current_index, 1)
            offline[1].rename(paths[1])
            start.return_value = FakeProcess()
            await pilot.press("escape", "space")
            self.assertEqual(start.call_args.args[0], [paths[1]])
            await pilot.press("/")
            await pilot.press("enter")
            self.assertEqual(app.playback_status, "Ready")
            self.assertEqual([item.track.path for item in app.runner.queue], [paths[1]])

    async def test_auto_advance_stops_if_next_track_cannot_start(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                self.add_ready_track(store, tmp, "b.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch.object(MpvAdapter, "start", side_effect=[FinishedProcess(), RuntimeError("missing file")]) as start:
                    async with app.run_test() as pilot:
                        self.assertEqual(app.playback_mode, "Continue Path")
                        await pilot.press("space")
                        app.poll_playback_finished()
                        self.assertEqual(app.playback_status, "Stopped")
                        self.assertIn("missing file", app.query_one("#event-summary", Static).render().plain)
                        self.assertEqual(app.runner.current_index, 1)
                        await pilot.press("q")
                self.assertEqual(start.call_count, 2)

    async def test_tui_command_bar_stays_visible_when_prompt_is_focused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp()
                async with app.run_test() as pilot:
                    command_bar = app.query_one("#command-bar").render().plain
                    self.assertIn("Enter", command_bar)
                    self.assertIn("Submit", command_bar)
                    self.assertIn("Space", command_bar)
                    self.assertIn("Play", command_bar)
                    self.assertIn(">", command_bar)
                    self.assertIn("Next", command_bar)
                    self.assertIn("s", command_bar)
                    self.assertIn("Skip", command_bar)
                    self.assertIn("Esc", command_bar)
                    self.assertIn("Done", command_bar)
                    self.assertIn("Ctrl+Q", command_bar)
                    self.assertIn("Quit", command_bar)
                    await pilot.press("ctrl+q")

    async def test_tui_q_remains_prompt_text_when_prompt_is_focused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp()
                async with app.run_test() as pilot:
                    prompt_input = app.query_one("#prompt-input", Input)
                    self.assertTrue(prompt_input.has_focus)
                    await pilot.press("q")
                    self.assertEqual(prompt_input.value, "q")
                    self.assertIsNone(app.runner)
                    await pilot.press("ctrl+q")

    async def test_tui_escape_blurs_prompt_without_submitting_or_clearing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp()
                async with app.run_test() as pilot:
                    prompt_input = app.query_one("#prompt-input", Input)
                    prompt_input.value = "quiet focus"
                    self.assertTrue(prompt_input.has_focus)
                    await pilot.press("escape")
                    self.assertFalse(prompt_input.has_focus)
                    self.assertEqual(prompt_input.value, "quiet focus")
                    self.assertIsNone(app.runner)
                    command_bar = app.query_one("#command-bar").render().plain
                    self.assertNotIn("Submit", command_bar)
                    self.assertIn("Space", command_bar)
                    self.assertIn("Help", command_bar)
                    await pilot.press("q")

    async def test_tui_ctrl_q_quits_from_focused_prompt_and_stops_playback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch.object(MpvAdapter, "start", return_value=FakeProcess()), patch.object(
                    MpvAdapter, "stop_process"
                ) as stop:
                    async with app.run_test() as pilot:
                        await pilot.press("space")
                        await pilot.press("/")
                        self.assertTrue(app.query_one("#prompt-input", Input).has_focus)
                        await pilot.press("ctrl+q")
                self.assertTrue(stop.called)

    async def test_tui_theme_cycles_and_persists_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}):
                config.write_config(config.default_config())
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                async with app.run_test() as pilot:
                    self.assertEqual(app.theme_key, "warmline")
                    await pilot.press("t")
                    self.assertEqual(app.theme_key, "midnight")
                    self.assertEqual(config.load_config().ui.theme, "midnight")
                    self.assertEqual(app.palette.label, "Midnight")
                    await pilot.press("t")
                    self.assertEqual(app.theme_key, "high-contrast")
                    self.assertEqual(config.load_config().ui.theme, "high-contrast")
                    await pilot.press("q")

    async def test_tui_progress_text_uses_live_mpv_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                track_id = self.add_ready_track(store, tmp, "a.mp3")
                store.conn.execute("UPDATE tracks SET duration = ? WHERE id = ?", (180.0, track_id))
                store.conn.commit()
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                async with app.run_test() as pilot:
                    self.assertIn("--:--", app.progress_text())
                    app.live_playback_state = PlaybackState(True, False, 64.0, 180.0, 75.0)
                    self.assertIn("1:04", app.progress_text())
                    self.assertIn("3:00", app.progress_text())
                    self.assertIn("━", app.progress_text())
                    self.assertIn("pause / resume", app.help_panel_text())
                    self.assertIn("Left/Right", app.help_panel_text())
                    self.assertIn("Up/Down", app.help_panel_text())
                    await pilot.press("q")

    async def test_tui_ignores_playback_state_delivered_after_shutdown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
            store = TonepathStore()
            self.add_ready_track(store, tmp, "a.mp3")
            store.close()

            app = TonepathApp("focus")
            with patch.object(MpvAdapter, "start", return_value=FakeProcess()):
                async with app.run_test() as pilot:
                    await pilot.press("space")
                    self.assertEqual(app.playback_status, "Playing")
                    result = app.read_playback_state_job(app.playback_generation)

                # Deliver the in-flight result only once the playback widgets are gone.
                previous_state = app.live_playback_state
                worker = SimpleNamespace(result=result)
                app.finish_playback_state_worker(worker, WorkerState.SUCCESS)  # type: ignore[arg-type]
                self.assertIs(app.live_playback_state, previous_state)

    async def test_tui_transient_telemetry_failure_does_not_stop_playback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch.object(MpvAdapter, "start", return_value=FakeProcess()), patch.object(
                    MpvAdapter, "stop_process"
                ) as stop:
                    async with app.run_test() as pilot:
                        await pilot.press("space")
                        worker = SimpleNamespace(error=RuntimeError("timeout"), result=None)
                        app.playback_state_busy = True
                        app.finish_playback_state_worker(worker, WorkerState.ERROR)  # type: ignore[arg-type]
                        self.assertEqual(app.playback_status, "Playing")
                        self.assertEqual(app.playback_poll_failures, 1)
                        stop.assert_not_called()
                        app.finish_playback_state_worker(worker, WorkerState.ERROR)  # type: ignore[arg-type]
                        self.assertEqual(app.playback_status, "Playing")
                        app.finish_playback_state_worker(worker, WorkerState.ERROR)  # type: ignore[arg-type]
                        self.assertEqual(app.playback_status, "Stopped")
                        stop.assert_called_once()
                        await pilot.press("q")

    async def test_tui_now_panel_keeps_identity_and_progress_visible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                track_id = self.add_ready_track(store, tmp, "a.mp3")
                store.conn.execute(
                    "UPDATE tracks SET artist = ? WHERE id = ?",
                    ("An intentionally very long artist and orchestra display name", track_id),
                )
                store.conn.commit()
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                async with app.run_test() as pilot:
                    app.live_playback_state = PlaybackState(True, False, 64.0, 180.0, 75.0)
                    lines = app.now_playing_text().splitlines()
                    self.assertIn("a.mp3", lines[0])
                    self.assertIn("01 / 01", lines[0])
                    self.assertEqual(app.timeline_text().count("◆"), 1)
                    self.assertNotIn("○", app.timeline_text())
                    self.assertIn("An intentionally very long artist and orchestra display name", lines[1])
                    self.assertIn("1:04", lines[-1])
                    self.assertIn("vol 75%", lines[-1])
                    self.assertRegex(app.why_panel_text(), r"Energy.*0\.50")
                    await pilot.press("q")

    async def test_tui_repeat_one_restarts_same_track_on_finish(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                self.add_ready_track(store, tmp, "b.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch.object(MpvAdapter, "start", return_value=FinishedProcess()) as start:
                    async with app.run_test() as pilot:
                        await pilot.press("m")
                        await pilot.press("m")
                        self.assertEqual(app.playback_mode, "Repeat One")
                        await pilot.press("space")
                        app.poll_playback_finished()
                        self.assertEqual(app.playback_status, "Playing")
                        self.assertEqual(app.runner.current_index if app.runner is not None else -1, 0)
                        await pilot.press("q")
                self.assertGreaterEqual(start.call_count, 2)

    async def test_tui_repeat_path_wraps_to_first_track_on_finish(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                self.add_ready_track(store, tmp, "b.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch.object(MpvAdapter, "start", return_value=FinishedProcess()) as start:
                    async with app.run_test() as pilot:
                        await pilot.press("m")
                        await pilot.press("m")
                        await pilot.press("m")
                        self.assertEqual(app.playback_mode, "Repeat Path")
                        if app.runner is not None:
                            app.runner.current_index = len(app.runner.queue) - 1
                        await pilot.press("space")
                        app.poll_playback_finished()
                        self.assertEqual(app.playback_status, "Playing")
                        self.assertEqual(app.runner.current_index if app.runner is not None else -1, 0)
                        await pilot.press("q")
                self.assertGreaterEqual(start.call_count, 2)

    async def test_tui_stop_key_stops_playback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch.object(MpvAdapter, "start", return_value=FakeProcess()), patch.object(
                    MpvAdapter, "stop_process"
                ) as stop:
                    async with app.run_test() as pilot:
                        await pilot.press("p")
                        await pilot.press("x")
                        await pilot.press("q")
                self.assertTrue(stop.called)

    async def test_tui_natural_finish_records_play_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}):
                store = TonepathStore()
                self.add_ready_track(store, tmp, "a.mp3")
                store.conn.execute("UPDATE tracks SET duration = 180")
                store.conn.commit()
                store.close()

                app = TonepathApp("from irritated to focus in 30 minutes")
                with patch.object(MpvAdapter, "start", return_value=FinishedProcess()):
                    async with app.run_test() as pilot:
                        await pilot.press("space")
                        app.poll_playback_finished()
                        self.assertIn("✓", app.timeline_text())
                        self.assertNotIn("▶", app.timeline_text())
                        self.assertIn("1 track", app.query_one("#queue-heading").render().plain)
                        self.assertIn("Queue 3m", app.timeline_text())
                        self.assertNotIn("Queue", app.now_playing_text())
                        await pilot.press("q")

                store = TonepathStore()
                row = store.conn.execute("SELECT ended_at, skipped FROM plays").fetchone()
                self.assertIsNotNone(row["ended_at"])
                self.assertEqual(row["skipped"], 0)
                store.close()

    def add_track(self, store: TonepathStore, tmp: str, name: str) -> int:
        self.configure_music_dir(tmp)
        path = Path(tmp) / name
        path.write_bytes(name.encode())
        return store.upsert_track(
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

    def add_ready_track(self, store: TonepathStore, tmp: str, name: str) -> int:
        track_id = self.add_track(store, tmp, name)
        store.upsert_features(
            TrackFeatures(
                track_id=track_id,
                bpm=100.0,
                loudness=-14.0,
                energy=0.5,
                vocalness=0.2,
                feature_source="test",
                confidence="high",
            )
        )
        return track_id

    def configure_music_dir(self, tmp: str) -> None:
        current = config.load_config()
        config.write_config(
            config.TonepathConfig(
                music_dirs=(str(Path(tmp)),),
                data_dir=current.data_dir,
                player=current.player,
                network_mode=current.network_mode,
                privacy=current.privacy,
                models=current.models,
                experience=current.experience,
            )
        )


if __name__ == "__main__":
    unittest.main()
