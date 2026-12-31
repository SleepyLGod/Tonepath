"""Preference lifetime across requests, feedback, exact replay and erasure."""

import os
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from tonepath import config
from tonepath.db import TonepathStore
from tonepath.history import prepare_replay
from tonepath.models import CandidateScore, PreferenceSnapshot, SessionPlan, TrackFeatures
from tonepath.planner import plan_session
from tonepath.profile import build_profile_evidence, deterministic_suggestions, rule_from_suggestion
from tonepath.scanner import read_track
from tonepath.selector import score_track, select_path
from tonepath.session import SessionRunner
from tonepath.tui import TonepathApp
from tonepath.tui_history import ReplaySessionRunner
from tests.test_analysis import write_wave
from tests.test_reactions import add_track


class PreferenceSnapshotTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}, clear=True))
        config.write_config(config.preset_config("private", music_dir=Path(tmp)))
        self.store = TonepathStore()
        self.addCleanup(self.store.close)
        self.ids = []
        for i in range(12):
            track_id = add_track(self.store, tmp, f"song-{i:02}.mp3", artist=f"Artist{i:02}")
            self.store.upsert_features(TrackFeatures(track_id, bpm=90, energy=0.5, vocalness=0.2, loudness=-16))
            self.ids.append(track_id)

    def prefer(self, index: int) -> int:
        return self.store.upsert_profile_rule(rule_from_suggestion({
            "rule_type": "prefer_artist", "target": f"Artist{index:02}", "weight": 1.0,
            "rationale": f"prior preference {index}",
        }))

    def remove_rule(self, rule_id: int) -> None:
        with self.store.conn:
            self.store.conn.execute("DELETE FROM profile_rules WHERE id = ?", (rule_id,))

    def test_frozen_reactions_follow_recordings_not_reused_ids(self) -> None:
        path = config.app_home().parent / "song.wav"
        write_wave(path, amplitude=100)
        track_id = self.store.upsert_track(read_track(path))
        self.store.upsert_features(TrackFeatures(track_id, energy=.4, bpm=90, loudness=-16))
        self.store.set_track_reaction(track_id, "liked")
        liked = self.store.preference_snapshot()
        self.store.set_track_reaction(track_id, "disliked")
        disliked = self.store.preference_snapshot()
        plan = plan_session("focus")

        def picks(preferences: PreferenceSnapshot) -> dict[int | None, CandidateScore]:
            return {c.track.id: c for c in select_path(self.store, plan, limit_per_phase=20, preferences=preferences)}

        moved = path.rename(path.with_name("renamed.wav"))
        self.store.upsert_track(read_track(moved), moved_from=self.store.get_track(track_id))
        self.assertIn("you liked this track", picks(liked)[track_id].reasons)
        self.assertNotIn(track_id, picks(disliked))
        write_wave(moved, amplitude=500)
        self.assertEqual(self.store.upsert_track(read_track(moved)), track_id)
        self.assertNotIn(track_id, picks(liked))
        self.store.upsert_features(TrackFeatures(track_id, energy=.4, bpm=90, loudness=-16))
        self.assertNotIn("you liked this track", picks(liked)[track_id].reasons)
        self.assertIn(track_id, picks(disliked))

    def test_added_rules_do_not_leak_into_rebuilds(self) -> None:
        runner = SessionRunner(self.store, "focus")
        self.prefer(10)
        runner.apply_feedback("skip")
        self.assertNotIn(self.ids[10], [c.track.id for c in runner.queue])
        self.assertNotIn("prior preference", runner.current_explanation())
        next_runner = SessionRunner(self.store, "focus")
        self.assertEqual(next_runner.current().track.id, self.ids[10])
        self.assertIn("prior preference 10", next_runner.current_explanation())

    def test_rebuild_keeps_old_rules_and_reactions_but_uses_session_controls(self) -> None:
        rule_id = self.prefer(10)
        # The Like breaks a tie between two equally preferred artists.
        other_rule_id = self.prefer(11)
        self.store.set_track_reaction(self.ids[11], "liked")
        self.store.set_track_reaction(self.ids[0], "disliked")
        runner = SessionRunner(self.store, "focus")
        self.assertEqual(runner.current().track.id, self.ids[11])
        self.remove_rule(rule_id)
        self.remove_rule(other_rule_id)
        self.store.clear_track_reaction(self.ids[11])
        self.store.clear_track_reaction(self.ids[0])
        self.store.set_track_reaction(self.ids[9], "liked")
        self.store.set_track_reaction(self.ids[10], "disliked")
        runner.apply_feedback("no-vocals")
        runner.apply_feedback("too-loud")
        self.assertEqual(runner.queue[1].track.id, self.ids[10])
        self.assertIn("profile rule: prior preference 10", runner.queue[1].reasons)
        self.assertTrue(all(c.phase.vocal_policy == "avoid" for c in runner.queue[1:]))
        self.assertLess(runner.queue[1].phase.target_energy, runner.base_plan.phases[0].target_energy)
        self.assertNotIn(self.ids[0], [c.track.id for c in runner.queue])
        fresh = SessionRunner(self.store, "focus")
        self.assertEqual(fresh.current().track.id, self.ids[9])
        self.assertNotIn(self.ids[10], [c.track.id for c in fresh.queue])
        self.assertIn(self.ids[0], [c.track.id for c in fresh.queue])

    def test_saved_feedback_does_not_change_explanations_or_new_requests(self) -> None:
        runner = SessionRunner(self.store, "focus")
        original = runner.current_explanation()
        for track_id in self.ids[:3]:
            self.store.record_feedback("too-loud", track_id=track_id)
        self.assertEqual(runner.current_explanation(), original)
        runner.rebuild_future()
        self.assertEqual(runner.queue[1].track.id, self.ids[1])
        self.assertEqual(SessionRunner(self.store, "focus").queue, runner.queue)

    def test_temporary_adjustments_remain_evidence_not_track_penalties(self) -> None:
        runner = SessionRunner(self.store, "focus")
        original = list(runner.queue)
        first = original[0]
        other_phase = plan_session("energize").phases[-1]
        baseline = score_track(self.store, first.track, other_phase)
        for action in ("too-loud", "too-slow", "no-vocals"):
            for count in (1, 2):
                with self.subTest(action=action, count=count):
                    before = runner.queue[1].phase.target_energy
                    runner.apply_feedback(action)
                    self.assertEqual(runner.current(), first)
                    if action == "too-loud":
                        self.assertLess(runner.queue[1].phase.target_energy, before)
                    elif action == "too-slow":
                        self.assertGreater(runner.queue[1].phase.target_energy, before)
                    else:
                        self.assertTrue(all(item.phase.vocal_policy == "avoid" for item in runner.upcoming()))
                    self.assertEqual(score_track(self.store, first.track, other_phase), baseline)
                    self.assertEqual(SessionRunner(self.store, "focus").queue, original)

        evidence = build_profile_evidence(self.store)
        suggestions = deterministic_suggestions(evidence)
        self.assertEqual({item["rule_type"] for item in suggestions}, {"prefer_lower_loudness", "prefer_lower_vocalness"})
        self.assertEqual(self.store.list_profile_rules(), [])
        self.assertEqual(SessionRunner(self.store, "focus").queue, original)

    def test_replay_uses_original_queue_then_load_time_preferences(self) -> None:
        original = SessionRunner(self.store, "focus")
        rule_id = self.prefer(11)
        replay = ReplaySessionRunner(self.store, prepare_replay(self.store, original.session_id))
        self.assertEqual(replay.queue, original.queue)
        self.remove_rule(rule_id)
        self.prefer(10)
        replay.apply_feedback("too-slow")
        self.assertEqual(replay.queue[1].track.id, self.ids[11])

    def test_privacy_erasure_invalidates_snapshot_across_connections(self) -> None:
        self.prefer(10)
        self.prefer(11)
        self.store.set_track_reaction(self.ids[10], "liked")
        runner = SessionRunner(self.store, "focus")
        self.assertIn("Your Like raised the score", runner.current_explanation())
        self.assertIn("prior preference 10", runner.current_explanation())
        other = TonepathStore()
        self.addCleanup(other.close)
        other.delete_personalization_data()
        self.prefer(9)
        runner.rebuild_future()
        self.assertEqual(runner.current().track.id, self.ids[10])
        self.assertEqual(runner.queue[1].track.id, self.ids[0])
        self.assertNotIn("Your Like raised the score", runner.current_explanation())
        self.assertNotIn("prior preference", str(self.store.session_queue_items(runner.session_id)))

    def test_playback_signals_follow_the_recording_not_the_file_tags(self) -> None:
        track_id = self.ids[0]
        original = replace(self.store.get_track(track_id), audio_hash="original")
        self.store.upsert_track(replace(original, file_hash="retagged"))
        self.store.set_track_reaction(track_id, "liked")
        self.store.upsert_features(TrackFeatures(track_id, arousal_estimate=.7))
        self.assertEqual(self.store.recording_signals(original), ("liked", .7))
        self.store.upsert_features(TrackFeatures(track_id, energy=0, arousal_estimate=.7))
        self.assertEqual(self.store.recording_signals(original), ("liked", 0))

        replacement = replace(original, file_hash="new-file", audio_hash="new-audio")
        self.assertEqual(self.store.upsert_track(replacement), track_id)
        self.store.set_track_reaction(track_id, "disliked")
        self.assertEqual(self.store.recording_signals(original), (None, None))
        self.assertEqual(self.store.recording_signals(replacement), ("disliked", None))

    async def test_playback_refresh_stays_small_and_observes_external_reactions(self) -> None:
        app = TonepathApp("focus")
        async with app.run_test(size=(140, 42)):
            app.playback_status = "Playing"
            queue = list(app.runner.queue)
            current = queue[0].track

            def refresh() -> int:
                statements: list[str] = []
                app.store.conn.set_trace_callback(statements.append)
                try:
                    app.refresh_playback_surfaces()
                finally:
                    app.store.conn.set_trace_callback(None)
                return len(statements)

            baseline = refresh()
            # Privacy reset check, current recording, and Disliked shortcut.
            self.assertLessEqual(baseline, 3)
            self.assertNotIn("Disliked", app.query_one("#command-bar").render().plain)
            for track_id in self.ids:
                self.store.set_track_reaction(track_id, "disliked")
            self.assertEqual(refresh(), baseline)
            self.assertIn("h  Disliked", app.query_one("#command-bar").render().plain)
            self.assertIn("Disliked", app.query_one("#now-playing").render().plain)

            self.store.set_track_reaction(current.id, "liked")
            app.playback_status = "Paused"
            self.assertEqual(refresh(), baseline)
            self.assertIn("Liked", app.query_one("#now-playing").render().plain)
            self.store.delete_personalization_data()
            refresh()
            self.assertNotIn("Disliked", app.query_one("#command-bar").render().plain)
            self.assertNotIn("Liked", app.query_one("#now-playing").render().plain)
            self.assertEqual(app.runner.queue, queue)

    async def test_reaction_badge_is_live_but_why_describes_selection_time(self) -> None:
        config.write_config(config.preset_config("private", music_dir=config.app_home().parent))
        self.store.set_track_reaction(self.ids[10], "liked")
        rule_id = self.prefer(10)
        app = TonepathApp("focus")
        async with app.run_test(size=(130, 45)) as pilot:
            original = list(app.runner.queue)
            self.remove_rule(rule_id)
            await pilot.press("l")
            self.assertNotIn("Liked", app.now_playing_text())
            summary = app.why_panel_text()
            self.assertIn("YOUR PREFERENCES · at selection", summary)
            self.assertIn("Your Like raised the score", summary)
            self.assertIn("prior preference 10", summary)
            self.assertLess(summary.index("YOUR PREFERENCES"), summary.index("EVIDENCE"))
            await pilot.resize_terminal(80, 24)
            await pilot.press("w")
            frame = "\n".join(row.text for row in app.screen._compositor.render_strips())
            self.assertIn("Your Like raised the score", frame)
            self.assertIn("prior preference 10", frame)
            self.assertEqual(app.runner.queue, original)
            self.store.delete_personalization_data()
            self.assertNotIn("YOUR PREFERENCES", app.why_panel_text())
            self.assertNotIn("prior preference", app.why_panel_text())
            await pilot.press("escape")
            self.assertNotIn("YOUR PREFERENCES", app.why_panel_text())
            self.assertEqual(app.runner.current().track.id, self.ids[10])

    async def test_why_compacts_only_the_preview_and_keeps_all_rule_text_in_details(self) -> None:
        app = TonepathApp("focus")
        async with app.run_test(size=(120, 36)) as pilot:
            self.assertNotIn("YOUR PREFERENCES", app.why_panel_text())
            await pilot.press("l")
            self.assertIn("Liked", app.now_playing_text())
            self.assertNotIn("YOUR PREFERENCES", app.why_panel_text())
            current = app.runner.current()
            rationale = "写作时，希望音乐有一点节奏，但人声太多会让我很难集中精力，尤其是写代码的时候。"
            app.runner.queue[0] = replace(current, reasons=(
                *current.reasons, "profile rule: " + rationale, "profile rule: Less bass",
                "profile rule: Prefer quieter tracks",
            ))
            summary = app.why_panel_text()
            self.assertIn("写作时", summary)
            self.assertNotIn(rationale, summary)
            self.assertIn("+1 more", summary)
            await pilot.press("w")
            details = app.why_panel_renderable().plain
            self.assertIn(rationale, details)
            self.assertEqual(details.count("Prefer quieter tracks"), 1)

    async def test_smart_request_freezes_choices_before_planning_returns(self) -> None:
        config.write_config(config.preset_config("smart", music_dir=config.app_home().parent, send_to_llm=True))
        started = threading.Event()
        release = threading.Event()

        def plan(prompt: str, settings: config.TonepathConfig) -> tuple[SessionPlan, None]:
            started.set()
            if not release.wait(5):
                raise RuntimeError("test planner timed out")
            return plan_session(prompt), None

        app = TonepathApp()
        with patch.dict(os.environ, DEEPSEEK_API_KEY="test"), patch("tonepath.tui.smart_plan_session", plan):
            async with app.run_test(size=(130, 45)) as pilot:
                try:
                    await pilot.press(*"focus", "enter")
                    self.assertTrue(started.is_set())
                    self.prefer(11)
                finally:
                    release.set()
                for _ in range(50):
                    if not app.request_busy:
                        break
                    await pilot.pause(0.05)
                self.assertIsNotNone(app.runner)
                self.assertEqual(app.runner.current().track.id, self.ids[0])
