"""Time targets, whole-track paths and their CLI/TUI presentation."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from tonepath import config
from tonepath.cli import app
from tonepath.db import TonepathStore
from tonepath.display import measure_path
from tonepath.experience import plan_from_llm_payload
from tonepath.history import prepare_replay
from tonepath.llm import sanitize_intent
from tonepath.models import TrackFeatures
from tonepath.planner import parse_request, plan_session
from tonepath.selector import score_track, select_path
from tonepath.session import SessionRunner
from tonepath.tui import TonepathApp
from tests.test_reactions import add_track


class RequestTimeTest(unittest.TestCase):
    def test_bilingual_time_intent(self) -> None:
        for prompt, kind, minutes in (
            ("我想听半小时", "duration", 30),
            ("写论文，四十五分钟，低刺激", "duration", 45),
            ("focus for half an hour", "duration", 30),
            ("a 20-minute path", "duration", 20),
            ("半小时后进入写代码状态", "arrival", 30),
            ("我很焦虑，想二十分钟后平静下来", "arrival", 20),
            ("在 15 分钟内进入专注", "arrival", 15),
            ("focus in thirty minutes", "arrival", 30),
            ("calm down within 15 min", "arrival", 15),
            ("focus", "default", 30),
            ("120 bpm, 20 tracks", "default", 30),
        ):
            with self.subTest(prompt=prompt):
                request = parse_request(prompt)
                self.assertEqual(request.time_mode, kind)
                self.assertEqual(request.duration_sec, minutes * 60)

    def test_explicit_time_survives_smart_planning(self) -> None:
        plan = plan_from_llm_payload("focus in 12 minutes", {"duration_min": 30, "time_mode": "duration"})
        self.assertEqual(plan.request.time_mode, "arrival")
        self.assertEqual(plan.phases[-1].start_sec, 720)
        self.assertEqual(plan.request.duration_sec, 720)
        with patch("tonepath.cli.parse_prompt_with_llm", return_value={"duration_min": 30}):
            result = CliRunner().invoke(app, ["parse", "--llm", "focus in 12 minutes"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertEqual(json.loads(result.output), {
            "source_state": "unspecified", "target_state": "focus", "constraints": [],
            "time_mode": "arrival", "duration_min": 12,
        })

    def test_complete_time_phrase_sets_the_boundary(self) -> None:
        for phrase in (
            "1.5小时", "一个半小时", "1个半小时", "一小时半", "一小时三十分钟", "1小时 30 分钟",
            "1h30m", "1.5 hours", "an hour and a half", "one and a half hours",
            "1 hour 30 minutes", "one hour and thirty minutes",
        ):
            with self.subTest(phrase=phrase):
                for prompt, kind in ((f"专注{phrase}", "duration"), (f"{phrase}后进入专注", "arrival"),
                                     (f"focus for {phrase}", "duration"), (f"focus in {phrase}", "arrival")):
                    request = parse_request(prompt)
                    self.assertEqual((request.time_mode, request.duration_sec), (kind, 5400), prompt)

    def test_fractional_times_and_separate_numbers(self) -> None:
        for prompt, kind, minutes in (
            ("专注一刻钟", "duration", 15),
            ("一刻钟内进入专注", "arrival", 15),
            ("四分之一小时后放松", "arrival", 15),
            ("专注三刻钟", "duration", 45),
            ("工作1/2小时", "duration", 30),
            ("focus for 3/4 hour", "duration", 45),
            ("focus for .5 hours", "duration", 30),
            ("听一个半小时后停止播放", "duration", 90),
            ("一个半小时以后进入专注", "arrival", 90),
            ("stop in 20 minutes", "duration", 20),
            ("focus in a quarter of an hour", "arrival", 15),
            ("focus in a half hour", "arrival", 30),
            ("focus for three quarters of an hour", "duration", 45),
            ("专注一百二十分钟", "duration", 120),
            ("半小时后停", "duration", 30),
            ("半个钟头后专注", "arrival", 30),
            ("工作两个半小时", "duration", 150),
            ("一小时二十五分钟后开始工作", "arrival", 85),
            ("focus for 0.75 hours", "duration", 45),
            ("focus within 1 hour and 5 minutes", "arrival", 65),
            ("focus for one hour, 10 minutes of rest later", "duration", 60),
            ("120 bpm, 1.5 hours, 3 tracks", "duration", 90),
            ("120 BPM，降低 5 分贝", "default", 30),
            ("focus in 0 hours 20 minutes", "arrival", 20),
        ):
            with self.subTest(prompt=prompt):
                request = parse_request(prompt)
                self.assertEqual((request.time_mode, request.duration_sec), (kind, minutes * 60))

    def test_short_paths_have_ordered_boundaries(self) -> None:
        phases = plan_session("focus for 1 minute").phases
        self.assertTrue(all(p.start_sec < p.end_sec for p in phases))
        self.assertEqual(phases[-1].end_sec, 60)


class PathTimingTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}, clear=True))
        config.write_config(config.preset_config("private", music_dir=Path(tmp)))
        self.store = TonepathStore()
        self.addCleanup(self.store.close)
        for i in range(18):
            track_id = add_track(self.store, tmp, f"song-{i:02}.mp3")
            self.store.upsert_features(TrackFeatures(track_id, energy=.4, bpm=90, loudness=-16, confidence="high"))

    def test_smart_time_drives_the_queue_not_just_the_request(self) -> None:
        for mode, reference in (("duration", "focus for 10 minutes"), ("arrival", "focus in 10 minutes")):
            with self.subTest(mode=mode):
                reply = sanitize_intent({"duration_min": 10, "time_mode": mode})
                plan = plan_from_llm_payload("focus", reply)
                actual = select_path(self.store, plan)
                self.assertEqual(actual, select_path(self.store, plan_session(reference)))
                self.assertEqual(measure_path(plan, actual).difference_sec, 0)
        self.assertEqual(plan_from_llm_payload("focus", {"duration_min": 10}).request.time_mode, "duration")
        for reply in ({"time_mode": "arrival"}, {"duration_min": False}, {"duration_min": 0}):
            self.assertEqual(plan_from_llm_payload("focus", reply), plan_session("focus"))

    def test_duration_selects_whole_songs_and_preserves_explicit_count_mode(self) -> None:
        for minutes, count in ((1, 1), (6, 3), (20, 10), (30, 15), (60, 18)):
            with self.subTest(minutes=minutes):
                queue = select_path(self.store, plan_session(f"focus for {minutes} minutes"))
                self.assertEqual(len(queue), count)
                self.assertEqual(len({c.track.id for c in queue}), count)
                self.assertEqual(queue[-1].phase.label, "focus")
        self.assertEqual(len(select_path(self.store, plan_session("focus"))), 6)
        self.assertEqual(len(select_path(self.store, plan_session("focus 30m"), limit_per_phase=1)), 3)

    def test_arrival_has_a_landing_track_and_history_keeps_the_order(self) -> None:
        runner = SessionRunner(self.store, "十分钟后平静下来")
        self.assertEqual([c.phase.label for c in runner.queue].index("calm"), 5)
        self.assertEqual(len(runner.queue), 6)
        replay = prepare_replay(self.store, runner.session_id)
        self.assertEqual(replay.plan.request.time_mode, "arrival")
        self.assertEqual(list(replay.candidates), runner.queue)

    def test_short_transition_uses_a_whole_song_without_extending_the_path(self) -> None:
        # At six minutes the first song leaves only 30s before the planned handoff.
        runner = SessionRunner(self.store, "focus for 6 minutes")
        self.assertEqual([c.phase.label for c in runner.queue], ["decompress", "stabilize", "focus"])
        self.assertEqual([c.track.id for c in runner.queue], [1, 2, 3])
        middle = runner.queue[1]
        self.assertEqual(middle, score_track(self.store, middle.track, runner.base_plan.phases[1]))
        self.assertEqual(list(prepare_replay(self.store, runner.session_id).candidates), runner.queue)
        original = list(runner.queue)
        runner.apply_feedback("skip")
        self.assertEqual(runner.queue, original)
        self.assertEqual(runner.current(), middle)

    def test_transition_prefers_a_better_bridge_already_in_the_queue(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET energy = .6")
            self.store.conn.execute("UPDATE track_features SET energy = .35 WHERE track_id = 1")
            self.store.conn.execute("UPDATE track_features SET energy = .5 WHERE track_id = 2")
            self.store.conn.execute("UPDATE track_features SET energy = .45 WHERE track_id = 3")
        queue = select_path(self.store, plan_session("focus for 6 minutes"))
        self.assertEqual([(c.phase.label, c.track.id) for c in queue],
                         [("decompress", 1), ("stabilize", 3), ("focus", 2)])

    def test_short_path_keeps_the_destination_instead_of_forcing_a_bridge(self) -> None:
        queue = select_path(self.store, plan_session("focus for 5 minutes"))
        self.assertEqual([c.phase.label for c in queue], ["decompress", "focus"])
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET energy = .8 WHERE track_id > 1")
        queue = select_path(self.store, plan_session("focus for 6 minutes"))
        self.assertEqual([c.phase.label for c in queue], ["decompress", "focus", "focus"])

    def test_transition_cannot_borrow_from_a_queue_overrun(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET duration = 130")
        queue = select_path(self.store, plan_session("focus for 6 minutes"))
        self.assertEqual([c.phase.label for c in queue], ["decompress", "focus", "focus"])

    def test_transition_rejects_conflicts_even_when_destination_fit_is_good(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET vocalness = .8 WHERE track_id > 1")
        plan = plan_session("focus for 6 minutes")
        queue = select_path(self.store, plan)
        self.assertTrue(score_track(self.store, queue[1].track, plan.phases[1]).request_conflict)
        self.assertFalse(any(c.request_conflict for c in queue))
        self.assertEqual([c.phase.label for c in queue], ["decompress", "focus", "focus"])

    def test_rebuild_drops_unused_slot_if_the_transition_now_conflicts(self) -> None:
        runner = SessionRunner(self.store, "focus for 6 minutes")
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET energy = .8 WHERE track_id > 1")
        runner.apply_feedback("skip")
        self.assertEqual([c.phase.label for c in runner.queue], ["decompress", "focus"])

    def test_transition_does_not_reach_past_the_next_two_tracks(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET duration = 180")
            self.store.conn.execute("UPDATE track_features SET energy = .6")
            self.store.conn.execute("UPDATE track_features SET energy = .35 WHERE track_id = 1")
            self.store.conn.execute("UPDATE track_features SET energy = .5 WHERE track_id IN (2, 3)")
            self.store.conn.execute("UPDATE track_features SET energy = .45 WHERE track_id = 4")
        queue = select_path(self.store, plan_session("focus for 12 minutes"))
        self.assertEqual([c.track.id for c in queue], [1, 2, 3, 4])
        self.assertEqual(queue[1].phase.label, "stabilize")

    def test_feedback_does_not_reverse_a_better_fit_just_to_time_a_handoff(self) -> None:
        # The lift phase has 60s left. Song 2 fits better than the exact-length
        # song 3, even after feedback moves a much longer song to the top.
        for action, target, short_energy, conflict, expected in (
            ("too-slow", .75, .50, False, 2),
            ("too-loud", .50, .80, False, 2),
            ("too-slow", .75, .80, False, 3),  # The timing choice also follows feedback.
            ("too-slow", .75, .50, True, 3),   # Song 2 now conflicts with the request.
        ):
            with self.subTest(action=action, short_energy=short_energy, conflict=conflict), self.store.conn:
                self.store.conn.execute("UPDATE tracks SET duration = 165")
                self.store.conn.execute(
                    "UPDATE track_features SET energy = ?, valence_estimate = .6",
                    (target,),
                )
                for track_id, duration, energy in ((1, 150, .45), (2, 100, .65), (3, 60, short_energy)):
                    self.store.conn.execute("UPDATE tracks SET duration = ? WHERE id = ?", (duration, track_id))
                    self.store.conn.execute(
                        "UPDATE track_features SET energy = ? WHERE track_id = ?", (energy, track_id)
                    )
                self.store.conn.execute("UPDATE track_features SET valence_estimate = 0 WHERE track_id = 3")
                runner = SessionRunner(self.store, "energize for 10 minutes, no vocals")
                self.assertEqual([c.track.id for c in runner.queue[:2]], [1, 2])
                if conflict:
                    self.store.conn.execute("UPDATE track_features SET vocalness = .9 WHERE track_id = 2")
                runner.apply_feedback(action)
                self.assertEqual([c.track.id for c in runner.queue[:2]], [1, expected])
                self.assertFalse(runner.queue[1].request_conflict)
                self.assertEqual(runner.queue[1].phase.target_energy, target)
                self.assertEqual(runner.queue[-1].phase.label, "energize")

    def test_internal_boundary_does_not_trade_a_better_fit_for_one_second(self) -> None:
        # The same two-minute gap is an internal handoff, an end, or an arrival.
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET duration = 121 WHERE id = 1")
            self.store.conn.execute("UPDATE track_features SET energy = 0.15 WHERE track_id != 1")
        internal = select_path(self.store, plan_session("focus for 8 minutes"))
        self.assertEqual(internal[0].phase.label, "decompress")
        self.assertEqual(internal[0].track.id, 1)

        end = select_path(self.store, plan_session("focus for 2 minutes"))
        self.assertEqual([c.track.duration for c in end], [120])
        arrival = select_path(self.store, plan_session("focus in 2 minutes"))
        self.assertEqual([c.phase.label for c in arrival], ["stabilize", "focus"])
        self.assertEqual(arrival[0].track.duration, 120)

    def test_internal_boundary_can_still_use_a_shorter_close_fit(self) -> None:
        plan = plan_session("focus for 8 minutes")
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET duration = 121 WHERE id = 1")
        self.assertEqual(select_path(self.store, plan)[0].track.duration, 120)

        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET energy = 0.15 WHERE track_id != 1")
        for duration in (165, 300):
            with self.subTest(duration=duration):
                with self.store.conn:
                    self.store.conn.execute("UPDATE tracks SET duration = ? WHERE id = 1", (duration,))
                queue = select_path(self.store, plan)
                self.assertEqual(queue[0].phase.label, "decompress")
                self.assertEqual(queue[0].track.duration, 120)

    def test_timing_does_not_promote_a_poor_fit_or_include_dislikes(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET duration = 360")
            self.store.conn.execute("UPDATE tracks SET duration = 60, title = 'Military March' WHERE id = 1")
            self.store.conn.execute("UPDATE tracks SET duration = 61 WHERE id = 2")
            self.store.conn.execute("UPDATE tracks SET duration = NULL WHERE id = 3")
        self.store.set_track_reaction(2, "disliked")
        queue = select_path(self.store, plan_session("sleep for 1 minute"))
        self.assertEqual(len(queue), 1)
        self.assertEqual(queue[0].track.duration, 360)
        self.store.clear_track_reaction(2)
        queue = select_path(self.store, plan_session("sleep for 1 minute"))
        self.assertEqual(queue[0].track.id, 2)

    def test_partial_arrival_reports_the_real_boundary(self) -> None:
        result = CliRunner().invoke(app, ["start", "focus in 45 minutes", "--dry-run"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("focus at 34m", result.output)
        self.assertIn("Queue 36m", result.output)
        self.assertIn("11m early", result.output)

    def test_rebuild_never_restarts_the_clock_or_adds_slots(self) -> None:
        runner = SessionRunner(self.store, "focus 20m")
        before = runner.queue[:6]
        runner.current_index = 5
        for action in ("too-loud", "skip", "no-vocals"):
            runner.apply_feedback(action)
            self.assertEqual(runner.queue[:6], before)
            self.assertEqual(len(runner.queue), 10)
            self.assertTrue(all(c.phase.label == "focus" for c in runner.queue[6:]))

    def test_rebuild_accounts_for_longer_replacements(self) -> None:
        runner = SessionRunner(self.store, "focus 20m")
        runner.current_index = 4
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET duration = 300")
        runner.apply_feedback("too-loud")
        self.assertEqual(len(runner.queue), 7)
        self.assertEqual(sum(item.track.duration for item in runner.queue), 1200)
        self.assertEqual(len(self.store.session_queue_items(runner.session_id)), 7)

    def test_shorter_replacements_can_restore_duration_or_arrival(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET duration = 60 WHERE id > 7")
            self.store.conn.execute("UPDATE track_features SET vocalness = CASE WHEN track_id > 7 THEN .1 ELSE .6 END")
        for prompt, count in (("focus for 12 minutes", 11), ("focus in 12 minutes", 12)):
            with self.subTest(prompt=prompt):
                runner = SessionRunner(self.store, prompt)
                current = runner.current()
                self.assertEqual(current.track.duration, 120)
                self.assertLess(len(runner.queue), count)
                runner.apply_feedback("no-vocals")
                self.assertEqual(runner.current(), current)
                self.assertEqual(measure_path(runner.active_plan(), runner.queue).difference_sec, 0)
                self.assertTrue(all(c.track.duration == 60 for c in runner.upcoming()))
                self.assertEqual(len(runner.queue), count)
                self.assertEqual(runner.queue[-1].phase.label, "focus")
                replay = prepare_replay(self.store, runner.session_id)
                self.assertEqual([c.track.id for c in replay.candidates], [c.track.id for c in runner.queue])
                self.assertEqual(len({c.track.id for c in runner.queue}), count)

    def test_recovery_does_not_fill_with_weak_or_conflicting_songs(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET duration = 60 WHERE id > 7")
            self.store.conn.execute("UPDATE track_features SET vocalness = CASE WHEN track_id > 7 THEN .1 ELSE .6 END")
            self.store.conn.execute("UPDATE track_features SET bpm = 160 WHERE track_id = 16")
            self.store.conn.execute("UPDATE track_features SET vocalness = .9 WHERE track_id = 17")
            self.store.conn.execute("UPDATE track_features SET bpm = NULL, loudness = NULL WHERE track_id = 18")
        runner = SessionRunner(self.store, "focus for 12 minutes")
        runner.apply_feedback("no-vocals")
        self.assertEqual({c.track.id for c in runner.upcoming()}, set(range(8, 16)))
        self.assertEqual(measure_path(runner.active_plan(), runner.queue).difference_sec, -120)
        before = list(runner.queue)
        runner.apply_feedback("no-vocals")
        self.assertEqual(runner.queue, before)

    def test_optional_songs_must_support_energy_feedback(self) -> None:
        for action, target, opposite in (("too-slow", .6, .39), ("too-loud", .35, .41)):
            with self.subTest(action=action), self.store.conn:
                self.store.conn.execute("UPDATE track_features SET energy = .4")
                self.store.conn.execute("UPDATE tracks SET duration = 120")
                runner = SessionRunner(self.store, "focus for 20 minutes")
                runner.current_index = 5
                self.store.conn.execute("UPDATE tracks SET duration = 60 WHERE id > 10")
                self.store.conn.execute("UPDATE track_features SET energy = ? WHERE track_id > 10", (target,))
                self.store.conn.execute("UPDATE track_features SET energy = ? WHERE track_id > 15", (opposite,))
                self.store.conn.execute("UPDATE tracks SET title = 'Retagged' WHERE id = 10")
                with patch.object(self.store, "get_features", wraps=self.store.get_features) as reads:
                    runner.apply_feedback(action)
                self.assertEqual([c.track.id for c in runner.upcoming()], [11, 12, 13, 14, 15])
                track_ids = [read.args[0] for read in reads.call_args_list]
                self.assertEqual(len(track_ids), len(set(track_ids)))

    def test_recovery_cannot_measure_an_old_pick_using_its_replacement(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET duration = 120")
            runner = SessionRunner(self.store, "focus for 20 minutes")
            runner.current_index = 5
            self.store.conn.execute("UPDATE tracks SET duration = 60 WHERE id > 10")
            self.store.conn.execute("UPDATE track_features SET energy = .6 WHERE track_id > 10")
            self.store.conn.execute("UPDATE tracks SET file_hash = 'replacement' WHERE id = 10")
            runner.apply_feedback("too-slow")
        # The four planned slots remain, but there is no safe baseline for an extra song.
        self.assertEqual([c.track.id for c in runner.upcoming()], [11, 12, 13, 14])

    def test_skip_and_fixed_counts_do_not_refill_shorter_songs(self) -> None:
        for action, limit in (("skip", None), ("too-loud", 2)):
            with self.subTest(action=action), self.store.conn:
                self.store.conn.execute("UPDATE tracks SET duration = 120")
                runner = SessionRunner(self.store, "focus for 16 minutes", limit_per_phase=limit)
                before = len(runner.queue)
                self.store.conn.execute("UPDATE tracks SET duration = 60 WHERE id > 1")
                runner.apply_feedback(action)
                self.assertEqual(len(runner.queue), before)

    def test_cli_short_library_and_unknown_duration(self) -> None:
        cli = CliRunner()
        result = cli.invoke(app, ["start", "focus 45m", "--dry-run"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("Target 45m", result.output)
        self.assertIn("Queue 36m", result.output)
        self.assertIn("short", result.output)
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET duration = NULL")
        result = cli.invoke(app, ["start", "focus 45m", "--dry-run"])
        self.assertIn("Queue unknown", result.output)
        self.assertEqual(len(select_path(self.store, plan_session("focus 45m"))), 6)
        self.assertIsNone(self.store.current_session_id())

    def test_parse_and_cli_duration_override(self) -> None:
        cli = CliRunner()
        parsed = cli.invoke(app, ["parse", "focus in 12 minutes"])
        self.assertEqual(json.loads(parsed.output)["time_mode"], "arrival")
        result = cli.invoke(app, ["listen", "focus 20m", "--limit-per-phase", "1", "--dry-run"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("Queue 6m", result.output)

    async def test_tui_reports_target_and_actual_queue(self) -> None:
        player = TonepathApp("focus in 12 minutes")
        async with player.run_test(size=(130, 40)) as pilot:
            self.assertIn("Goal at 12m", player.timeline_text())
            self.assertIn("Queue 14m", player.timeline_renderable().plain)
            await pilot.press("n", *"focus 20m", "enter")
            self.assertIn("Target 20m", player.timeline_text())
            self.assertIn("Queue 20m", player.timeline_renderable().plain)
            self.assertEqual(len(player.runner.queue), 10)
            self.assertEqual(player.query_one("#queue").row_count, 9)
            await pilot.press("ctrl+q")
