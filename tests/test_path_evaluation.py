"""Contracts for read-only evaluation of complete playback queues."""

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from tests.test_analysis import write_wave
from tests.test_reactions import add_track
from tonepath import config
from tonepath.affect import affect_enrichment_records
from tonepath.benchmark import load_benchmark_scenarios
from tonepath.cli import app
from tonepath.db import TonepathStore
from tonepath.evaluation import clap_candidates, evaluate_suite, hybrid_candidates
from tonepath.experience import plan_from_llm_payload
from tonepath.history import prepare_replay
from tonepath.models import ProfileRule, TrackFeatures
from tonepath.planner import plan_session
from tonepath.scanner import read_track
from tonepath.sections import section_record
from tonepath.selector import score_track, select_path
from tonepath.session import SessionRunner


class PathEvaluationTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}, clear=True))
        config.write_config(config.preset_config("private", music_dir=Path(tmp)))
        self.cli = CliRunner()
        self.store = TonepathStore()
        self.addCleanup(self.store.close)
        for i in range(18):
            track_id = add_track(self.store, tmp, f"song-{i:02}.mp3")
            self.store.upsert_features(TrackFeatures(
                track_id, energy=.4, bpm=90, loudness=-16, vocalness=.1, confidence="high",
            ))

    def report(self, prompt: str, *args: str) -> dict:
        result = self.cli.invoke(app, ["eval", "path", prompt, *args, "--json"])
        self.assertEqual(result.exit_code, 0, result.output)
        return json.loads(result.output)

    def repetition(self, *prompts: str) -> dict:
        result = self.cli.invoke(app, ["eval", "repetition", *prompts, "--json"])
        self.assertEqual(result.exit_code, 0, result.output)
        return json.loads(result.output)

    def feedback(self, *args: str) -> list[dict]:
        result = self.cli.invoke(app, ["eval", "feedback", *args, "--json"])
        self.assertEqual(result.exit_code, 0, result.output)
        return json.loads(result.output)

    def test_sections_review_contrast_not_fades_or_returns_to_normal(self) -> None:
        prompt = "focus for 15 minutes"
        ids = [row["track"]["id"] for row in self.report(prompt)["queue"]]
        base = dict(opening_lufs=-38, body_lufs=-19, integrated_lufs=-16, strongest_start_sec=45,
                    previous_lufs=-13, strongest_lufs=-12)
        for tid, changes in zip(ids, [
            {},  # large opening contrast, gradual approach
            dict(previous_lufs=-29, strongest_lufs=-15),  # back to normal
            dict(previous_lufs=-11, strongest_lufs=-10),  # sustained, not a jump
            dict(previous_lufs=-18),  # local rise into a strong passage
            dict(previous_lufs=-30, strongest_start_sec=22),  # overlaps opening
        ]):
            self.store.upsert_enrichment(section_record(tid, "ffmpeg", base | changes))
        before = self.store.path.read_bytes()
        with patch("tonepath.cli.parse_prompt_with_llm") as parse, patch("tonepath.sections.subprocess.run") as decode:
            result = self.cli.invoke(app, ["eval", "sections", prompt, "--json"])
        self.assertEqual(result.exit_code, 0, result.output)
        parse.assert_not_called()
        decode.assert_not_called()
        self.assertEqual(self.store.path.read_bytes(), before)
        report, = json.loads(result.output)
        rows = report["queue"]
        self.assertEqual([row["track_id"] for row in rows], ids)
        self.assertEqual([row["reasons"] for row in rows[:5]], [[], [], ["above_track"], ["local_rise"], []])
        self.assertEqual(rows[3]["evidence"]["vs_previous_lu"], 6)
        self.assertEqual(rows[5]["status"], "missing")
        self.assertEqual(report["measured"], 5)
        text = self.cli.invoke(app, ["eval", "sections", prompt]).output
        self.assertIn("0:45", text)
        self.assertIn("analyze --features sections --only-missing", text)

    def test_section_suite_keeps_controls_and_unknowns_separate(self) -> None:
        for tid in range(1, 19):
            self.store.upsert_enrichment(section_record(tid, "ffmpeg", dict(
                opening_lufs=-35, body_lufs=-22, integrated_lufs=-18,
                previous_lufs=-11, strongest_lufs=-10, strongest_start_sec=30,
            )))
        result = self.cli.invoke(app, ["eval", "sections", "--suite", "--json"])
        self.assertEqual(result.exit_code, 0, result.output)
        reports = {r["scenario_id"]: r for r in json.loads(result.output)}
        self.assertEqual(len(reports), len(load_benchmark_scenarios()))
        self.assertTrue(reports["sleep_quiet_zh"]["queue"][0]["reasons"])
        wake = reports["wake_up_gentle_zh"]
        self.assertFalse(wake["low_stimulation"])
        self.assertEqual(wake["queue"][0]["reasons"], [])
        self.assertEqual(wake["queue"][0]["evidence"]["vs_track_lu"], 8)

        with self.store.conn:
            self.store.conn.execute("UPDATE track_enrichment SET value='bad json'")
        prompt = "focus"
        tid = self.report(prompt)["queue"][0]["track"]["id"]
        self.store.upsert_enrichment(section_record(tid, "ffmpeg", dict(
            opening_lufs=-35, body_lufs=-22, strongest_lufs=-10, strongest_start_sec=30,
        )))
        result = self.cli.invoke(app, ["eval", "sections", prompt, "--json"])
        report, = json.loads(result.output)
        self.assertEqual(report["measured"], 0)
        self.assertEqual({r["status"] for r in report["queue"]}, {"incomplete", "invalid"})
        self.assertIn("insufficient evidence", self.cli.invoke(app, ["eval", "sections", prompt]).output)
        for args in ([], [" "], ["focus", "--suite"]):
            self.assertEqual(self.cli.invoke(app, ["eval", "sections", *args]).exit_code, 2)

    def test_sections_do_not_claim_coverage_for_short_or_empty_paths(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET duration=40")
        result = self.cli.invoke(app, ["eval", "sections", "focus", "--json"])
        report, = json.loads(result.output)
        self.assertEqual({r["status"] for r in report["queue"]}, {"too_short"})
        with self.store.conn:
            self.store.conn.execute("DELETE FROM tracks")
        self.assertIn("No playable tracks", self.cli.invoke(app, ["eval", "sections", "focus"]).output)

    def test_feedback_replays_independent_player_actions_without_writes(self) -> None:
        prompt = "focus for 15 minutes"
        self.store.set_track_reaction(1, "disliked")
        self.store.set_track_reaction(3, "liked")
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET energy=.25, vocalness=.6 WHERE track_id > 8")
        before = self.store.path.read_bytes()
        with patch("tonepath.cli.parse_prompt_with_llm") as parse:
            reports = self.feedback(prompt)
        parse.assert_not_called()
        self.assertEqual(self.store.path.read_bytes(), before)
        actions = {"quieter": "too-loud", "more-energy": "too-slow", "no-vocals": "no-vocals"}
        self.assertEqual([r["action"] for r in reports], list(actions))
        for report in reports:
            runner = SessionRunner(self.store, prompt)
            self.assertEqual(report["before"]["queue"], [c.track.id for c in runner.queue])
            runner.apply_feedback(actions[report["action"]])
            self.assertEqual(report["after"]["queue"], [c.track.id for c in runner.queue])
            self.assertNotIn(1, report["after"]["queue"])
            self.assertEqual(report["after"]["timing"]["queue_sec"], sum(c.track.duration for c in runner.queue))
        self.assertEqual(reports[0]["remaining"]["direction"], "intended")

    def test_feedback_does_not_claim_change_without_evidence(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET vocalness=NULL")
        report, = self.feedback("focus", "--action", "no-vocals")
        self.assertEqual(report["next"]["direction"], "unknown")
        self.assertEqual(report["remaining"]["direction"], "unknown")
        self.assertIsNone(report["error_change_sec"])
        self.assertEqual(self.feedback("focus, no vocals", "--action", "no-vocals")[0]["status"], "already_requested")
        self.assertEqual(self.feedback("focus for 1 minute")[0]["status"], "no_upcoming")
        with self.store.conn:
            self.store.conn.execute("DELETE FROM tracks")
        self.assertEqual(self.feedback("focus")[0]["status"], "empty_path")

    def test_feedback_reports_a_shorter_but_less_energetic_next_track(self) -> None:
        # Inject a regression without requiring future selectors to make that mistake.
        prompt = "focus for 12 minutes"
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET duration=83 WHERE id=18")
            self.store.conn.execute("UPDATE track_features SET energy=.1 WHERE track_id=18")
        queue = select_path(self.store, plan_session(prompt), excluded_track_ids={18})
        quieter = score_track(self.store, self.store.get_track(18), queue[1].phase)
        with patch("tonepath.feedback_evaluation.select_path", return_value=queue), patch(
            "tonepath.session.select_path", return_value=[quieter, *queue[2:]]
        ):
            report, = self.feedback(prompt, "--action", "more-energy")
        self.assertTrue(report["next_changed"])
        self.assertEqual(report["next"], {"before": .4, "after": .1, "direction": "opposite"})
        self.assertEqual(report["remaining"]["direction"], "opposite")
        self.assertEqual(report["error_change_sec"], 37)

    def test_feedback_compares_arrival_not_total_and_excludes_current(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET vocalness=.8")
        report, = self.feedback("focus in 10 minutes", "--action", "no-vocals")
        before = report["before"]["timing"]
        self.assertEqual(before["difference_sec"], before["arrival_sec"] - 600)
        self.assertNotEqual(before["arrival_sec"], before["queue_sec"])
        self.assertEqual(report["error_change_sec"], 0)
        self.assertEqual(report["remaining"]["direction"], "unchanged")
        self.assertNotIn(report["before"]["queue"][0], report["after"]["conflicts"])
        self.assertTrue(report["new_conflicts"])
        self.assertFalse(report["new_original_conflicts"])

    def test_feedback_rechecks_the_original_low_stimulation_guard(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET title='March' WHERE id=18")
            self.store.conn.execute("UPDATE track_features SET energy=.52 WHERE track_id=18")
        prompt = "focus, low stimulation"
        queue = select_path(self.store, plan_session(prompt), excluded_track_ids={18})
        lifted = replace(queue[-1].phase, target_energy=.52)
        risky = score_track(self.store, self.store.get_track(18), lifted)
        with patch("tonepath.feedback_evaluation.select_path", return_value=queue), patch(
            "tonepath.session.select_path", return_value=[*queue[1:-1], risky]
        ):
            report, = self.feedback(prompt, "--action", "more-energy")
        self.assertIn(18, report["after"]["queue"])
        self.assertNotIn(18, report["after"]["conflicts"])
        self.assertIn(18, report["new_original_conflicts"])

    def test_more_energy_prefers_a_safe_alternative_even_to_a_liked_march(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET title='March' WHERE id=18")
            self.store.conn.execute("UPDATE track_features SET energy=.52 WHERE track_id IN (17,18)")
        self.store.set_track_reaction(18, "liked")
        report, = self.feedback("focus, low stimulation", "--action", "more-energy")
        self.assertNotIn(18, report["before"]["queue"])
        self.assertNotIn(18, report["after"]["queue"])
        self.assertIn(17, report["after"]["queue"])
        self.assertEqual(report["new_original_conflicts"], [])
        self.assertIn(18, self.feedback("energize", "--action", "more-energy")[0]["after"]["queue"])

    def test_repeated_energy_feedback_keeps_lift_guards_and_honest_fallback(self) -> None:
        prompt = "我有点难过，想慢慢开心一点，但不要太吵"
        with self.store.conn:
            self.store.conn.execute("DELETE FROM tracks WHERE id>6")
            self.store.conn.execute("UPDATE track_features SET valence_estimate=.65")
            self.store.conn.execute("UPDATE track_features SET bpm=145 WHERE track_id=6")
        runner = SessionRunner(self.store, prompt)
        current = runner.current()
        runner.apply_feedback("no-vocals")
        for _ in range(3):
            runner.apply_feedback("too-slow")
        self.assertEqual(runner.current(), current)
        lift = [c for c in runner.upcoming() if c.phase.label == "lift"]
        self.assertEqual(len(lift), 2)
        self.assertTrue(all(c.phase.vocal_policy == "avoid" and c.phase.target_energy > .45 for c in lift))
        self.assertIn("uplift phase valence fit adjusted the score", lift[0].reasons)
        self.assertEqual(lift[-1].track.id, 6)
        self.assertTrue(lift[-1].request_conflict)
        self.assertIn("fallback:", " ".join(lift[-1].reasons))

    def test_later_no_vocals_tightens_the_original_gentle_lift(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET vocalness=.6, valence_estimate=.7")
        runner = SessionRunner(self.store, "我有点难过，想慢慢开心一点，但不要太吵")
        runner.apply_feedback("too-slow")
        self.assertIn("uplift phase valence fit adjusted the score", runner.queue[-1].reasons)
        runner.apply_feedback("no-vocals")
        self.assertNotIn("uplift phase valence fit adjusted the score", runner.queue[-1].reasons)
        self.assertIn("inconclusive vocalness is risky for strict no-vocals constraint", runner.queue[-1].reasons)

    def test_more_energy_does_not_turn_off_sleep_or_vocal_safety(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET bpm=130, vocalness=.8")
        runner = SessionRunner(self.store, "calm")
        runner.apply_feedback("too-slow")
        runner.apply_feedback("too-slow")
        upcoming = runner.upcoming()[0]
        self.assertGreater(upcoming.phase.target_energy, .45)
        self.assertTrue(upcoming.request_conflict)
        self.assertIn("sleep/calm safety penalty adjusted the score", upcoming.reasons)
        self.assertIn("vocal-heavy track is risky for low-stimulation phase", upcoming.reasons)

    def test_feedback_suite_and_arguments(self) -> None:
        results = self.feedback("--suite", "--action", "more-energy")
        self.assertEqual(len(results), len(load_benchmark_scenarios()))
        for args in ([], [" "], ["focus", "--suite"], ["focus", "--action", "like"]):
            self.assertEqual(self.cli.invoke(app, ["eval", "feedback", *args]).exit_code, 2)
        text = self.cli.invoke(app, ["eval", "feedback", "focus", "--action", "quieter"])
        self.assertEqual(text.exit_code, 0, text.output)
        self.assertIn("Next 3", text.output)
        self.assertIn("Remaining", text.output)
        missing = self.store.path.parent / "missing"
        with patch.dict(os.environ, {"TONEPATH_HOME": str(missing)}):
            error = self.cli.invoke(app, ["eval", "feedback", "focus"])
            self.assertEqual(error.exit_code, 2)
            self.assertFalse(missing.exists())

    def test_repetition_isolates_likes_and_rules_without_writing(self) -> None:
        self.store.set_track_reaction(1, "disliked")
        self.store.set_track_reaction(18, "liked")
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET artist = 'Favorite' WHERE id = 17")
        rule = json.dumps({"rule_type": "prefer_artist", "target": "Favorite", "scope": "soften", "weight": 2})
        self.store.upsert_profile_rule(ProfileRule(None, "artist", rule, "manual", "high"))
        before = self.store.path.read_bytes()
        with patch("tonepath.cli.parse_prompt_with_llm") as parse:
            report = self.repetition("calm", "focus")
        parse.assert_not_called()
        self.assertEqual(self.store.path.read_bytes(), before)
        for mode, expected in (("baseline", [2, 2]), ("likes_only", [18, 18]),
                               ("rules_only", [17, 2]), ("personalized", [17, 18])):
            group = report[mode]
            self.assertEqual(group["distinct_openers"], len(set(expected)))
            self.assertEqual([r["queue"][0] for r in group["paths"]], expected)
            self.assertTrue(all(1 not in r["queue"] for r in group["paths"]))
        group = report["personalized"]
        self.assertEqual(group["cross_goal"]["pairs"], 1)
        self.assertEqual(group["cross_goal"]["same_opener"], 0)
        self.assertEqual(report["baseline"]["cross_goal"]["same_opener"], 1)
        # One Like should win the tie without pushing the other 16 peers out of range.
        self.assertEqual(report["likes_only"]["paths"][0]["close_alternatives"], 16)
        self.assertEqual(group["paths"][0]["queue"],
                         [r["track"]["id"] for r in self.report("calm")["queue"]])

    def test_recording_copies_compete_once_and_cannot_return_after_feedback(self) -> None:
        ids = []
        for name in ("copy.wav", "original.wav"):
            path = config.app_home().parent / name
            write_wave(path, amplitude=500)
            track_id = self.store.upsert_track(read_track(path))
            self.store.upsert_features(TrackFeatures(track_id, energy=.4, bpm=90, loudness=-16, vocalness=.1))
            ids.append(track_id)
        copy, original = ids
        self.store.set_track_reaction(original, "liked")
        runner = SessionRunner(self.store, "focus", limit_per_phase=1)
        self.assertEqual(runner.queue[0].track.id, original)
        self.assertNotIn(copy, [item.track.id for item in runner.queue])
        runner.apply_feedback("skip")
        self.assertNotIn(copy, [item.track.id for item in runner.queue])
        group = self.repetition("focus", "focus for 36 minutes")["personalized"]
        self.assertEqual(group["paths"][0]["conflict_free"], 19)

    def test_each_engine_keeps_different_performances_with_matching_labels(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET audio_hash = 'first-take' WHERE id IN (1, 3)")
            self.store.conn.execute("UPDATE tracks SET audio_hash = 'second-take', title = 'song-00.mp3' WHERE id = 2")
        plan = plan_session("focus")
        with patch("tonepath.evaluation.read_or_create_clap_text_embedding", return_value=[1.0]), patch(
            "tonepath.evaluation.read_clap_audio_embedding", return_value=[1.0]
        ):
            for engine in (select_path, clap_candidates, hybrid_candidates):
                with self.subTest(engine=engine.__name__):
                    ids = [item.track.id for item in engine(self.store, plan, 18)]
                    self.assertIn(2, ids)
                    self.assertEqual(len({1, 3}.intersection(ids)), 1)
                    self.assertEqual(len(ids), 17)

    def test_duplicate_checks_use_recordings_even_if_selector_returns_bad_queue(self) -> None:
        prompt = "我现在很累，想用二十分钟提神"
        queue = select_path(self.store, plan_session(prompt))
        first = queue[0].track
        queue[0] = replace(queue[0], track=replace(first, audio_hash="private-fingerprint"))
        queue[1] = replace(queue[1], track=replace(
            queue[1].track, title=first.title, artist=first.artist, audio_hash="other-take",
        ))
        queue[3] = replace(queue[3], track=replace(queue[3].track, audio_hash="private-fingerprint"))
        with patch("tonepath.path_evaluation.select_path", return_value=queue):
            report = self.report(prompt)
        with patch("tonepath.evaluation.eval_candidates", return_value=queue):
            suite = next(row for row in evaluate_suite(self.store, 8) if row["prompt"] == prompt)
            custom = evaluate_suite(self.store, 8, (prompt,))[0]
        self.assertEqual(suite["duplicate_candidate_count"], 1)
        self.assertEqual(custom["result"], "FAIL")
        for result in (report, suite, custom):
            check = next(c for c in result["checks"] if c["type"] == "no_duplicate_candidates")
            self.assertEqual((check["status"], check["affected_ranks"]), ("fail", [4]))
            self.assertNotIn("private-fingerprint", json.dumps(result))

    def test_repetition_counts_songs_not_files_and_excludes_conflicts(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET title = 'song-01.mp3' WHERE id = 1")
            self.store.conn.execute("UPDATE track_features SET vocalness = .95 WHERE track_id = 3")
            self.store.conn.execute("UPDATE tracks SET duration = NULL WHERE id = 4")
            # This track wins on mood fit only when an unknown duration is allowed.
            self.store.conn.execute("UPDATE track_features SET valence_estimate = .45 WHERE track_id = 4")
        group = self.repetition("focus, no vocals", "focus for 12 minutes, no vocals")["personalized"]
        self.assertEqual(group["all_pairs"]["same_opener"], 0)
        self.assertAlmostEqual(group["all_pairs"]["mean_overlap"], 5 / 7)
        self.assertEqual(group["distinct_tracks"], 7)
        self.assertIsNone(group["cross_goal"]["mean_overlap"])
        self.assertEqual([r["close_alternatives"] for r in group["paths"]], [15, 14])
        self.assertEqual([r["outside_queue"] for r in group["paths"]], [10, 9])

    def test_repetition_groups_two_copies_of_one_opener_across_paths(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET audio_hash = 'same-recording' WHERE id IN (1, 2)")
            # Conflicts with no-vocals, but below the general vocal-heavy threshold.
            self.store.conn.execute("UPDATE track_features SET vocalness = .7 WHERE track_id = 1")
        self.store.set_track_reaction(1, "liked")
        group = self.repetition("energize", "focus, no vocals")["personalized"]
        self.assertEqual([p["queue"][0] for p in group["paths"]], [1, 2])
        self.assertEqual(group["distinct_openers"], 1)
        self.assertEqual(group["cross_goal"]["same_opener"], 1)
        self.assertEqual(group["all_pairs"]["mean_overlap"], 1.0)

    def test_repetition_uses_actual_first_phase_and_handles_no_paths(self) -> None:
        group = self.repetition("focus for 1 minute", "focus")["baseline"]
        self.assertEqual(group["paths"][0]["phase"], "focus")
        self.assertAlmostEqual(group["all_pairs"]["mean_overlap"], 1 / 6)
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET vocalness = .95")
        fallback = self.repetition("focus, no vocals", "sleep")["baseline"]["paths"][0]
        self.assertTrue(fallback["conflict"])
        self.assertEqual(fallback["close_alternatives"], 0)
        for track in self.store.list_tracks():
            self.store.set_track_reaction(track.id, "disliked")
        empty = self.repetition()["personalized"]
        self.assertEqual(len(empty["paths"]), len(load_benchmark_scenarios()))
        self.assertEqual(empty["distinct_openers"], 0)
        self.assertIsNone(empty["all_pairs"]["mean_overlap"])
        self.assertEqual(empty["all_pairs"]["pairs"], 0)
        self.assertIn("No playable paths", self.cli.invoke(app, ["eval", "repetition"]).output)

    def test_repetition_rejects_incomplete_custom_comparisons(self) -> None:
        for args in (["calm"], ["focus", "   "]):
            self.assertEqual(self.cli.invoke(app, ["eval", "repetition", *args]).exit_code, 2)
        missing = self.store.path.parent / "not-initialized"
        with patch.dict(os.environ, {"TONEPATH_HOME": str(missing)}):
            result = self.cli.invoke(app, ["eval", "repetition"])
            self.assertEqual(result.exit_code, 2)
            self.assertIn("Cannot read the library", result.output)
            self.assertFalse(missing.exists())

    def test_removed_root_is_excluded_from_playback_and_all_evaluation_engines(self) -> None:
        kept = config.app_home().parent / "kept"
        kept.mkdir()
        active_id = add_track(self.store, str(kept), "only.mp3")
        self.store.set_track_reaction(1, "liked")
        original = config.load_config()
        config.write_config(replace(original, music_dirs=(str(kept),)))
        self.assertFalse(self.report("focus")["queue"])
        self.assertNotEqual(self.cli.invoke(app, ["listen", "focus", "--dry-run"]).exit_code, 0)
        self.store.upsert_features(TrackFeatures(active_id, bpm=90, loudness=-20, energy=.4))
        self.assertEqual([row["track"]["id"] for row in self.report("focus")["queue"]], [active_id])
        result = self.cli.invoke(app, ["listen", "focus", "--dry-run"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("only.mp3", result.output)
        self.assertNotIn("song-00", result.output)
        with patch("tonepath.evaluation.read_or_create_clap_text_embedding", return_value=[1.0]), patch(
            "tonepath.evaluation.read_clap_audio_embedding", return_value=[1.0]
        ):
            for engine in (clap_candidates, hybrid_candidates):
                self.assertEqual([c.track.id for c in engine(self.store, plan_session("focus"), 8)], [active_id])
        config.write_config(replace(original, music_dirs=()))
        self.assertFalse(self.report("focus")["queue"])
        config.write_config(original)
        self.assertEqual(self.store.get_track_reaction(1), "liked")
        self.assertIn(1, [row["track"]["id"] for row in self.report("focus")["queue"]])

    def test_full_queue_matches_player_with_preferences_without_writes(self) -> None:
        self.store.set_track_reaction(18, "liked")
        self.store.set_track_reaction(1, "disliked")
        rule = json.dumps({"rule_type": "prefer_lower_energy", "threshold": .5})
        self.store.upsert_profile_rule(ProfileRule(None, "energy", rule, "manual", "high"))
        before = self.store.path.read_bytes()
        prompt = "focus for 30 minutes"
        report = self.report(prompt)
        self.assertEqual(before, self.store.path.read_bytes())
        path = SessionRunner(self.store, prompt).queue
        rows = report["queue"]
        self.assertEqual(len(rows), 15)
        self.assertEqual([(r["track"]["id"], r["phase"]) for r in rows],
                         [(c.track.id, c.phase.label) for c in path])
        self.assertNotIn(1, [r["track"]["id"] for r in rows])
        self.assertEqual(report["preferences"]["liked_tracks"], 1)
        self.assertEqual(report["preferences"]["rule_adjusted_tracks"], 15)
        self.assertEqual(sum(p["duration_sec"] for p in report["phases"]), 1800)
        self.assertEqual(report["timing"]["difference_sec"], 0)

    def test_time_means_arrival_duration_or_no_goal(self) -> None:
        for prompt, mode, target, total, arrival, delta in (
            ("我很焦虑，想二十分钟后平静下来", "arrival", 1200, 1320, 1200, 0),
            ("focus in 45 minutes", "arrival", 2700, 2160, 2040, -660),
            ("focus for 45 minutes", "duration", 2700, 2160, None, -540),
            ("focus for 1 minute", "duration", 60, 120, None, 60),
            ("focus", "default", None, 720, None, None),
        ):
            with self.subTest(prompt=prompt):
                report = self.report(prompt)
                self.assertEqual(report["timing"], dict(time_mode=mode, target_sec=target,
                                   queue_sec=total, arrival_sec=arrival, difference_sec=delta))
        short = self.report("focus for 1 minute")
        self.assertEqual([p["tracks"] for p in short["phases"]], [0, 0, 1])
        self.assertEqual(short["result"], "WARN")
        text = self.cli.invoke(app, ["eval", "path", "focus in 45 minutes"]).output
        self.assertIn("focus at 34m", text)
        self.assertIn("11m early", text)

    def test_checks_early_and_late_risks_and_unknown_evidence(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET vocalness = 0.9")
        report = self.report("focus for 30 minutes, no vocals")
        self.assertEqual(report["result"], "FAIL")
        self.assertTrue(all("high vocalness in no-vocals candidate" in row["red_flags"]
                            for row in report["queue"]))
        self.assertEqual(report["first_three"], "FAIL")
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET duration = NULL")
            self.store.conn.execute("UPDATE track_features SET vocalness = NULL")
        report = self.report("focus for 30 minutes, no vocals")
        self.assertIsNone(report["timing"]["queue_sec"])
        self.assertIsNone(report["timing"]["difference_sec"])
        self.assertEqual(report["first_three"], "WARN")
        self.assertIn("vocalness", report["queue"][0]["missing_evidence"])

    def test_late_violation_is_not_reported_as_an_opening_problem(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET vocalness = 0.9 WHERE track_id = 18")
        report = self.report("focus for 36 minutes, no vocals")
        self.assertEqual(report["first_three"], "PASS")
        self.assertEqual(report["result"], "FAIL")
        self.assertEqual(report["queue"][-1]["track"]["id"], 18)
        self.assertIn([18], [check["affected_ranks"] for check in report["checks"]])

    def test_late_fallback_warns_even_outside_the_independent_phase_checks(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET energy = .75 WHERE track_id = 18")
        prompt = "play music for 36 minutes"
        report = self.report(prompt)
        self.assertEqual(report["queue"][-1]["phase"], "steady")
        self.assertEqual(report["first_three"], "PASS")
        self.assertEqual(report["result"], "WARN")
        conflict, = [c for c in report["checks"] if c["type"] == "request_conflict"]
        self.assertEqual(conflict["affected_ranks"], [18])
        runner = SessionRunner(self.store, prompt)
        replay = prepare_replay(self.store, runner.session_id)
        self.assertTrue(runner.queue[-1].request_conflict)
        self.assertFalse(replay.candidates[-1].request_conflict)
        with patch("tonepath.path_evaluation.select_path", return_value=list(replay.candidates)):
            self.assertEqual(self.report(prompt)["checks"], report["checks"])

    def test_selection_conflicts_and_independent_checks_do_not_mask_each_other(self) -> None:
        prompt = "play music, no vocals"
        queue = select_path(self.store, plan_session(prompt))
        queue[0] = replace(queue[0], request_conflict=True)
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET vocalness = .9 WHERE track_id = ?", (queue[-1].track.id,))
        with patch("tonepath.path_evaluation.select_path", return_value=queue):
            report = self.report(prompt)
        self.assertEqual(report["first_three"], "WARN")
        self.assertEqual(report["result"], "FAIL")
        self.assertEqual(report["queue"][-1]["red_flags"], ["high vocalness in no-vocals candidate"])

    def test_weak_vocal_evidence_is_uncertain_not_a_conflict_on_replay(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET vocalness = .36")
        prompt = "play music, no vocals"
        report = self.report(prompt)
        self.assertEqual(report["result"], "WARN")
        self.assertNotIn("request_conflict", [c["type"] for c in report["checks"]])
        runner = SessionRunner(self.store, prompt)
        replay = prepare_replay(self.store, runner.session_id)
        resumed = SessionRunner(self.store, prompt, plan=replay.plan, initial_queue=replay.candidates)
        for session in (runner, resumed):
            self.assertTrue(session.current_explanation().startswith("? "))

    def test_empty_path_does_not_claim_success_or_invent_an_arrival(self) -> None:
        for track in self.store.list_tracks():
            self.store.set_track_reaction(track.id, "disliked")
        report = self.report("focus in 30 minutes")
        self.assertEqual(report["result"], "FAIL")
        self.assertIn("feedback clear", str(report["checks"]))
        self.assertIsNone(report["timing"]["arrival_sec"])
        self.assertIsNone(report["timing"]["difference_sec"])

    def test_checks_catch_regressions_even_if_selector_returns_a_bad_queue(self) -> None:
        prompt = "focus in 20 minutes"
        queue = select_path(self.store, plan_session(prompt))
        self.store.set_track_reaction(queue[0].track.id, "disliked")
        with patch("tonepath.path_evaluation.select_path", return_value=[*queue[:-1], queue[0]]):
            report = self.report(prompt)
        failures = [c for c in report["checks"] if c["status"] == "fail"]
        self.assertIn("no_duplicate_candidates", [c["type"] for c in failures])
        self.assertIn("Disliked", str(failures))
        self.assertIn("No tracks for focus", str(failures))
        self.assertIsNone(report["timing"]["arrival_sec"])
        self.assertIsNone(report["timing"]["difference_sec"])

    def test_default_time_is_not_a_goal_and_calm_semantic_risks_are_visible(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET title = 'Military March ' || id")
        report = self.report("sleep")
        self.assertIsNone(report["intent"]["duration_min"])
        self.assertIn("semantic risk: march_like", str(report["checks"]))
        self.assertEqual(report["first_three"], "WARN")

    def test_suite_uses_packaged_checks_without_candidate_limit(self) -> None:
        before = self.store.path.read_bytes()
        result = self.cli.invoke(app, ["eval", "path", "--suite", "--json"])
        self.assertEqual(result.exit_code, 0, result.output)
        reports = json.loads(result.output)
        scenarios = load_benchmark_scenarios()
        self.assertEqual([r["scenario_id"] for r in reports], [s["id"] for s in scenarios])
        self.assertTrue(any(len(r["queue"]) > s["limit"] for r, s in zip(reports, scenarios)))
        self.assertIn("max_stimulation_top_k", [c["type"] for c in reports[0]["checks"]])
        self.assertEqual(self.report(scenarios[0]["prompt"]), reports[0])
        self.assertEqual(before, self.store.path.read_bytes())

    def test_compare_request_distinguishes_recognition_from_scoring(self) -> None:
        original = "我很焦虑，想二十分钟后平静下来"
        modified = original + "，不要压抑"
        before = self.store.path.read_bytes()
        pair = self.report(original, "--compare-request", modified)
        self.assertEqual(pair["baseline"], self.report(original))
        self.assertEqual(pair["comparison"], self.report(modified))
        self.assertEqual(pair["added"], ["avoid_gloom"])
        self.assertEqual(pair["effect"], "no_scoring_change")
        self.assertFalse(pair["phases_changed"])
        self.assertEqual(pair["changes"], [])
        self.assertIsNone(pair["evidence"]["darkness"]["range"])
        self.assertEqual(pair["evidence"]["tension"]["baseline"], {"count": 0, "mean": None})
        text = self.cli.invoke(app, ["eval", "path", original, "--compare-request", modified])
        self.assertEqual(text.exit_code, 0, text.output)
        self.assertIn("No scoring change", text.output)
        self.assertIn("Same tracks", text.output)
        self.assertIn("unknown", text.output)
        self.assertEqual(before, self.store.path.read_bytes())

    def test_quiet_wake_up_favors_less_loud_music_without_losing_drive(self) -> None:
        for i in range(1, 13):
            self.store.upsert_features(TrackFeatures(
                i, energy=.75, bpm=135, loudness=-7 if i <= 6 else -12, confidence="high",
            ))
        pair = self.report("想提神", "--compare-request", "想提神，但不要太吵")
        self.assertEqual(pair["added"], ["low_stimulation"])
        self.assertFalse(pair["phases_changed"])
        self.assertEqual(pair["effect"], "scoring_changed")
        self.assertTrue(all(not row["conflicts_changed"] for row in pair["scoring"]))
        for key, expected in (("baseline", -7), ("comparison", -12)):
            ending = [r["features"] for r in pair[key]["queue"] if r["phase"] == "energize"]
            self.assertTrue(ending)
            for track in ending:
                self.assertEqual(track["bpm"], 135)
                self.assertEqual(track["loudness"], expected)

    def test_quiet_wake_up_keeps_a_loud_fit_over_an_unrelated_slow_track(self) -> None:
        self.store.upsert_features(TrackFeatures(1, energy=.75, bpm=135, loudness=-7))
        plan = plan_from_llm_payload("wake up", {"constraints": ["quiet"]})
        queue = select_path(self.store, replace(plan, phases=plan.phases[-1:]), limit_per_phase=1)
        self.assertEqual(queue[-1].track.id, 1)
        self.assertFalse(queue[-1].request_conflict)
        self.assertIn("louder than requested", queue[-1].reasons)

    def test_quiet_wake_up_needs_loudness_evidence(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET loudness = NULL WHERE track_id = 1")
        pair = self.report("wake up", "--compare-request", "wake up, not too loud")
        self.assertEqual(pair["effect"], "no_scoring_change")
        self.assertEqual(pair["changes"], [])

    def test_secondary_uplift_prefers_a_brighter_fit_without_changing_focus(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET valence_estimate = .45")
            self.store.conn.execute("UPDATE track_features SET valence_estimate = .55 WHERE track_id = 18")
        pair = self.report("工作", "--compare-request", "工作，想开心一点")
        self.assertEqual(pair["added"], ["gentle_uplift"])
        self.assertEqual(pair["comparison"]["intent"]["target_state"], "focus")
        self.assertNotEqual(pair["baseline"]["queue"][0]["track"]["id"], 18)
        self.assertEqual(pair["comparison"]["queue"][0]["track"]["id"], 18)
        self.assertEqual(plan_session("focus, not uplifting").phases, plan_session("focus").phases)
        plain = plan_session("quiet focus for 20 minutes, no vocals")
        warmer = plan_session("quiet focus for 20 minutes, no vocals, gently uplifting")
        for before, after in zip(plain.phases, warmer.phases, strict=True):
            self.assertGreater(after.target_valence, before.target_valence)
            self.assertEqual(replace(after, target_valence=before.target_valence), before)

    def test_avoid_gloom_changes_close_choices_without_changing_the_goal(self) -> None:
        for track_id in range(1, 19):
            for record in affect_enrichment_records(track_id, {"darkness": .8 if track_id == 1 else .1}):
                self.store.upsert_enrichment(record)
        pair = self.report("calm down", "--compare-request", "calm down without making it gloomy")
        self.assertEqual(pair["effect"], "scoring_changed")
        self.assertFalse(pair["phases_changed"])
        self.assertEqual([r["scores_changed"] for r in pair["scoring"]], [1, 1, 1])
        self.assertEqual(pair["baseline"]["queue"][0]["track"]["id"], 1)
        self.assertNotIn(1, [r["track"]["id"] for r in pair["comparison"]["queue"]])
        self.assertEqual(pair["evidence"]["darkness"]["range"], [.1, .8])
        self.assertEqual(pair["comparison"]["intent"]["target_state"], "calm")

    def test_avoid_gloom_does_not_count_correlated_mood_signals_twice(self) -> None:
        track = self.store.get_track(1)
        phase = plan_session("calm").phases[0]
        self.store.upsert_features(TrackFeatures(1, valence_estimate=.35))

        def penalty() -> float:
            plain = score_track(self.store, track, phase)
            adjusted = score_track(self.store, track, phase, request=plan_session("calm, not gloomy").request)
            return plain.score - adjusted.score

        original = penalty()
        self.assertGreater(original, 0)
        for record in affect_enrichment_records(1, {"sadness": .6, "darkness": .65}):
            self.store.upsert_enrichment(record)
        self.assertAlmostEqual(penalty(), original)

    def test_smart_only_constraints_still_apply_when_replay_is_adjusted(self) -> None:
        prompt = "写代码，别太闹，也别听得更丧"
        plan = plan_from_llm_payload(prompt, {
            "target_state": "focus", "constraints": ["quiet", "avoid_gloom", "no_vocals"],
        })
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET valence_estimate = .35")
        original = SessionRunner(self.store, prompt, plan=plan)
        replay = prepare_replay(self.store, original.session_id)
        resumed = SessionRunner(self.store, prompt, plan=replay.plan, initial_queue=replay.candidates)
        self.assertEqual(resumed.queue, original.queue)
        resumed.apply_feedback("skip")
        self.assertIn("darker than you wanted", resumed.current_explanation())
        self.assertEqual(resumed.active_plan().request, plan.request)

    def test_avoid_gloom_is_soft_and_survives_replay_feedback(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET valence_estimate = .35")
            self.store.conn.execute("UPDATE track_features SET valence_estimate = .7 WHERE track_id = 18")
        prompt = "calm, not gloomy"
        pair = self.report("calm", "--compare-request", prompt)
        for phase in pair["scoring"]:
            self.assertEqual(phase["scores_changed"], 17)
            self.assertEqual(phase["conflicts_changed"], 0)
        runner = SessionRunner(self.store, prompt)
        self.assertEqual(runner.current().track.id, 18)
        replay = prepare_replay(self.store, runner.session_id)
        resumed = SessionRunner(self.store, prompt, plan=replay.plan, initial_queue=replay.candidates)
        self.assertEqual(resumed.queue, runner.queue)
        resumed.apply_feedback("skip")
        self.assertIn("darker than you wanted", resumed.current_explanation())
        self.assertFalse(resumed.current().request_conflict)

    def test_compare_request_scores_alternatives_even_if_queue_is_unchanged(self) -> None:
        self.store.set_track_reaction(1, "disliked")
        self.store.set_track_reaction(2, "liked")
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET vocalness = NULL")
            self.store.conn.execute("UPDATE track_features SET vocalness = .7 WHERE track_id = 18")
        pair = self.report("focus", "--compare-request", "focus, no vocals")
        self.assertEqual(pair["effect"], "scoring_changed")
        self.assertEqual(pair["changes"], [])
        self.assertTrue(pair["phases_changed"])
        for phase in pair["scoring"]:
            self.assertEqual(phase["compared"], 17)
            self.assertEqual(phase["scores_changed"], 1)
            self.assertEqual(phase["conflicts_changed"], 1)
        for side in ("baseline", "comparison"):
            ids = [row["track"]["id"] for row in pair[side]["queue"]]
            self.assertNotIn(1, ids)
            self.assertNotIn(18, ids)
            self.assertIn(2, ids)
        self.assertIsNone(pair["evidence"]["vocalness"]["comparison"]["mean"])
        self.assertEqual(pair["evidence"]["vocalness"]["known_candidates"], 1)

    def test_compare_request_shows_direction_and_queue_changes(self) -> None:
        self.store.set_track_reaction(1, "liked")
        with self.store.conn:
            self.store.conn.execute("UPDATE track_features SET vocalness = .9 WHERE track_id = 1")
        pair = self.report("focus", "--compare-request", "focus, no vocals")
        self.assertTrue(any(c["track_id"] == 1 and c["after"] is None for c in pair["changes"]))
        # The high-vocal track already conflicted with the first two low-energy phases.
        self.assertEqual([p["conflicts_changed"] for p in pair["scoring"]], [0, 0, 1])
        vocals = pair["evidence"]["vocalness"]
        self.assertLess(vocals["comparison"]["mean"], vocals["baseline"]["mean"])
        reverse = self.report("focus, no vocals", "--compare-request", "focus")
        self.assertEqual(reverse["removed"], ["avoid_vocals"])
        self.assertEqual(reverse["evidence"]["vocalness"]["comparison"], vocals["baseline"])

    def test_compare_request_uniform_bonus_is_not_a_queue_change(self) -> None:
        pair = self.report("focus", "--compare-request", "focus, no vocals")
        self.assertTrue(all(row["uniform_shift"] for row in pair["scoring"]))
        self.assertEqual(pair["changes"], [])
        self.assertEqual(pair["evidence"]["vocalness"]["range"], [.1, .1])

    def test_compare_request_uses_only_timed_and_analyzed_tracks(self) -> None:
        with self.store.conn:
            self.store.conn.execute("UPDATE tracks SET duration = NULL WHERE id = 18")
            self.store.conn.execute("UPDATE track_features SET energy = .99 WHERE track_id = 18")
            self.store.conn.execute("UPDATE track_features SET bpm = NULL WHERE track_id = 1")
        pair = self.report("focus for 10 minutes", "--compare-request", "quiet focus for 10 minutes")
        self.assertEqual(pair["added"], ["low_stimulation"])
        self.assertEqual(pair["scoring"][0]["compared"], 16)
        self.assertEqual(pair["evidence"]["energy"]["range"], [.4, .4])
        self.assertEqual(pair["evidence"]["bpm"]["known_candidates"], 16)
        self.assertEqual(pair["evidence"]["bpm"]["baseline"]["mean"], 90)

    def test_compare_request_does_not_attribute_uncontrolled_or_empty_pairs(self) -> None:
        for original, modified in (
            ("我心情低落", "我心情低落，想温暖一点"),
            ("focus in 20 minutes", "focus for 20 minutes, no vocals"),
            ("focus", "focus, no vocals, quiet"),
            ("focus", "focus please"),
        ):
            with self.subTest(modified=modified):
                pair = self.report(original, "--compare-request", modified)
                self.assertEqual(pair["effect"], "not_isolated")
                self.assertFalse(pair["scoring"])
        for track in self.store.list_tracks():
            self.store.set_track_reaction(track.id, "disliked")
        empty = self.report("focus", "--compare-request", "focus, quiet")
        self.assertEqual(empty["effect"], "no_candidates")
        self.assertEqual(empty["comparison"]["result"], "FAIL")

    def test_compare_request_requires_two_local_prompts(self) -> None:
        with patch("tonepath.cli.parse_prompt_with_llm") as parse:
            for args in (["--suite"], ["focus", "--llm", "--confirm"], ["focus", "--compare-preferences"]):
                result = self.cli.invoke(app, ["eval", "path", *args, "--compare-request", "quiet focus"])
                self.assertEqual(result.exit_code, 2, result.output)
            result = self.cli.invoke(app, ["eval", "path", "focus", "--compare-request", " "])
            self.assertEqual(result.exit_code, 2)
            parse.assert_not_called()

    def test_compare_preferences_is_read_only_and_preserves_dislikes(self) -> None:
        self.store.set_track_reaction(1, "disliked")
        self.store.set_track_reaction(18, "liked")
        with self.store.conn:
            # The artist rule offsets weaker vocal evidence; the Like breaks the remaining tie.
            self.store.conn.execute("UPDATE tracks SET artist = 'Preferred' WHERE id IN (17, 18)")
            self.store.conn.execute("UPDATE track_features SET vocalness = 0.37 WHERE track_id = 18")
        prompt = "focus for 12 minutes, no vocals"
        likes_only = self.report(prompt)
        self.assertNotIn(18, [row["track"]["id"] for row in likes_only["queue"]])
        rule = json.dumps({"rule_type": "prefer_artist", "target": "Preferred", "weight": 1.0})
        self.store.upsert_profile_rule(ProfileRule(None, "artist", rule, "manual", "high"))
        before = self.store.path.read_bytes()
        report = self.report(prompt, "--compare-preferences")
        baseline = report["baseline"]
        personal = report["personalized"]
        self.assertEqual(personal, self.report(prompt))
        self.assertEqual(baseline["preferences"]["active_rules"], 0)
        self.assertEqual(baseline["preferences"]["liked_tracks"], 0)
        self.assertEqual([r["track"]["id"] for r in baseline["queue"]], list(range(2, 8)))
        self.assertNotIn(1, [r["track"]["id"] for r in personal["queue"]])
        changes = {c["track_id"]: c for c in report["changes"]}
        self.assertIsNone(changes[17]["before"])
        self.assertIsNone(changes[18]["before"])
        self.assertIsNone(changes[7]["after"])
        self.assertNotEqual(changes[2]["before"]["phase"], changes[2]["after"]["phase"])
        self.assertIn("vocalness", str(report["new_risks"]))
        self.assertEqual(report["new_risks"][0]["track_id"], 18)
        text = self.cli.invoke(app, ["eval", "path", prompt, "--compare-preferences"])
        self.assertEqual(text.exit_code, 0, text.output)
        for phrase in ("Baseline", "Personalized", "Added", "Removed", "New risk"):
            self.assertIn(phrase, text.output)
        self.assertEqual(before, self.store.path.read_bytes())

    def test_compare_suite_keeps_unchanged_paths_and_empty_queues(self) -> None:
        result = self.cli.invoke(app, ["eval", "path", "--suite", "--compare-preferences", "--json"])
        self.assertEqual(result.exit_code, 0, result.output)
        pairs = json.loads(result.output)
        self.assertEqual(len(pairs), len(load_benchmark_scenarios()))
        for pair in pairs:
            self.assertEqual(pair["baseline"], pair["personalized"])
            self.assertEqual(pair["changes"], [])
            self.assertEqual(pair["new_risks"], [])
            self.assertEqual(pair["removed_risks"], [])
        for track in self.store.list_tracks():
            self.store.set_track_reaction(track.id, "disliked")
        pair = self.report("focus", "--compare-preferences")
        self.assertEqual(pair["baseline"]["queue"], [])
        self.assertEqual(pair["personalized"]["result"], "FAIL")

    def test_comparison_parses_smart_request_once(self) -> None:
        config.write_config(config.preset_config("smart", send_to_llm=True, llm_provider="deepseek"))
        os.environ["DEEPSEEK_API_KEY"] = "test-secret"
        with patch("tonepath.cli.parse_prompt_with_llm", return_value={"target_state": "calm"}) as parse:
            pair = self.report("focus in 10 minutes", "--compare-preferences", "--llm", "--confirm")
        parse.assert_called_once()
        self.assertEqual(pair["baseline"]["intent"], pair["personalized"]["intent"])
        self.assertEqual(pair["baseline"]["parser"], "deepseek")

    def test_missing_library_and_invalid_invocations_do_not_initialize_storage(self) -> None:
        home = config.data_dir() / "missing"
        with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}):
            for args in ([], [" "], ["focus", "--suite"], ["focus", "--confirm"], ["focus"]):
                result = self.cli.invoke(app, ["eval", "path", *args])
                self.assertNotEqual(result.exit_code, 0)
            self.assertIn("prepare", result.output)
            self.assertIn("prepare", self.cli.invoke(app, ["eval", "sections", "--suite"]).output)
            self.assertFalse(home.exists())

    def test_smart_is_local_unless_configured_and_explicitly_confirmed(self) -> None:
        with patch("tonepath.cli.parse_prompt_with_llm", return_value={"target_state": "calm"}) as parse:
            args = ["eval", "path", "focus", "--llm", "--confirm"]
            self.assertNotEqual(self.cli.invoke(app, args).exit_code, 0)
            config.write_config(config.preset_config("smart", send_to_llm=True, llm_provider="deepseek"))
            self.assertNotEqual(self.cli.invoke(app, args).exit_code, 0)
            os.environ["DEEPSEEK_API_KEY"] = "test-secret"
            self.assertEqual(self.report("focus")["parser"], "local")
            self.assertNotEqual(self.cli.invoke(app, args[:-1]).exit_code, 0)
            parse.assert_not_called()
            report = self.report("focus", "--llm", "--confirm")
            parse.assert_called_once_with("focus", provider="deepseek")
            self.assertEqual(report["parser"], "deepseek")
            self.assertEqual(report["phases"][-1]["phase"], "calm")
            self.assertNotIn("test-secret", str(report))
            parse.side_effect = RuntimeError("Provider unavailable")
            failure = self.cli.invoke(app, args)
            self.assertNotEqual(failure.exit_code, 0)
            self.assertIn("Provider unavailable", failure.output)
            self.assertNotIn("parser: local", failure.output)
