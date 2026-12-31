import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from tonepath.cli import app
from tonepath.db import TonepathStore
from tonepath.models import ProfileRule, Track, TrackFeatures
from tonepath.planner import plan_session
from tonepath.profile import (
    build_profile_evidence,
    deterministic_suggestions,
    dismiss_suggestion_group,
    pending_suggestion_groups,
    sanitize_suggestion,
    save_suggestions,
    suggest_with_llm,
)
from tonepath.selector import score_track


ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def plain_output(output: str) -> str:
    return ANSI_RE.sub("", output)


class ProfileLearningTest(unittest.TestCase):
    def test_suggestion_rejects_invalid_numbers_scope_and_target(self) -> None:
        valid = {"rule_type": "prefer_lower_vocalness", "scope": "focus", "target": "vocalness", "threshold": 0.35, "weight": 0.6}
        for field, value in [("weight", "NaN"), ("weight", "Infinity"), ("weight", 1000000), ("weight", -1), ("weight", "bad"), ("threshold", 1.1), ("threshold", "NaN"), ("scope", "work"), ("target", "energy")]:
            with self.subTest(field=field, value=value):
                with self.assertRaises(RuntimeError):
                    sanitize_suggestion({**valid, field: value}, source="llm")

    def test_remove_rule_previews_then_reverts_only_its_selection_effect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                store, track_id = populated_store(tmp, loudness=-8.0, bpm=120.0, vocalness=0.2)
                session_id = store.save_session(plan_session("focus 30m"))
                store.record_feedback("too-loud", session_id=session_id, track_id=track_id)
                store.set_track_reaction(track_id, "liked")
                memory = home / "memory" / "profile.md"
                memory.parent.mkdir(parents=True)
                memory.write_text("My private notes", encoding="utf-8")
                evidence = build_profile_evidence(store)
                save_suggestions(evidence, deterministic_suggestions(evidence), "deterministic")
                keep_id = store.upsert_profile_rule(ProfileRule(
                    id=None, key="global:prefer_artist:artist", source="manual", confidence="high",
                    value=json.dumps({"scope": "global", "rule_type": "prefer_artist", "target": "artist", "weight": 0.2}),
                ))
                phase = plan_session("focus 30m").phases[-1]
                track = store.get_track(track_id)
                baseline = score_track(store, track, phase).score
                runner = CliRunner()
                applied = runner.invoke(app, ["profile", "apply", "focus-lower-loudness"])
                self.assertEqual(applied.exit_code, 0, applied.output)
                rule_id = next(rule.id for rule in store.list_profile_rules() if rule.id != keep_id)
                with_rule = score_track(store, track, phase).score
                self.assertLess(with_rule, baseline)
                summary = store.profile_summary()
                preview = runner.invoke(app, ["profile", "remove-rule", str(rule_id)])
                self.assertEqual(preview.exit_code, 0, preview.output)
                self.assertIn("--confirm", plain_output(preview.output))
                self.assertEqual(store.profile_summary(), summary)
                removed = runner.invoke(app, ["profile", "remove-rule", str(rule_id), "--confirm"])
                self.assertEqual(removed.exit_code, 0, removed.output)
                self.assertEqual([rule.id for rule in store.list_profile_rules()], [keep_id])
                self.assertEqual(score_track(store, track, phase).score, baseline)
                self.assertEqual(store.profile_summary()["sessions"], summary["sessions"])
                self.assertEqual(store.profile_summary()["feedback"], summary["feedback"])
                self.assertEqual(store.get_track_reaction(track_id), "liked")
                self.assertEqual(memory.read_text(encoding="utf-8"), "My private notes")
                again = runner.invoke(app, ["profile", "apply", "focus-lower-loudness"])
                self.assertEqual(again.exit_code, 0, again.output)
                self.assertLess(score_track(store, track, phase).score, baseline)
                store.close()

    def test_dismiss_suggestion_preserves_evidence_and_blocks_group_apply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}, clear=True):
                store, _ = populated_store(tmp, loudness=-13.0, bpm=90.0, vocalness=0.2)
                evidence = build_profile_evidence(store)
                path = save_suggestions(evidence, focus_group_suggestions(), "codex")
                before = json.loads(path.read_text(encoding="utf-8"))
                summary = store.profile_summary()
                runner = CliRunner()
                result = runner.invoke(app, ["profile", "dismiss", "focus-lower-vocalness"])
                self.assertEqual(result.exit_code, 0, result.output)
                self.assertEqual(store.profile_summary(), summary)
                after = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(after["suggestions"], before["suggestions"])
                self.assertEqual(after["dismissed_suggestion_ids"], ["focus-lower-vocalness"])
                inspected = runner.invoke(app, ["profile", "inspect", "--json"])
                self.assertEqual(inspected.exit_code, 0, inspected.output)
                pending = json.loads(inspected.output)["pending_suggestions"]
                self.assertEqual([item["suggestion_id"] for item in pending], ["focus-demote-high-bpm"])
                applied = runner.invoke(app, ["profile", "apply", "focus-lower-vocalness"])
                self.assertNotEqual(applied.exit_code, 0)
                self.assertNotIn("Traceback", plain_output(applied.output))
                reviewed = json.loads(inspected.output)["suggestion_groups"][0]
                grouped = runner.invoke(app, ["profile", "apply-group", reviewed["group_id"]])
                self.assertEqual(grouped.exit_code, 0, grouped.output)
                self.assertEqual([rule.key for rule in store.list_profile_rules()], ["focus:demote_high_bpm:bpm"])
                store.close()

    def test_dismissal_survives_restart_but_does_not_hide_new_generation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}, clear=True):
                store, _ = populated_store(tmp, loudness=-13.0, bpm=90.0, vocalness=0.2)
                evidence = build_profile_evidence(store)
                save_suggestions(evidence, focus_group_suggestions(), "codex")
                store.close()
                runner = CliRunner()
                result = runner.invoke(app, ["profile", "dismiss", "focus-lower-vocalness"])
                self.assertEqual(result.exit_code, 0, result.output)
                inspected = runner.invoke(app, ["profile", "inspect", "--json"])
                self.assertEqual(inspected.exit_code, 0, inspected.output)
                self.assertNotIn("focus-lower-vocalness", [item["suggestion_id"] for item in json.loads(inspected.output)["pending_suggestions"]])
                evidence["run_id"] = "new-generation"
                save_suggestions(evidence, focus_group_suggestions(), "codex")
                applied = runner.invoke(app, ["profile", "apply", "focus-lower-vocalness"])
                self.assertEqual(applied.exit_code, 0, applied.output)

    def test_dismiss_rejects_an_ambiguous_id_without_changing_either_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
                paths = [save_suggestions({"run_id": name}, focus_group_suggestions(), "codex") for name in ("a", "b")]
                before = [path.read_bytes() for path in paths]
                result = CliRunner().invoke(app, ["profile", "dismiss", "focus-lower-vocalness"])
                self.assertEqual(result.exit_code, 2, result.output)
                self.assertIn("Multiple", plain_output(result.output))
                self.assertEqual([path.read_bytes() for path in paths], before)

    def test_dismiss_group_cannot_hide_a_different_scope_with_the_same_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": tmp}, clear=True):
                item = focus_group_suggestions()[0]
                save_suggestions({"run_id": "one"}, [item, {**item, "scope": "global"}], "codex")
                groups = pending_suggestion_groups()
                with self.assertRaisesRegex(RuntimeError, "not unique"):
                    dismiss_suggestion_group(groups[0]["group_id"])
                self.assertEqual(pending_suggestion_groups(), groups)

    def test_failed_dismissal_preserves_pending_suggestion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}, clear=True):
                store, _ = populated_store(tmp, loudness=-13.0, bpm=90.0, vocalness=0.2)
                path = save_suggestions(build_profile_evidence(store), focus_group_suggestions(), "codex")
                store.close()
                original = path.read_bytes()
                files = set(path.parent.iterdir())
                with patch("tonepath.profile.Path.replace", side_effect=OSError("Cannot replace cache")):
                    result = CliRunner().invoke(app, ["profile", "dismiss", "focus-lower-vocalness"])
                self.assertEqual(result.exit_code, 2, result.output)
                self.assertNotIn("Traceback", plain_output(result.output))
                self.assertEqual(path.read_bytes(), original)
                self.assertEqual(set(path.parent.iterdir()), files)
                applied = CliRunner().invoke(app, ["profile", "apply", "focus-lower-vocalness"])
                self.assertEqual(applied.exit_code, 0, applied.output)

    def test_dismissal_does_not_reassign_other_suggestion_group_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}, clear=True):
                store, _ = populated_store(tmp, loudness=-13.0, bpm=90.0, vocalness=0.2)
                evidence = build_profile_evidence(store)
                older = save_suggestions(evidence, focus_group_suggestions(), "codex")
                evidence["run_id"] = "new-generation"
                other = focus_group_suggestions()
                other[0]["suggestion_id"] = "new-lower-vocalness"
                newer = save_suggestions(evidence, other, "codex")
                store.close()
                os.utime(older, (100, 100))
                os.utime(newer, (200, 200))
                runner = CliRunner()
                before = runner.invoke(app, ["profile", "inspect", "--json"])
                self.assertEqual(before.exit_code, 0, before.output)
                groups_before = {group["group_id"]: group["run_id"] for group in json.loads(before.output)["suggestion_groups"]}
                result = runner.invoke(app, ["profile", "dismiss", "focus-lower-vocalness"])
                self.assertEqual(result.exit_code, 0, result.output)
                after = runner.invoke(app, ["profile", "inspect", "--json"])
                self.assertEqual(after.exit_code, 0, after.output)
                groups_after = {group["group_id"]: group["run_id"] for group in json.loads(after.output)["suggestion_groups"]}
                self.assertEqual(set(groups_before.values()), set(groups_after.values()))
                self.assertEqual(
                    [key for key, run in groups_before.items() if run == "new-generation"],
                    [key for key, run in groups_after.items() if run == "new-generation"],
                )
                self.assertNotEqual(groups_after, groups_before)

    def test_unknown_rule_or_suggestion_reports_error_without_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}, clear=True):
                store, _ = populated_store(tmp, loudness=-13.0, bpm=90.0, vocalness=0.2)
                summary = store.profile_summary()
                for command in (["remove-rule", "999", "--confirm"], ["dismiss", "missing"]):
                    result = CliRunner().invoke(app, ["profile", *command])
                    self.assertEqual(result.exit_code, 2, result.output)
                    self.assertNotIn("Traceback", plain_output(result.output))
                    self.assertIn("No active profile rule" if command[0] == "remove-rule" else "No pending profile suggestion", plain_output(result.output))
                    self.assertEqual(store.profile_summary(), summary)
                store.close()

    def test_profile_evidence_omits_paths_and_secrets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home"), "DEEPSEEK_API_KEY": "secret"}, clear=True):
                store, track_id = populated_store(tmp, loudness=-8.0, bpm=120.0, vocalness=0.2)
                session_id = store.save_session(plan_session("focus 30m"))
                store.record_feedback("too-loud", session_id=session_id, track_id=track_id)

                evidence = build_profile_evidence(store)
                text = json.dumps(evidence, ensure_ascii=False)

                self.assertNotIn(str(Path(tmp)), text)
                self.assertNotIn("secret", text)
                self.assertIn("too-loud", text)
                self.assertIn("quiet song - artist", text)
                store.close()

    def test_deterministic_suggestions_use_feedback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}, clear=True):
                store, track_id = populated_store(tmp, loudness=-8.0, bpm=120.0, vocalness=0.2)
                session_id = store.save_session(plan_session("focus 30m"))
                store.record_feedback("too-loud", session_id=session_id, track_id=track_id)
                store.set_track_reaction(track_id, "liked")

                suggestions = deterministic_suggestions(build_profile_evidence(store))

                self.assertIn("prefer_lower_loudness", {item["rule_type"] for item in suggestions})
                self.assertIn("prefer_lower_vocalness", {item["rule_type"] for item in suggestions})
                store.close()

    def test_current_reactions_are_profile_evidence_and_override_legacy_likes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home")}, clear=True):
                store, track_id = populated_store(tmp, loudness=-18.0, bpm=90.0, vocalness=0.2)
                session_id = store.save_session(plan_session("focus 30m"))
                store.record_feedback("like", session_id=session_id, track_id=track_id)
                store.set_track_reaction(track_id, "disliked")

                evidence = build_profile_evidence(store)
                suggestions = deterministic_suggestions(evidence)
                rendered = json.dumps(evidence, ensure_ascii=False)

                self.assertEqual(evidence["track_reactions"][0]["reaction"], "disliked")
                self.assertTrue(evidence["current_reactions_are_authoritative"])
                self.assertNotIn(str(Path(tmp)), rendered)
                self.assertNotIn("prefer_lower_vocalness", {item["rule_type"] for item in suggestions})

                store.set_track_reaction(track_id, "liked")
                suggestions = deterministic_suggestions(build_profile_evidence(store))
                self.assertIn("prefer_lower_vocalness", {item["rule_type"] for item in suggestions})
                store.close()

    def test_profile_suggest_llm_requires_confirm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home), "DEEPSEEK_API_KEY": "secret"}, clear=True):
                result = CliRunner().invoke(app, ["profile", "suggest", "--llm"])

                self.assertNotEqual(result.exit_code, 0)
                self.assertIn("requires --confirm", plain_output(result.output))
                result = CliRunner().invoke(app, ["profile", "suggest", "--llm", "--memory"])
                self.assertNotEqual(result.exit_code, 0)
                self.assertFalse((home / "profile" / "memory.md").exists())

    def test_profile_suggest_llm_writes_pending_suggestions(self) -> None:
        body = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "suggestions": [
                                    {
                                        "suggestion_id": "focus-lower-loudness",
                                        "scope": "focus",
                                        "rule_type": "prefer_lower_loudness",
                                        "target": "loudness",
                                        "threshold": -12.0,
                                        "weight": 0.7,
                                        "confidence": "medium",
                                        "rationale": "The user marked focus tracks as too loud.",
                                        "evidence_count": 1,
                                    }
                                ]
                            }
                        )
                    }
                }
            ]
        }
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(body).encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home"), "DEEPSEEK_API_KEY": "secret"}, clear=True):
                store, track_id = populated_store(tmp, loudness=-8.0, bpm=120.0, vocalness=0.2)
                session_id = store.save_session(plan_session("focus 30m"))
                store.record_feedback("too-loud", session_id=session_id, track_id=track_id)
                store.close()
                with patch("tonepath.profile.urllib.request.urlopen", return_value=response):
                    result = CliRunner().invoke(app, ["profile", "suggest", "--llm", "--confirm"])

                self.assertEqual(result.exit_code, 0, result.output)
                suggestion_paths = list((Path(tmp) / "home" / "cache" / "profile").glob("*/suggestions.json"))
                self.assertTrue(suggestion_paths)
                self.assertIn("focus-lower-loudness", suggestion_paths[0].read_text(encoding="utf-8"))

    def test_profile_memory_write_preserves_human_notes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                store, track_id = populated_store(tmp, loudness=-8.0, bpm=120.0, vocalness=0.2)
                session_id = store.save_session(plan_session("focus 30m"))
                store.record_feedback("too-loud", session_id=session_id, track_id=track_id)
                store.close()

                result = CliRunner().invoke(app, ["profile", "memory", "write"])
                self.assertEqual(result.exit_code, 0, result.output)
                memory_path = home / "profile" / "memory.md"
                text = memory_path.read_text(encoding="utf-8")
                edited = text.replace(
                    "Add personal listening notes here. Tonepath preserves this section when regenerating the file.",
                    "I prefer focus music that stays in the background.",
                )
                memory_path.write_text(edited, encoding="utf-8")

                result = CliRunner().invoke(app, ["profile", "memory", "write"])
                self.assertEqual(result.exit_code, 0, result.output)

                updated = memory_path.read_text(encoding="utf-8")
                self.assertIn("I prefer focus music that stays in the background.", updated)
                self.assertIn("too-loud", updated)
                self.assertNotIn(str(Path(tmp)), updated)

    def test_profile_memory_write_handles_malformed_human_notes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                memory_path = home / "profile" / "memory.md"
                memory_path.parent.mkdir(parents=True)
                memory_path.write_text("<!-- tonepath:human-notes:start -->\nunfinished note", encoding="utf-8")

                result = CliRunner().invoke(app, ["profile", "memory", "write"])

                self.assertNotEqual(result.exit_code, 0)
                self.assertIn("not overwritten", plain_output(result.output))
                self.assertEqual(memory_path.read_text(), "<!-- tonepath:human-notes:start -->\nunfinished note")

    def test_profile_evidence_write_creates_markdown_without_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home), "DEEPSEEK_API_KEY": "secret"}, clear=True):
                store, track_id = populated_store(tmp, loudness=-8.0, bpm=120.0, vocalness=0.2)
                session_id = store.save_session(plan_session("focus 30m"))
                store.record_feedback("too-loud", session_id=session_id, track_id=track_id)
                store.close()

                result = CliRunner().invoke(app, ["profile", "evidence", "write"])

                self.assertEqual(result.exit_code, 0, result.output)
                latest = home / "profile" / "evidence" / "latest.md"
                text = latest.read_text(encoding="utf-8")
                self.assertIn("Tonepath Profile Evidence", text)
                self.assertIn("too-loud", text)
                self.assertIn("quiet song - artist", text)
                self.assertNotIn(str(Path(tmp)), text)
                self.assertNotIn("secret", text)

    def test_profile_suggest_llm_with_memory_sends_markdown_context(self) -> None:
        body = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "suggestions": [
                                    {
                                        "suggestion_id": "focus-lower-loudness",
                                        "scope": "focus",
                                        "rule_type": "prefer_lower_loudness",
                                        "target": "loudness",
                                        "threshold": -12.0,
                                        "weight": 0.7,
                                        "confidence": "medium",
                                        "rationale": "The user marked focus tracks as too loud.",
                                        "evidence_count": 1,
                                    }
                                ]
                            }
                        )
                    }
                }
            ]
        }
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(body).encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home), "DEEPSEEK_API_KEY": "secret"}, clear=True):
                store, track_id = populated_store(tmp, loudness=-8.0, bpm=120.0, vocalness=0.2)
                session_id = store.save_session(plan_session("focus 30m"))
                store.record_feedback("too-loud", session_id=session_id, track_id=track_id)
                store.close()
                memory = home / "memory" / "profile.md"
                memory.parent.mkdir()
                memory.write_text("# My edited profile\nQuiet rhythm\n/Users/example/private")
                self.assertEqual(CliRunner().invoke(app, ["memory", "add", "raw note"]).exit_code, 0)
                with patch("tonepath.profile.urllib.request.urlopen", return_value=response) as mocked:
                    result = CliRunner().invoke(app, ["profile", "suggest", "--llm", "--confirm", "--memory"])

                self.assertEqual(result.exit_code, 0, result.output)
                request = mocked.call_args.args[0]
                payload = json.loads(request.data.decode("utf-8"))
                user_message = json.loads(payload["messages"][1]["content"])
                self.assertIn("profile_memory_markdown", user_message)
                self.assertIn("Quiet rhythm", user_message["profile_memory_markdown"])
                self.assertIn("[redacted-absolute-path]", user_message["profile_memory_markdown"])
                self.assertNotIn("raw note", str(user_message))
                self.assertIn("too-loud", str(user_message["profile_evidence_json"]))
                self.assertFalse((home / "profile").exists())
                self.assertIn("/Users/example/private", memory.read_text())

    def test_llm_profile_prompt_contains_rule_guidance(self) -> None:
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({"choices": [{"message": {"content": "{\"suggestions\": []}"}}]}).encode("utf-8")
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "secret"}, clear=True):
            with patch("tonepath.profile.urllib.request.urlopen", return_value=response) as mocked:
                suggestions = suggest_with_llm({"run_id": "r1", "feedback_events": []}, memory_context="# Tonepath Profile Memory")

        self.assertEqual(suggestions, [])
        request = mocked.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        system_prompt = payload["messages"][0]["content"]
        self.assertIn("too-loud feedback and known loudness", system_prompt)
        self.assertIn("liked low-vocalness track", system_prompt)
        self.assertIn("BPM >= 135", system_prompt)
        self.assertIn("Supported rule_type values", system_prompt)

    def test_invalid_llm_suggestion_is_rejected(self) -> None:
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "suggestions": [
                                        {
                                            "suggestion_id": "bad",
                                            "scope": "focus",
                                            "rule_type": "invent_music_fact",
                                            "target": "genre",
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ]
            }
        ).encode("utf-8")
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "secret"}, clear=True):
            with patch("tonepath.profile.urllib.request.urlopen", return_value=response):
                with self.assertRaisesRegex(RuntimeError, "Unsupported profile rule type"):
                    suggest_with_llm({"run_id": "r1", "feedback_events": []})

    def test_profile_suggest_llm_invalid_suggestion_has_clear_error(self) -> None:
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "suggestions": [
                                        {
                                            "suggestion_id": "bad",
                                            "scope": "focus",
                                            "rule_type": "",
                                            "target": "loudness",
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ]
            }
        ).encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"TONEPATH_HOME": str(Path(tmp) / "home"), "DEEPSEEK_API_KEY": "secret"}, clear=True):
                store, track_id = populated_store(tmp, loudness=-8.0, bpm=120.0, vocalness=0.2)
                session_id = store.save_session(plan_session("focus 30m"))
                store.record_feedback("too-loud", session_id=session_id, track_id=track_id)
                store.close()
                with patch("tonepath.profile.urllib.request.urlopen", return_value=response):
                    result = CliRunner().invoke(app, ["profile", "suggest", "--llm", "--confirm", "--memory"])

                self.assertNotEqual(result.exit_code, 0)
                output = plain_output(result.output)
                self.assertIn("Unsupported profile rule type", output)
                self.assertNotIn("Traceback", output)

    def test_profile_apply_affects_selector_reasons(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                store, track_id = populated_store(tmp, loudness=-8.0, bpm=120.0, vocalness=0.2)
                session_id = store.save_session(plan_session("focus 30m"))
                store.record_feedback("too-loud", session_id=session_id, track_id=track_id)
                evidence = build_profile_evidence(store)
                suggestions = deterministic_suggestions(evidence)

                save_suggestions(evidence, suggestions, "deterministic")
                result = CliRunner().invoke(app, ["profile", "apply", "focus-lower-loudness"])
                self.assertEqual(result.exit_code, 0, result.output)

                track = store.list_tracks()[0]
                phase = plan_session("focus 30m").phases[-1]
                candidate = score_track(store, track, phase)

                self.assertTrue(any("profile rule:" in reason for reason in candidate.reasons))
                self.assertEqual(store.profile_summary()["profile_rules"], 1)
                store.close()

    def test_profile_inspect_reports_no_feedback_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                result = CliRunner().invoke(app, ["profile", "inspect", "--json"])

                self.assertEqual(result.exit_code, 0, result.output)
                payload = json.loads(result.output)
                self.assertEqual(payload["readiness"], "No feedback yet")
                self.assertEqual(payload["active_rules"], [])
                self.assertEqual(payload["pending_suggestions"], [])
                self.assertEqual(payload["memory"]["path"], str(home / "memory" / "profile.md"))
                self.assertFalse(payload["memory"]["exists"])

    def test_profile_inspect_text_reports_canonical_memory_profile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                result = CliRunner().invoke(app, ["profile", "inspect"])

                self.assertEqual(result.exit_code, 0, result.output)
                output = plain_output(result.output)
                compact = re.sub(r"\s+", "", output)
                self.assertIn(f"Memoryprofile:{home / 'memory' / 'profile.md'}(missing)", compact)
                self.assertNotIn(str(home / "profile" / "memory.md"), compact)

    def test_profile_inspect_shows_pending_suggestion_apply_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                store, track_id = populated_store(tmp, loudness=-8.0, bpm=120.0, vocalness=0.2)
                session_id = store.save_session(plan_session("focus 30m"))
                store.record_feedback("too-loud", session_id=session_id, track_id=track_id)
                evidence = build_profile_evidence(store)
                suggestions = deterministic_suggestions(evidence)
                save_suggestions(evidence, suggestions, "deterministic")
                store.close()

                result = CliRunner().invoke(app, ["profile", "inspect"])

                self.assertEqual(result.exit_code, 0, result.output)
                output = plain_output(result.output)
                self.assertIn("Profile readiness: Suggestions pending", output)
                self.assertIn("uv run tonepath profile apply focus-lower-loudness", output)
                self.assertIn("focus prefers quieter tracks", output.lower())

    def test_profile_inspect_json_shows_active_rule_details(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                store, track_id = populated_store(tmp, loudness=-8.0, bpm=120.0, vocalness=0.2)
                session_id = store.save_session(plan_session("focus 30m"))
                store.record_feedback("too-loud", session_id=session_id, track_id=track_id)
                evidence = build_profile_evidence(store)
                suggestions = deterministic_suggestions(evidence)
                save_suggestions(evidence, suggestions, "deterministic")
                store.close()

                apply_result = CliRunner().invoke(app, ["profile", "apply", "focus-lower-loudness"])
                self.assertEqual(apply_result.exit_code, 0, apply_result.output)
                result = CliRunner().invoke(app, ["profile", "inspect", "--json"])

                self.assertEqual(result.exit_code, 0, result.output)
                payload = json.loads(result.output)
                self.assertEqual(payload["readiness"], "Active profile rules")
                rule = payload["active_rules"][0]
                self.assertEqual(rule["remove_command"], f"uv run tonepath profile remove-rule {rule['id']} --confirm")
                self.assertEqual(rule["scope"], "focus")
                self.assertEqual(rule["rule_type"], "prefer_lower_loudness")
                self.assertEqual(rule["target"], "loudness")
                self.assertEqual(rule["threshold"], -12.0)
                self.assertEqual(rule["weight"], 0.7)
                self.assertEqual(rule["source"], "deterministic-profile")
                self.assertEqual(rule["confidence"], "medium")
                self.assertIn("focus prefers quieter tracks", rule["rationale"].lower())
                self.assertEqual(rule["evidence_count"], 1)
                self.assertEqual(payload["pending_suggestions"], [])
                self.assertIn("evidence", payload)

    def test_profile_inspect_json_handles_malformed_active_rule(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                store = TonepathStore()
                store.upsert_profile_rule(
                    ProfileRule(
                        id=None,
                        key="bad-rule",
                        value="{not json",
                        source="test",
                        confidence="low",
                    )
                )
                store.close()

                result = CliRunner().invoke(app, ["profile", "inspect", "--json"])

                self.assertEqual(result.exit_code, 0, result.output)
                payload = json.loads(result.output)
                rule = payload["active_rules"][0]
                self.assertEqual(rule["key"], "bad-rule")
                self.assertEqual(rule["scope"], "global")
                self.assertEqual(rule["rule_type"], "unknown")
                self.assertEqual(rule["target"], "unknown")
                self.assertTrue(rule["parse_error"])

    def test_profile_inspect_keeps_unapplied_suggestions_pending_after_apply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                store, track_id = populated_store(tmp, loudness=-8.0, bpm=120.0, vocalness=0.2)
                session_id = store.save_session(plan_session("focus 30m"))
                store.record_feedback("too-loud", session_id=session_id, track_id=track_id)
                store.set_track_reaction(track_id, "liked")
                evidence = build_profile_evidence(store)
                save_suggestions(evidence, deterministic_suggestions(evidence), "deterministic")
                store.close()

                apply_result = CliRunner().invoke(app, ["profile", "apply", "focus-lower-loudness"])
                self.assertEqual(apply_result.exit_code, 0, apply_result.output)
                result = CliRunner().invoke(app, ["profile", "inspect", "--json"])

                self.assertEqual(result.exit_code, 0, result.output)
                payload = json.loads(result.output)
                pending_ids = {item["suggestion_id"] for item in payload["pending_suggestions"]}
                self.assertNotIn("focus-lower-loudness", pending_ids)
                self.assertIn("global-lower-vocalness", pending_ids)

    def test_profile_inspect_shows_suggestion_group_apply_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                store, _ = populated_store(tmp, loudness=-13.0, bpm=90.0, vocalness=0.2)
                evidence = build_profile_evidence(store)
                save_suggestions(evidence, focus_group_suggestions(), "codex")
                store.close()

                result = CliRunner().invoke(app, ["profile", "inspect", "--json"])

                self.assertEqual(result.exit_code, 0, result.output)
                payload = json.loads(result.output)
                group = payload["suggestion_groups"][0]
                self.assertTrue(group["group_id"].startswith("focus-profile-group-"))
                self.assertEqual(group["rules"], ["prefer_lower_vocalness", "demote_high_bpm"])
                self.assertEqual(group["apply_command"], f"uv run tonepath profile apply-group {group['group_id']}")
                self.assertEqual(group["hint"], "Apply together for low-vocal / low-stimulation focus preferences.")

    def test_profile_apply_group_applies_companion_rules_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                store, _ = populated_store(tmp, loudness=-13.0, bpm=90.0, vocalness=0.2)
                evidence = build_profile_evidence(store)
                save_suggestions(evidence, focus_group_suggestions(), "codex")
                store.close()

                inspect = CliRunner().invoke(app, ["profile", "inspect", "--json"])
                group_id = json.loads(inspect.output)["suggestion_groups"][0]["group_id"]
                result = CliRunner().invoke(app, ["profile", "apply-group", group_id])
                self.assertEqual(result.exit_code, 0, result.output)
                output = plain_output(result.output)
                self.assertIn("Applied: focus-lower-vocalness, focus-demote-high-bpm", output)

                inspect_result = CliRunner().invoke(app, ["profile", "inspect", "--json"])
                self.assertEqual(inspect_result.exit_code, 0, inspect_result.output)
                payload = json.loads(inspect_result.output)
                rule_types = {rule["rule_type"] for rule in payload["active_rules"]}
                self.assertEqual(rule_types, {"prefer_lower_vocalness", "demote_high_bpm"})
                self.assertEqual(payload["pending_suggestions"], [])
                self.assertEqual(payload["suggestion_groups"], [])

                second = CliRunner().invoke(app, ["profile", "apply-group", group_id])
                self.assertEqual(second.exit_code, 0, second.output)
                second_output = plain_output(second.output)
                self.assertIn("Applied: none", second_output)
                self.assertIn("Skipped already active: focus-lower-vocalness, focus-demote-high-bpm", second_output)

    def test_profile_delete_all_clears_pending_suggestions_but_keeps_non_profile_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                store, track_id = populated_store(tmp, loudness=-8.0, bpm=120.0, vocalness=0.2)
                session_id = store.save_session(plan_session("focus 30m"))
                store.record_feedback("too-loud", session_id=session_id, track_id=track_id)
                evidence = build_profile_evidence(store)
                save_suggestions(evidence, deterministic_suggestions(evidence), "deterministic")
                store.close()
                memory_result = CliRunner().invoke(app, ["profile", "memory", "write"])
                self.assertEqual(memory_result.exit_code, 0, memory_result.output)
                (home / "cache" / "models").mkdir(parents=True)
                (home / "cache" / "models" / "keep.txt").write_text("model cache", encoding="utf-8")
                (home / "cache" / "separated").mkdir(parents=True)
                (home / "cache" / "separated" / "keep.txt").write_text("separated cache", encoding="utf-8")

                delete_result = CliRunner().invoke(app, ["profile", "delete", "--all"])
                inspect_result = CliRunner().invoke(app, ["profile", "inspect", "--json"])

                self.assertEqual(delete_result.exit_code, 0, delete_result.output)
                self.assertIn("pending suggestions", plain_output(delete_result.output))
                self.assertEqual(inspect_result.exit_code, 0, inspect_result.output)
                payload = json.loads(inspect_result.output)
                self.assertEqual(payload["readiness"], "No feedback yet")
                self.assertEqual(payload["active_rules"], [])
                self.assertEqual(payload["pending_suggestions"], [])
                self.assertEqual(payload["suggestion_groups"], [])
                self.assertFalse((home / "cache" / "profile").exists())
                self.assertFalse((home / "profile").exists())
                self.assertTrue((home / "cache" / "models" / "keep.txt").exists())
                self.assertTrue((home / "cache" / "separated" / "keep.txt").exists())

    def test_cli_feedback_points_to_profile_suggest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                store, track_id = populated_store(tmp, loudness=-18.0, bpm=90.0, vocalness=0.2)
                store.close()

                result = CliRunner().invoke(app, ["feedback", "like", str(track_id)])

                self.assertEqual(result.exit_code, 0, result.output)
                output = plain_output(result.output)
                self.assertIn("Liked; future Requests will remember this track.", output)

    def test_cli_feedback_points_to_profile_inspect_when_suggestions_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}, clear=True):
                store, track_id = populated_store(tmp, loudness=-8.0, bpm=120.0, vocalness=0.2)
                session_id = store.save_session(plan_session("focus 30m"))
                store.set_app_state("current_session_id", str(session_id))
                store.record_feedback("too-loud", session_id=session_id, track_id=track_id)
                evidence = build_profile_evidence(store)
                save_suggestions(evidence, deterministic_suggestions(evidence), "deterministic")
                store.close()

                result = CliRunner().invoke(app, ["feedback", "like", str(track_id)])

                self.assertEqual(result.exit_code, 0, result.output)
                output = plain_output(result.output)
                self.assertIn("Liked; future Requests will remember this track.", output)

    def test_roadmap_documents_profile_visibility_loop(self) -> None:
        roadmap = (Path(__file__).resolve().parents[1] / "docs" / "tonepath-private-radio-agent-roadmap.md").read_text(encoding="utf-8")

        self.assertIn("Profile and Memory loops now exist", roadmap)
        self.assertIn("tonepath history list", roadmap)
        self.assertIn("tonepath history replay", roadmap)
        self.assertIn("tonepath history export", roadmap)


def populated_store(tmp: str, loudness: float, bpm: float, vocalness: float) -> tuple[TonepathStore, int]:
    store = TonepathStore()
    path = Path(tmp) / "quiet.mp3"
    path.write_bytes(b"fake")
    track_id = store.upsert_track(
        Track(
            id=None,
            path=path,
            file_hash="hash",
            mtime=1.0,
            title="quiet song",
            artist="artist",
            album=None,
            genre="ambient",
            duration=180.0,
            format="mp3",
        )
    )
    store.upsert_features(
        TrackFeatures(
            track_id=track_id,
            bpm=bpm,
            loudness=loudness,
            energy=0.4,
            vocalness=vocalness,
            feature_source="model-essentia-voice-instrumental",
            confidence="high",
        )
    )
    return store, track_id


def focus_group_suggestions() -> list[dict[str, object]]:
    """Return paired focus profile suggestions for group tests."""

    return [
        {
            "suggestion_id": "focus-lower-vocalness",
            "scope": "focus",
            "rule_type": "prefer_lower_vocalness",
            "target": "vocalness",
            "threshold": 0.35,
            "weight": 0.6,
            "confidence": "high",
            "source": "codex-profile",
            "rationale": "Focus feedback favors low-vocalness tracks.",
            "evidence_count": 2,
        },
        {
            "suggestion_id": "focus-demote-high-bpm",
            "scope": "focus",
            "rule_type": "demote_high_bpm",
            "target": "bpm",
            "threshold": 135.0,
            "weight": 0.8,
            "confidence": "medium",
            "source": "codex-profile",
            "rationale": "Focus feedback demotes fast, overstimulating tracks.",
            "evidence_count": 1,
        },
    ]
