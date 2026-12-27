"""End-to-end identity checks for cached preference suggestions."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from textual import events
from textual.widgets import Button, DataTable, Static
from typer.testing import CliRunner

from tonepath import config
from tonepath.cli import app
from tonepath.db import TonepathStore
from tonepath.profile import apply_suggestion, apply_suggestion_group, pending_suggestion_groups, save_suggestions
from tonepath.tui import TonepathApp


def save_batch(run: str, *rules: str) -> Path:
    """Create a generation of suggestions with the same scope."""

    rows = [{"scope": "focus", "suggestion_id": rule, "rule_type": rule} for rule in rules]
    return save_suggestions({"run_id": run}, rows, "test")


class SuggestionReviewTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.dict(os.environ, {"TONEPATH_HOME": home}, clear=True))
        config.write_config(config.preset_config("private"))

    def test_filtered_generations_apply_only_the_reviewed_rules(self) -> None:
        store = TonepathStore()
        self.addCleanup(store.close)
        for n, rule in enumerate(("prefer_lower_energy", "demote_high_bpm", "prefer_lower_vocalness"), 1):
            path = save_batch(str(n), rule)
            os.utime(path, (n, n))
        newest, middle, _ = pending_suggestion_groups()
        apply_suggestion_group(store, newest["group_id"])
        refreshed = pending_suggestion_groups()
        self.assertEqual(refreshed[0]["group_id"], middle["group_id"])
        apply_suggestion_group(store, refreshed[0]["group_id"])
        self.assertEqual({r.key for r in store.list_profile_rules()}, {
            "focus:prefer_lower_vocalness:vocalness", "focus:demote_high_bpm:bpm",
        })

    def test_inspect_shows_complete_command_at_normal_terminal_width(self) -> None:
        save_batch("pair", "prefer_lower_energy", "demote_high_bpm")
        group = pending_suggestion_groups()[0]
        result = CliRunner().invoke(app, ["profile", "inspect"], terminal_width=80)
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn(group["apply_command"], result.output)
        self.assertIn("Prefer lower-energy tracks", result.output)
        self.assertIn("Rank tracks lower at", result.output)
        self.assertNotIn("weight ", result.output)
        raw = CliRunner().invoke(app, ["profile", "inspect", "--json"])
        self.assertEqual(json.loads(raw.output)["suggestion_groups"], [group])
        self.assertIn("weight ", group["changes"][0])

    def test_global_artist_is_literal_in_review_and_removal_preview(self) -> None:
        save_suggestions({"run_id": "artist"}, [{
            "suggestion_id": "artist", "scope": "global", "rule_type": "prefer_artist",
            "target": "[blue] Trio", "rationale": "Often liked.", "confidence": "high",
        }], "deterministic")
        cli = CliRunner()
        pending = cli.invoke(app, ["profile", "inspect"])
        self.assertEqual(cli.invoke(app, ["profile", "apply", "artist"]).exit_code, 0)
        active = cli.invoke(app, ["profile", "inspect"])
        preview = cli.invoke(app, ["profile", "remove-rule", "1"])
        for result in (pending, active, preview):
            self.assertEqual(result.exit_code, 0, result.output)
            self.assertIn("All stages", result.output)
            self.assertIn("Prefer tracks by [blue] Trio", result.output)
            self.assertIn("Local feedback", result.output)
            self.assertIn("Often liked.", result.output)

    async def test_review_keeps_confidence_per_change_and_count_in_sync(self) -> None:
        save_suggestions({"run_id": "mixed"}, [
            {"scope": "focus", "rule_type": "prefer_lower_vocalness", "confidence": "high",
             "rationale": "人声容易分心。"},
            {"scope": "focus", "rule_type": "demote_high_bpm", "threshold": 135, "confidence": "low",
             "rationale": "Fast songs distract."},
            {"scope": "global", "rule_type": "prefer_lower_loudness", "confidence": "medium"},
        ], "memory-llm")
        player = TonepathApp()
        async with player.run_test(size=(80, 24)) as pilot:
            await pilot.press("ctrl+g")
            detail = player.query_one("#preference-detail", Static)
            apply = player.query_one("#apply-suggestion", Button)
            self.assertEqual(apply.label.plain, "Apply 2 changes")
            preview = detail.render().plain
            self.assertIn("Focus stage only", preview)
            self.assertIn("Memory", preview)
            self.assertIn("人声容易分心。", preview)
            self.assertIn("Prefer less prominent vocals", preview)
            self.assertIn("High confidence", preview)
            self.assertIn("135 BPM and above", preview)
            self.assertIn("Low confidence", preview)
            self.assertNotIn("weight ", preview)
            await pilot.press("down")
            self.assertIn("Prefer quieter tracks", detail.render().plain)
            self.assertEqual(apply.label.plain, "Apply 1 change")
            await pilot.press("k")
            self.assertIn("Apply 2 changes", apply.render_line(0).text)
            await pilot.press("enter")
            self.assertEqual(len(player.store.list_profile_rules()), 2)
            self.assertEqual(apply.label.plain, "Apply 1 change")
            await pilot.press("ctrl+p")
            self.assertIn("Focus stage only", detail.render().plain)
            self.assertLessEqual(apply.parent.region.bottom, player.query_one("#event-log").region.y)
            rules = player.query_one("#profile-rules", DataTable)
            self.assertGreater(rules.scrollable_content_region.height, 0)
            self.assertFalse(rules.show_horizontal_scrollbar)
            self.assertIn("Less voice", rules.render_line(0).text)
            await pilot.press("w")
            player.post_message(events.Key("ctrl+p", None))
            player.post_message(events.Key("down", None))
            await pilot.pause()
            self.assertIn("135 BPM", detail.render().plain)

    def test_partial_group_requires_fresh_confirmation(self) -> None:
        store = TonepathStore()
        self.addCleanup(store.close)
        save_batch("pair", "prefer_lower_energy", "demote_high_bpm")
        pair = pending_suggestion_groups()[0]
        save_batch("single", "prefer_lower_energy")
        single = next(group for group in pending_suggestion_groups() if group["run_id"] == "single")
        apply_suggestion_group(store, single["group_id"])
        with self.assertRaises(RuntimeError):
            apply_suggestion_group(store, pair["group_id"])
        self.assertEqual(len(store.list_profile_rules()), 1)
        apply_suggestion_group(store, pending_suggestion_groups()[0]["group_id"])
        self.assertEqual(len(store.list_profile_rules()), 2)

    def test_ambiguous_single_id_requires_an_explicit_batch(self) -> None:
        store = TonepathStore()
        self.addCleanup(store.close)
        save_batch("a", "demote_high_bpm")
        save_batch("b", "demote_high_bpm")
        inspected = CliRunner().invoke(app, ["profile", "inspect"])
        self.assertNotIn("profile apply demote_high_bpm", inspected.output)
        for group in pending_suggestion_groups():
            self.assertIn(group["apply_command"], inspected.output)
        with self.assertRaisesRegex(RuntimeError, "apply-group"):
            apply_suggestion(store, "demote_high_bpm")
        self.assertEqual(store.list_profile_rules(), [])

    async def test_long_review_can_be_paged_without_changing_what_enter_applies(self) -> None:
        save_suggestions({"run_id": "long"}, [
            {"scope": "focus", "rule_type": "prefer_lower_energy", "rationale": "A long reason. " * 30},
            {"scope": "global", "rule_type": "prefer_lower_loudness"},
        ], "deterministic")
        player = TonepathApp()
        async with player.run_test(size=(104, 30)) as pilot:
            await pilot.press("ctrl+g", "pagedown")
            scroll = player.query_one("#review-scroll")
            self.assertGreater(scroll.scroll_y, 0)
            await pilot.press("pageup")
            self.assertEqual(scroll.scroll_y, 0)
            await pilot.press("pagedown", "enter")
            self.assertEqual([r.key for r in player.store.list_profile_rules()], ["focus:prefer_lower_energy:energy"])

    def test_group_write_rolls_back_on_second_rule_failure(self) -> None:
        store = TonepathStore()
        self.addCleanup(store.close)
        save_batch("pair", "prefer_lower_energy", "demote_high_bpm")
        store.conn.execute("""
            CREATE TRIGGER reject_second BEFORE INSERT ON profile_rules WHEN NEW.key LIKE '%bpm'
            BEGIN SELECT RAISE(ABORT, 'test failure'); END
        """)
        with self.assertRaisesRegex(RuntimeError, "No changes"):
            apply_suggestion_group(store, pending_suggestion_groups()[0]["group_id"])
        self.assertEqual(store.list_profile_rules(), [])

    async def test_enter_refreshes_changed_selection_without_applying_it(self) -> None:
        save_batch("one", "demote_high_bpm")
        app = TonepathApp()
        async with app.run_test(size=(130, 45)) as pilot:
            await pilot.press("ctrl+g")
            save_batch("one", "prefer_lower_energy", "prefer_lower_vocalness", "demote_high_bpm")
            await pilot.press("enter")
            self.assertEqual(app.store.list_profile_rules(), [])
            self.assertIn("review", app.memory_status_message.lower())
            self.assertEqual(len(app.memory_suggestions[0]["changes"]), 3)
            table = app.query_one("#memory-suggestions", DataTable)
            self.assertIn("3 changes", app.query_one("#apply-suggestion", Button).label.plain)
            preview = app.query_one("#preference-detail", Static).render().plain
            for change in ("Prefer less prominent vocals", "Prefer lower-energy tracks", "Rank tracks lower at"):
                self.assertIn(change, preview)
            self.assertTrue(table.has_focus)
            await pilot.press("enter")
            self.assertEqual(len(app.store.list_profile_rules()), 3)
