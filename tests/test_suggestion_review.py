"""End-to-end identity checks for cached preference suggestions."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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
        for change in group["changes"]:
            self.assertIn(change, result.output)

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
        with self.assertRaisesRegex(RuntimeError, "apply-group"):
            apply_suggestion(store, "demote_high_bpm")
        self.assertEqual(store.list_profile_rules(), [])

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
            table = app.query_one("#memory-suggestions")
            preview = "\n".join(table.render_line(i).text for i in range(table.size.height))
            for change in ("3 changes", "Less voice", "Lower energy", "Reduce fast tracks"):
                self.assertIn(change, preview)
            await pilot.press("enter")
            self.assertEqual(len(app.store.list_profile_rules()), 3)
