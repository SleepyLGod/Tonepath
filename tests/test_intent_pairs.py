"""Behavioral checks for the offline Request comparison suite."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from tonepath.cli import app


class IntentPairTest(unittest.TestCase):
    def test_packaged_pairs_cover_both_languages_without_network_or_library(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "empty"
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}), patch(
                "urllib.request.urlopen", side_effect=AssertionError("unexpected network")
            ):
                result = CliRunner().invoke(app, ["eval", "intent", "--pairs", "--json"])
            self.assertFalse(home.exists())
        self.assertEqual(result.exit_code, 0, result.output)
        report = json.loads(result.output)
        pairs = report["pairs"]
        self.assertEqual(len({p["id"] for p in pairs}), len(pairs))
        self.assertEqual({p["lang"] for p in pairs}, {"zh", "en"})
        self.assertEqual({p["mode"] for p in pairs}, {"local", "smart_fixture"})
        self.assertEqual(report["total"], len(pairs))
        self.assertEqual(report["passed"], sum(p["passed"] for p in pairs))
        self.assertEqual(report["failed"], len(pairs) - report["passed"])
        fields = set()
        for pair in pairs:
            with self.subTest(pair=pair["id"]):
                a, b = pair["cases"]
                for row in (a, b):
                    self.assertEqual("reply" in row, pair["mode"] == "smart_fixture")
                self.assertTrue(a["expected"])
                self.assertEqual(a["expected"].keys(), b["expected"].keys())
                self.assertNotEqual((a["prompt"], a.get("reply")), (b["prompt"], b.get("reply")))
                fields.update(a["expected"])
                for row in (a, b):
                    self.assertEqual(row["actual"].keys(), row["expected"].keys())
                    self.assertEqual(row["passed"], row["expected"] == row["actual"])
                self.assertEqual(pair["passed"], a["passed"] and b["passed"])
        self.assertEqual(fields, {"source_state", "target_state", "no_vocals", "quiet",
                                  "avoid_gloom", "time_mode", "duration_min"})

    def test_same_wrong_target_is_not_a_pass_and_text_reports_the_difference(self) -> None:
        pair = {"id": "test", "lang": "en", "cases": [
            {"prompt": "focus", "expected": {"target_state": "calm"}},
            {"prompt": "study", "expected": {"target_state": "calm"}},
        ]}
        with patch("tonepath.evaluation.load_intent_cases", return_value=[pair]):
            result = CliRunner().invoke(app, ["eval", "intent", "--pairs"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("failed 1", result.output)
        self.assertIn("target_state: expected calm, got focus", result.output)
        self.assertIn("study", result.output)

    def test_smart_fixtures_use_real_cleaning_and_planning_even_for_empty_replies(self) -> None:
        pair = {"id": "smart", "lang": "en", "cases": [
            {"prompt": "I need to unwind", "reply": {"target_state": " calm "}, "expected": {"target_state": "calm"}},
            {"prompt": "focus", "reply": {}, "expected": {"target_state": "focus"}},
        ]}
        with patch("tonepath.evaluation.load_intent_cases", return_value=[pair]):
            result = CliRunner().invoke(app, ["eval", "intent", "--pairs", "--json"])
        self.assertEqual(result.exit_code, 0, result.output)
        row = json.loads(result.output)["pairs"][0]
        self.assertEqual(row["mode"], "smart_fixture")
        self.assertTrue(row["passed"])
