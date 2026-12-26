"""Check the actual data passed to external processing and caches."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from tonepath.db import TonepathStore
from tonepath.memory import build_memory_evidence, consolidate_memory_with_llm, write_memory_evidence
from tonepath.planner import plan_session
from tonepath.profile import build_profile_evidence, llm_profile_payload, profile_codex_prompt, write_profile_evidence
from tests.test_reactions import add_track


class EvidencePrivacyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.secret = "synthetic-private-key"
        self.path = "/Users/test/Private Music/one.mp3"
        self.enterContext(patch.dict(os.environ, {
            "TONEPATH_HOME": str(self.home), "DEEPSEEK_API_KEY": self.secret,
        }, clear=True))

    def test_nested_feedback_and_reactions_are_sanitized(self) -> None:
        store = TonepathStore()
        self.addCleanup(store.close)
        track_id = add_track(store, str(self.home), "song.mp3", artist=self.secret, title=self.path)
        store.set_track_reaction(track_id, "liked")
        session = store.save_session(plan_session("private narrative about focus"))
        store.record_feedback("skip", session_id=session, track_id=track_id)
        for evidence, write in ((build_profile_evidence(store), write_profile_evidence),
                                (build_memory_evidence(store), write_memory_evidence)):
            self.assertTrue(evidence["privacy"]["contains_api_keys"])
            self.assertTrue(evidence["privacy"]["contains_absolute_paths"])
            body = write(evidence).read_text()
            for raw in ("private narrative", self.secret, "one.mp3", "/Users/test"):
                self.assertNotIn(raw, body)
        self.assertEqual(store.get_track(track_id).artist, self.secret)
        self.assertIn("private narrative", store.history_session_row(session)["prompt"])

    def test_cache_and_external_boundaries_recheck_late_context(self) -> None:
        raw = f"note {self.secret} {self.path}"
        evidence = {"run_id": "test", "nested": [{"label": raw}]}
        markdown = self.home / "notes.md"
        markdown.write_text(raw)
        path = write_profile_evidence(evidence)
        prompt = profile_codex_prompt(path, web=False, memory_paths=[markdown])
        self.assertNotIn(str(markdown), prompt)
        self.assertEqual(markdown.read_text(), raw)
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({
            "choices": [{"message": {"content": json.dumps({"profile_markdown": "# Test"})}}]
        }).encode()
        with patch("tonepath.memory.urllib.request.urlopen", return_value=response) as send:
            consolidate_memory_with_llm(evidence)
        for body in (send.call_args.args[0].data.decode(), llm_profile_payload(evidence, raw),
                     path.read_text(), path.with_name("context.md").read_text(),
                     write_memory_evidence(evidence).read_text()):
            self.assertNotIn(self.secret, body)
            self.assertNotIn("one.mp3", body)
            self.assertIn("[redacted-absolute-path]", body)
