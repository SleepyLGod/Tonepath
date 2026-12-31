"""Check the actual data passed to external processing and caches."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from tonepath.db import TonepathStore
from tonepath.evaluation import evaluate_audit, latest_codex_audit_for_prompt
from tonepath.llm import parse_prompt_with_llm
from tonepath.memory import (
    add_memory_log,
    begin_profile_task,
    build_memory_evidence,
    consolidate_memory_with_llm,
    memory_profile_path,
    read_memory_logs,
    write_memory_evidence,
)
from tonepath.planner import plan_session
from tonepath.privacy import export_personal_data
from tonepath.profile import build_profile_evidence, llm_profile_payload, profile_codex_prompt, write_profile_evidence
from tonepath.redaction import redact_memory_text
from tests.test_reactions import add_track


class EvidencePrivacyTest(unittest.TestCase):
    def setUp(self) -> None:
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.secret = "synthetic-private-key"
        self.path = "/Users/test/Private Music/one.mp3"
        self.enterContext(patch.dict(os.environ, {
            "TONEPATH_HOME": str(self.home), "DEEPSEEK_API_KEY": self.secret,
        }, clear=True))

    def test_chinese_text_against_paths_and_keys_at_processing_boundaries(self) -> None:
        raw = f"歌曲在{self.path}，想专注。密钥是sk-fake1234567890不要外发"
        add_memory_log(raw)
        store = TonepathStore()
        self.addCleanup(store.close)
        evidence = build_memory_evidence(store)
        self.assertTrue(evidence["privacy"]["contains_absolute_paths"])
        self.assertTrue(evidence["privacy"]["contains_api_keys"])
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{"choices":[{"message":{"content":"{}"}}]}'
        with patch("tonepath.llm.urllib.request.urlopen", return_value=response) as send:
            parse_prompt_with_llm(raw)
        export = export_personal_data(self.home / "export", store)
        for body in (json.loads(send.call_args.args[0].data)["messages"][1]["content"],
                     write_memory_evidence(evidence).read_text(), llm_profile_payload(evidence, raw),
                     (export / "memory/memory-log.jsonl").read_text()):
            self.assertNotIn("/Users", body)
            self.assertNotIn("one.mp3", body)
            self.assertNotIn("fake1234567890", body)
            self.assertIn("想专注", body)
            self.assertIn("不要外发", body)
        self.assertEqual(read_memory_logs()[0]["body"], raw)

    def test_path_and_token_boundaries(self) -> None:
        for prefix in ("Bearer\u3000", "api_key：\u3000"):
            self.assertEqual(redact_memory_text(f"{prefix}demo_value_128")[0], f"{prefix}[redacted-api-key]")
        for path in (r"C:\Music\song.wav", "C:/Music/song.wav", "/用户/音乐/曲目.flac", "/Volumes/My Drive/track.mp3"):
            self.assertEqual(redact_memory_text(f"播放{path}。再休息")[0], "播放[redacted-absolute-path]。再休息")
        jwt = ".".join(("a" * 24, "b" * 24, "c" * 16))
        self.assertEqual(redact_memory_text(f"测试{jwt}结束")[0], "测试[redacted-api-key]结束")
        normal = "听听 R&B / jazz，https://example.org/music/live 和 ./mix/song.wav 或 artist/album/title"
        self.assertEqual(redact_memory_text(normal)[0], normal)

    def test_audit_redacts_prompt_and_metadata_without_mixing_different_requests(self) -> None:
        store = TonepathStore()
        self.addCleanup(store.close)
        add_track(store, str(self.home), "song.mp3", artist=self.secret, title=self.path)
        prompt = f"专注，歌曲在{self.path}"
        audit = evaluate_audit(store, prompt, 1)
        path = Path(audit["evidence_path"])
        self.assertTrue(audit["candidates"])
        for raw in (self.secret, "syntheticprivatekey", "one.mp3", "privatemusic"):
            self.assertNotIn(raw, path.read_text())
        with patch("tonepath.evaluation.load_codex_audit_result", return_value={}):
            path.with_name("codex-result.json").write_text("{}")
            self.assertIsNotNone(latest_codex_audit_for_prompt(prompt))
            self.assertIsNone(latest_codex_audit_for_prompt(prompt.replace("one.mp3", "two.mp3")))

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
        store = TonepathStore()
        self.addCleanup(store.close)
        add_memory_log("unconsolidated note")
        markdown = memory_profile_path()
        markdown.write_text(raw)
        path = write_profile_evidence(evidence)
        snapshot = begin_profile_task(store, use_memory=True).evidence_path
        prompt = profile_codex_prompt(snapshot, web=False)
        self.assertNotIn(str(markdown), prompt)
        self.assertIn(str(snapshot), prompt)
        self.assertNotIn("unconsolidated note", snapshot.read_text())
        self.assertFalse(snapshot.with_name("context.md").exists())
        self.assertEqual(markdown.read_text(), raw)
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps({
            "choices": [{"message": {"content": json.dumps({"profile_markdown": "# Test"})}}]
        }).encode()
        with patch("tonepath.memory.urllib.request.urlopen", return_value=response) as send:
            consolidate_memory_with_llm(evidence)
        for body in (send.call_args.args[0].data.decode(), llm_profile_payload(evidence, raw),
                     path.read_text(), snapshot.read_text(),
                     write_memory_evidence(evidence).read_text()):
            self.assertNotIn(self.secret, body)
            self.assertNotIn("one.mp3", body)
            self.assertIn("[redacted-absolute-path]", body)
