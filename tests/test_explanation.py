import tempfile
import unittest
from pathlib import Path

from tonepath.db import TonepathStore
from tonepath.explanation import explain_candidate, phase_summary
from tonepath.models import CandidateScore, SessionPhase, Track, TrackFeatures


class ExplanationTest(unittest.TestCase):
    def test_stimulation_adjustments_do_not_imply_a_conflict(self) -> None:
        track = Track(None, Path("test.wav"), "hash", 1, "Test", "Artist", None, None, None, "wav")
        phase = SessionPhase("soften", 0, 600, 0.3, 0.45, 0.3, "avoid")
        for adjustment in (
            "phase stimulation penalty adjusted the score",
            "low-stimulation safety penalty adjusted the score",
            "sleep/calm safety penalty adjusted the score",
        ):
            with self.subTest(adjustment=adjustment):
                candidate = CandidateScore(track, phase, 1, "high", (
                    adjustment, "vocalness feature supports no-vocals constraint",
                ))
                summary = phase_summary(candidate)
                self.assertTrue(summary.startswith("Soften:"))
                self.assertIn("vocals", summary)
                self.assertNotIn("too intense", summary)

    def test_missing_or_inconclusive_vocals_do_not_override_a_real_conflict(self) -> None:
        track = Track(None, Path("test.wav"), "hash", 1, "Test", "Artist", None, None, None, "wav")
        phase = SessionPhase("focus", 0, 600, 0.5, 0.6, 0.5, "avoid")
        for reason in (
            "no-vocals requested but vocalness is unknown",
            "vocalness feature weakly supports no-vocals constraint",
            "vocalness feature is inconclusive for no-vocals constraint",
            "genre may be vocal-heavy; confidence is low",
        ):
            reasons = (reason, "phase stimulation penalty adjusted the score", "you liked this track")
            with self.subTest(reason=reason):
                uncertain = phase_summary(CandidateScore(track, phase, 1, "medium", reasons))
                self.assertTrue(uncertain.startswith("? Focus:"))
                self.assertIn("vocals", uncertain)
                # History stores the fallback reason, not the live ranking flag.
                for live in (True, False):
                    signals = reasons if live else (*reasons, "fallback: no remaining track without a known conflict for this phase")
                    conflict = phase_summary(CandidateScore(track, phase, 1, "medium", signals, request_conflict=live))
                    self.assertTrue(conflict.startswith("! Focus:"))
                    self.assertIn("intense", conflict)

    def test_preference_text_is_not_an_audio_claim_or_a_guaranteed_boost(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            self.addCleanup(store.close)
            track = Track(None, Path("test.wav"), "hash", 1, "Test", "Artist", None, None, None, "wav")
            phase = SessionPhase("focus", 0, 600, 0.5, 0.6, 0.5)
            rule = "Avoid the penalty if vocalness feature supports no-vocals."
            candidate = CandidateScore(track, phase, 1, "low", (f"profile rule: {rule}",))
            text = explain_candidate(store, candidate)
            self.assertIn("limited evidence", text)
            self.assertNotIn("raised the score", text)
            self.assertNotIn("too intense", text)
            self.assertNotIn("fewer distractions", text)
            self.assertEqual(text.count(rule), 1)
            self.assertIn("Rule", text)

    def test_fallback_and_historical_feedback_are_distinct_from_saved_rules(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            self.addCleanup(store.close)
            track = Track(None, Path("test.wav"), "hash", 1, "Test", "Artist", None, None, None, "wav")
            phase = SessionPhase("focus", 0, 600, 0.5, 0.6, 0.5, "avoid")
            candidate = CandidateScore(track, phase, 1, "low", (
                "vocalness feature conflicts with no-vocals constraint",
                "fallback: no remaining track without a known conflict for this phase",
                "previous local feedback adjusted the score",
            ))
            text = explain_candidate(store, candidate)
            self.assertIn("vocals may be more prominent", text)
            self.assertIn("No remaining track", text)
            self.assertIn("Past feedback", text)
            self.assertNotIn("Rule", text)
            self.assertNotIn("Your Like", text)

    def test_explanation_marks_unknown_bpm_without_inventing_number(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            audio = Path(tmp) / "测试歌曲.mp3"
            audio.write_bytes(b"not real audio")
            track = Track(
                id=None,
                path=audio,
                file_hash="hash",
                mtime=1.0,
                title="测试歌曲",
                artist="测试艺人",
                album=None,
                genre="ambient",
                duration=None,
                format="mp3",
            )
            track_id = store.upsert_track(track)
            persisted = store.get_track(track_id)
            self.assertIsNotNone(persisted)
            phase = SessionPhase("focus", 0, 600, 0.5, 0.6, 0.5, "avoid")
            candidate = CandidateScore(persisted, phase, 1.0, "low", ("audio features unavailable",))
            explanation = explain_candidate(store, candidate)
            self.assertIn("BPM：unknown", explanation)
            self.assertNotIn("92 BPM", explanation)
            self.assertIn("Vocalness：unknown", explanation)
            store.close()

    def test_explanation_shows_stored_features_without_vocalness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = TonepathStore(Path(tmp) / "tonepath.db")
            audio = Path(tmp) / "tone.wav"
            audio.write_bytes(b"not real audio")
            track_id = store.upsert_track(
                Track(
                    id=None,
                    path=audio,
                    file_hash="hash",
                    mtime=1.0,
                    title="tone",
                    artist="artist",
                    album=None,
                    genre=None,
                    duration=None,
                    format="wav",
                )
            )
            store.upsert_features(
                TrackFeatures(
                    track_id,
                    bpm=118.0,
                    loudness=-18.5,
                    energy=0.42,
                    vocalness=0.24,
                    feature_source="basic-local-analysis",
                    confidence="medium",
                )
            )
            persisted = store.get_track(track_id)
            self.assertIsNotNone(persisted)
            phase = SessionPhase("focus", 0, 600, 0.5, 0.6, 0.5, "avoid")
            candidate = CandidateScore(persisted, phase, 1.0, "medium", ("audio features available",))
            explanation = explain_candidate(store, candidate)
            self.assertIn("Energy：0.42", explanation)
            self.assertIn("Loudness：-18.5 dBFS", explanation)
            self.assertIn("BPM：118", explanation)
            self.assertIn("Vocalness：0.24", explanation)
            store.close()


if __name__ == "__main__":
    unittest.main()
