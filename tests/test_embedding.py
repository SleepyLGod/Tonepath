import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tonepath.embedding import clap_audio_embedding_missing, read_clap_audio_embedding, write_clap_audio_embedding
from tonepath.models import Track
from tonepath.scanner import fingerprint


class EmbeddingCacheTest(unittest.TestCase):
    def test_incompatible_audio_vectors_are_not_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}):
            path = Path(tmp) / "song.mp3"
            path.write_bytes(b"sample")
            track = track_for(path)
            for payload in ({"embedding": [0.0]}, {"embedding": [float("nan")]},
                            {"embedding": [1.0], "model_id": "other"}):
                with self.subTest(payload=payload):
                    write_clap_audio_embedding(track, payload)
                    self.assertIsNone(read_clap_audio_embedding(track))

    def test_cached_audio_becomes_unavailable_between_selection_and_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"TONEPATH_HOME": tmp}):
            path = Path(tmp) / "song.mp3"
            path.write_bytes(b"sample")
            track = track_for(path)
            write_clap_audio_embedding(track, {"embedding": [0.1, 0.2]})
            offline = path.rename(path.with_suffix(".offline"))
            self.assertIsNone(read_clap_audio_embedding(track))
            offline.rename(path)
            self.assertEqual(read_clap_audio_embedding(track), [0.1, 0.2])

    def test_audio_embedding_cache_invalidates_when_file_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            path = Path(tmp) / "song.mp3"
            path.write_bytes(b"first")
            track = track_for(path)
            with patch.dict(os.environ, {"TONEPATH_HOME": str(home)}):
                write_clap_audio_embedding(track, {"model_id": "laion-clap-default", "embedding": [0.1, 0.2, 0.3]})
                self.assertEqual(read_clap_audio_embedding(track), [0.1, 0.2, 0.3])
                self.assertFalse(clap_audio_embedding_missing(track))

                before = path.stat()
                path.write_bytes(b"other")
                os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
                self.assertIsNone(read_clap_audio_embedding(track_for(path)))

                path.write_bytes(b"second")

                self.assertIsNone(read_clap_audio_embedding(track))
                self.assertTrue(clap_audio_embedding_missing(track))


def track_for(path: Path) -> Track:
    """Return one persisted track for cache tests."""

    return Track(
        id=1,
        path=path,
        file_hash=fingerprint(path),
        mtime=path.stat().st_mtime,
        title="song",
        artist="artist",
        album=None,
        genre=None,
        duration=180.0,
        format="mp3",
    )


if __name__ == "__main__":
    unittest.main()
