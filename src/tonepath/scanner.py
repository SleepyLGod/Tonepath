"""Local music library scanner."""

from __future__ import annotations

import hashlib
import os
import stat
import subprocess
import wave
from functools import lru_cache
from pathlib import Path
from typing import Any

from tonepath.models import Track


SUPPORTED_EXTENSIONS = {".mp3", ".flac", ".m4a", ".mp4", ".wav", ".aiff", ".aif", ".ogg"}


def file_available(path: Path) -> bool:
    """Check access without opening audio or treating an offline file as deleted."""

    try:
        return path.is_file() and os.access(path, os.R_OK)
    except OSError:
        return False


def scan_directory(root: Path) -> list[Track]:
    """Return a complete file list or propagate the read error to the caller."""

    # rglob silently skips unreadable subtrees. A partial listing is unsafe for pruning.
    pending = [root.expanduser()]
    files: list[Path] = []
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                path = Path(entry.path)
                if entry.is_dir(follow_symlinks=False):
                    pending.append(path)
                elif path.suffix.lower() in SUPPORTED_EXTENSIONS and stat.S_ISREG(entry.stat().st_mode):
                    files.append(path)
    return [read_track(path) for path in sorted(files)]


def read_track(path: Path) -> Track:
    """Read metadata from one local audio file."""

    stat = path.stat()
    tags = read_tags(path)
    return Track(
        id=None,
        path=path.expanduser().resolve(),
        file_hash=fingerprint(path),
        mtime=stat.st_mtime,
        title=tags.get("title") or path.stem,
        artist=tags.get("artist"),
        album=tags.get("album"),
        genre=tags.get("genre"),
        duration=tags.get("duration"),
        format=path.suffix.lower().lstrip("."),
        audio_hash=audio_fingerprint(path),
    )


def read_tags(path: Path) -> dict[str, Any]:
    """Read tags with Mutagen when available, falling back to filename metadata."""

    try:
        from mutagen import File as MutagenFile
    except ImportError:
        return {}

    try:
        audio = MutagenFile(path, easy=True)
    except Exception:
        return {}
    if audio is None:
        return {}

    def first(key: str) -> str | None:
        values = audio.tags.get(key) if audio.tags else None
        if not values:
            return None
        return str(values[0])

    duration = None
    if getattr(audio, "info", None) is not None and getattr(audio.info, "length", None) is not None:
        duration = float(audio.info.length)

    return {
        "title": first("title"),
        "artist": first("artist"),
        "album": first("album"),
        "genre": first("genre"),
        "duration": duration,
    }


def fingerprint(path: Path) -> str:
    """Return a stable lightweight content fingerprint for a local file."""

    stat = path.stat()
    digest = hashlib.sha256()
    digest.update(str(stat.st_size).encode("utf-8"))
    with path.open("rb") as handle:
        digest.update(handle.read(1024 * 1024))
        if stat.st_size > 1024 * 1024:
            handle.seek(max(stat.st_size - 1024 * 1024, 0))
            digest.update(handle.read(1024 * 1024))
    return digest.hexdigest()


def audio_fingerprint(path: Path) -> str | None:
    """Identify the audio stream, ignoring container tags and artwork."""

    try:
        stat = path.stat()
        return _audio_digest(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
    except OSError:
        return None


def snapshot_fingerprint(track: Track) -> str | None:
    """Anchor new queues from pre-upgrade indexes only if the indexed file still matches."""

    if track.audio_hash:
        return track.audio_hash
    return audio_fingerprint(track.path) if recording_matches_file(track) else None


def recording_matches_file(track: Track) -> bool:
    """Check the file before playback, using the file fingerprint for older indexes."""

    if track.audio_hash:
        return audio_fingerprint(track.path) == track.audio_hash
    try:
        return fingerprint(track.path) == track.file_hash
    except OSError:
        return False


def verify_recording_file(track: Track) -> None:
    """Reject a missing or replaced recording before handing off playback."""

    if not file_available(track.path):
        raise RuntimeError("File unavailable or missing. Reconnect the drive or restore access, then retry.")
    if not recording_matches_file(track):
        raise RuntimeError("Recording changed or missing. Run tonepath scan and retry.")


@lru_cache(maxsize=2048)
def _audio_digest(path: Path, size: int, mtime_ns: int, ctime_ns: int, inode: int) -> str | None:
    # Cache by file revision, not path: a rescan may replace a same-size file and preserve mtime.
    from mutagen import MutagenError
    from mutagen.mp3 import MP3

    suffix = path.suffix.lower()
    digest = hashlib.sha256()
    try:
        if suffix == ".wav":
            with wave.open(str(path), "rb") as audio:
                digest.update(str(audio.getparams()[:3]).encode())
                while frames := audio.readframes(65536):
                    digest.update(frames)
            return digest.hexdigest()
        if suffix == ".mp3":
            start = MP3(path).info.frame_offset
            with path.open("rb") as stream:
                # MPEG starts after ID3v2; an optional ID3v1 tag occupies the last 128 bytes.
                if size >= 128:
                    stream.seek(-128, 2)
                    if stream.read(3) == b"TAG":
                        size -= 128
                stream.seek(start)
                while stream.tell() < size:
                    block = stream.read(min(size - stream.tell(), 1024 * 1024))
                    if not block:
                        return None
                    digest.update(block)
            return digest.hexdigest()
        if suffix == ".flac":
            with path.open("rb") as stream:
                if stream.read(4) == b"fLaC":
                    # FLAC metadata blocks have a last-block bit and a 24-bit payload length.
                    while True:
                        header = stream.read(4)
                        if len(header) != 4:
                            return None
                        stream.seek(int.from_bytes(header[1:], "big"), 1)
                        if header[0] & 0x80:
                            break
                    if stream.tell() >= size:
                        return None
                    return hashlib.file_digest(stream, "sha256").hexdigest()
    except (EOFError, MutagenError, wave.Error):
        return None

    # Other containers can be demuxed locally without decoding or re-encoding.
    try:
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-i", str(path),
             "-map", "0:a:0", "-c", "copy", "-f", "hash", "-hash", "sha256", "-"],
            capture_output=True, timeout=30, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.decode("ascii").strip().removeprefix("SHA256=") or None

