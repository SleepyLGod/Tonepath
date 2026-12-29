"""Local listening labels for ambiguous vocal passages, independent of preferences."""

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from tonepath import config
from tonepath.db import TonepathStore
from tonepath.library import library_scope
from tonepath.models import Track
from tonepath.scanner import audio_fingerprint, snapshot_fingerprint
from tonepath.selector import LOW_VOCALNESS_LIMIT


# Ten overlapping MusiCNN predictions: one 3 s patch plus nine 1.488 s hops.
CLIP_SECONDS = 16.38
LABELS = {"lyrics": "Lyrics", "wordless": "Wordless vocals", "instrumental": "Instruments only", "unsure": "Unsure"}


@dataclass(frozen=True)
class VocalClip:
    """One recording and time window, even if the file moves or has copies."""

    track: Track
    audio_hash: str
    start_sec: float

    @property
    def key(self) -> tuple[str, float, float]:
        return self.audio_hash, self.start_sec, CLIP_SECONDS

    @property
    def window(self) -> str:
        def clock(seconds: float) -> str:
            minutes, rest = divmod(round(seconds), 60)
            return f"{minutes}:{rest:02}"

        return f"{clock(self.start_sec)}–{clock(self.start_sec + CLIP_SECONDS)}"


def _voice_window(store: TonepathStore, track: Track) -> tuple[float, float] | None:
    assert track.id is not None
    for row in store.list_enrichment(track.id):
        if row.tier != "features" or row.field != "sections:voice":
            continue
        try:
            data = json.loads(row.value)
            start, score = data["start_sec"], data["sustained_vocalness"]
        except (ValueError, KeyError, TypeError):
            continue
        if type(start) not in (int, float) or type(score) not in (int, float):
            continue
        if 0 <= start < (track.duration or math.inf) and 0 <= score <= 1:
            return start, score
    return None


def vocal_clips(store: TonepathStore) -> tuple[list[VocalClip], int, int, int]:
    """Find low whole-track scores contradicted by a sustained local high score."""

    tracks, _ = library_scope(store, effective_metadata=True)
    clips = {}
    missing_whole = missing_section = unavailable = 0
    for track in tracks:
        if track.id is None:
            continue
        features = store.get_features(track.id)
        whole = features.vocalness if features else None
        if whole is None or not 0 <= whole <= 1:
            missing_whole += 1
            continue
        if whole > LOW_VOCALNESS_LIMIT:
            continue
        window = _voice_window(store, track)
        if window is None:
            missing_section += 1
            continue
        start, sustained = window
        if sustained < 0.65:
            continue
        digest = snapshot_fingerprint(track)
        if not digest or digest != audio_fingerprint(track.path):
            unavailable += 1
            continue
        clip = VocalClip(track, digest, start)
        clips.setdefault(clip.key, clip)
    return list(clips.values()), missing_whole, missing_section, unavailable


def _label_path() -> Path:
    return config.data_dir() / "reviews" / "vocals.jsonl"


def vocal_labels() -> dict[tuple[str, float, float], str]:
    """Use the last explicit answer for each exact clip, including corrections."""

    path = _label_path()
    answers = {}
    if not path.exists():
        return answers
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                key = row["audio_hash"], row["start_sec"], row["length_sec"]
                if row["label"] not in LABELS:
                    raise ValueError("Unknown label")
                answers[key] = row["label"]
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"Invalid review at {path}:{number}. Check the file before continuing.") from exc
    return answers


def save_vocal_label(clip: VocalClip, label: str) -> None:
    """Append a local annotation without retaining audio, file names or listener data."""

    if label not in LABELS:
        raise ValueError("Unknown vocal label.")
    path = _label_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    row = {"audio_hash": clip.audio_hash, "start_sec": clip.start_sec, "length_sec": CLIP_SECONDS, "label": label}
    with open(path, "a", encoding="utf-8", opener=lambda p, flags: os.open(p, flags, 0o600)) as stream:
        stream.write(json.dumps(row) + "\n")
