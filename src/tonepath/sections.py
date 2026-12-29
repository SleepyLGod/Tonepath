"""Local, fixed-window evidence, separate from the selector's whole-track features."""

import json
import math
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from statistics import median

from tonepath.models import EnrichmentRecord


def loudness_summary(levels: Sequence[float], duration: float | None = None) -> dict[str, float]:
    """Summarize complete 3 s EBU R128 windows spaced 100 ms apart."""

    # A 15 s interval contains 121 complete windows. Keep the two ends disjoint.
    ticks = len(levels) + 29
    if ticks < 300:
        raise RuntimeError("Need at least 30 seconds for distinct opening and ending sections.")
    summary = {"opening_lufs": median(levels[:121]), "ending_lufs": median(levels[-121:])}
    # Classify body readings by center time, as in the K1 reference.
    # The last partial 100 ms is not emitted by the meter.
    end = ticks + int(duration is not None and duration > ticks / 10)
    body = levels[135:end - 165]
    if body:
        summary["body_lufs"] = round(median(body), 2)
    if ticks >= 450:
        # Search whole seconds only, excluding both 15 s ends. First maximum wins.
        def window(start_sec: int) -> float:
            offset = start_sec * 10
            return median(levels[offset:offset + 121])

        start = max(range(15, ticks // 10 - 29), key=window)
        summary.update(strongest_lufs=window(start), strongest_start_sec=start, previous_lufs=window(start - 15))
    return summary


def extract_loudness_sections(path: Path, duration: float | None) -> dict[str, float]:
    """Read short-term loudness metadata without retaining audio or per-frame logs."""

    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-i", str(path), "-map", "0:a:0",
        "-af", "aformat=channel_layouts=stereo,ebur128", "-f", "null", "-",
    ]
    try:
        output = subprocess.run(
            command, check=True, capture_output=True, text=True, errors="replace", timeout=120,
        ).stderr
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Could not measure short-term loudness for {path.name}.") from exc
    # Use the meter's 0.1 LU readings so equal sustained windows tie as in K1.
    readings = re.findall(r"\bTARGET:\s*\S+\s+LUFS\s+M:\s*\S+\s+S:\s*(\S+)", output)
    if not readings:
        raise RuntimeError("FFmpeg returned no EBU R128 loudness readings.")
    if duration is not None and abs(len(readings) / 10 - duration) > 0.5:
        raise RuntimeError("Loudness readings do not match the track duration. Check the file and rescan.")
    # Skip the first 2.9 s of incomplete windows. A digital zero can produce NaN;
    # preserve that time slot at the meter floor rather than shifting later sections.
    try:
        levels = [float(value) for value in readings[29:]]
    except ValueError as exc:
        raise RuntimeError("Invalid FFmpeg loudness reading.") from exc
    if any(level == math.inf for level in levels) or not any(math.isfinite(level) for level in levels):
        raise RuntimeError("Invalid FFmpeg loudness reading.")
    summary = loudness_summary([level if math.isfinite(level) else -120.7 for level in levels], duration)
    # Use this meter's integrated reading, not whole-track features that may be in dBFS.
    integrated = re.findall(r"\bI:\s*(-?\d+\.\d+) LUFS", output)
    if integrated:
        summary["integrated_lufs"] = float(integrated[-1])
    return summary


def voice_summary(scores: Sequence[float]) -> dict[str, float] | None:
    """Find the strongest sustained run of ten overlapping MusiCNN predictions."""

    if len(scores) < 10 or not all(isinstance(score, (float, int)) and 0 <= score <= 1 for score in scores):
        return None
    averages = (sum(scores[i:i + 10]) / 10 for i in range(len(scores) - 9))
    start, score = max(enumerate(averages), key=lambda pair: pair[1])
    return {"sustained_vocalness": round(score, 5), "start_sec": round(start * 1.488, 1)}


def section_record(track_id: int, method: str, summary: dict[str, float]) -> EnrichmentRecord:
    """Keep each source's summary in one replaceable feature row, never as tags."""

    voice = method == "essentia-tf"
    return EnrichmentRecord(
        track_id=track_id, tier="features", field="sections:voice" if voice else "sections:loudness",
        source="voice-musicnn-msd-1" if voice else "ffmpeg-ebur128",
        value=json.dumps(summary, separators=(",", ":"), allow_nan=False),
        confidence="medium" if voice else "high",
    )
