"""Audio decoding, signal estimates and optional local stem separation."""

from __future__ import annotations

import math
import re
import shutil
import subprocess
import wave
from hashlib import sha256
from pathlib import Path

from tonepath import config
from tonepath.models import loudness_to_unit


FFMPEG_TIMEOUT_SEC = 30.0
DEMUCS_TIMEOUT_SEC = 900.0
SEPARATOR_TIMEOUT_SEC = 1200.0
FFMPEG_AUDIO_SUFFIXES = {".mp3", ".flac", ".m4a", ".mp4", ".aac", ".ogg", ".opus", ".wav"}
PCM_ANALYSIS_RATE = 11025
PCM_ANALYSIS_SECONDS = 90
VOCALNESS_SECONDS = 45
MEAN_VOLUME_PATTERN = re.compile(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB")


def basic_measurements(path: Path) -> tuple[float, float, float | None] | None:
    """Prefer PCM for WAV; fall back to FFmpeg for other encodings."""

    if path.suffix.lower() == ".wav":
        measured = analyze_wave_file(path)
        if measured is not None:
            return measured
    return analyze_with_ffmpeg(path)


def spectral_vocalness(path: Path) -> float | None:
    """Use the native WAV rate or a short mono FFmpeg decode."""

    if path.suffix.lower() == ".wav":
        pcm = decode_wave_pcm(path)
        if pcm is not None:
            return estimate_vocalness(pcm[0], pcm[1])
    samples = decode_pcm_with_ffmpeg(path, PCM_ANALYSIS_RATE, VOCALNESS_SECONDS)
    return estimate_vocalness(samples, PCM_ANALYSIS_RATE) if samples is not None else None


def require_separator(method: str) -> None:
    """Check the requested optional CLI before starting a separation pass."""

    if method == "audio-separator" and shutil.which("audio-separator") is None:
        raise RuntimeError("audio-separator vocalness requires the optional models extra. Run: uv sync --extra models")
    if method == "demucs-cli" and shutil.which("demucs") is None:
        raise RuntimeError("demucs-cli vocalness requires the `demucs` command on PATH. Tonepath does not install it.")


def analyze_vocalness_with_audio_separator(path: Path) -> float | None:
    """Run optional local audio-separator CLI separation and estimate vocalness."""

    require_separator("audio-separator")
    output_root = audio_separator_output_dir(path)
    model_root = audio_separator_model_dir()
    model_root.mkdir(parents=True, exist_ok=True)
    command = [
        "audio-separator",
        "--single_stem",
        "Vocals",
        "--output_format",
        "WAV",
        "--output_dir",
        str(output_root),
        "--model_file_dir",
        str(model_root),
        str(path),
    ]
    return _measure_separated_voice(path, output_root, command, SEPARATOR_TIMEOUT_SEC)


def audio_separator_model_dir() -> Path:
    """Return the local model cache directory for audio-separator."""

    return config.ensure_data_dir() / "cache" / "models" / "audio-separator"


def audio_separator_output_dir(path: Path) -> Path:
    """Return the local separated-output directory for one audio-separator run."""

    key = sha256(str(path.expanduser().resolve()).encode("utf-8")).hexdigest()[:16]
    return config.ensure_data_dir() / "cache" / "separated" / "audio-separator" / key


def analyze_vocalness_with_demucs(path: Path) -> float | None:
    """Run an optional local Demucs CLI separation and estimate vocalness from the vocal stem."""

    require_separator("demucs-cli")
    cache_root = demucs_track_cache_dir(path)
    command = ["demucs", "--two-stems=vocals", "-o", str(cache_root), str(path)]
    return _measure_separated_voice(path, cache_root, command, DEMUCS_TIMEOUT_SEC)


def demucs_track_cache_dir(path: Path) -> Path:
    """Return the local cache directory for one Demucs separation run."""

    key = sha256(str(path.expanduser().resolve()).encode("utf-8")).hexdigest()[:16]
    return config.ensure_data_dir() / "cache" / "models" / "demucs" / key


def _measure_separated_voice(path: Path, output_root: Path, command: list[str], timeout: float) -> float | None:
    shutil.rmtree(output_root, ignore_errors=True)
    output_root.mkdir(parents=True, exist_ok=True)
    try:
        result = subprocess.run(
            command,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None

    vocals_path = find_vocal_stem(output_root)
    if vocals_path is None:
        return None
    vocal_pcm = decode_wave_pcm(vocals_path)
    if vocal_pcm is None:
        return None
    vocal_samples, sample_rate, _ = vocal_pcm
    mix_samples = decode_track_pcm(path, sample_rate, VOCALNESS_SECONDS)
    if mix_samples is None:
        return None
    return vocalness_from_stem_ratio(vocal_samples, mix_samples)


def find_vocal_stem(cache_root: Path) -> Path | None:
    """Find a vocal stem under a separator output directory."""

    exact = sorted(cache_root.rglob("vocals.wav"))
    if exact:
        return exact[0]
    candidates = sorted(path for path in cache_root.rglob("*.wav") if "vocal" in path.name.lower())
    return candidates[0] if candidates else None


def decode_track_pcm(path: Path, sample_rate: int, seconds: int) -> list[int] | None:
    """Decode a local track to PCM samples without assuming its container format."""

    if path.suffix.lower() == ".wav":
        wave_pcm = decode_wave_pcm(path)
        if wave_pcm is not None:
            samples, _, _ = wave_pcm
            return samples[: sample_rate * seconds]
    return decode_pcm_with_ffmpeg(path, sample_rate, seconds)


def vocalness_from_stem_ratio(vocal_samples: list[int], mix_samples: list[int]) -> float | None:
    """Estimate vocalness from the vocal stem RMS relative to the original mix RMS."""

    vocal_rms = rms(vocal_samples)
    mix_rms = rms(mix_samples)
    if vocal_rms is None or mix_rms is None or mix_rms <= 0.0:
        return None
    return round(min(max(vocal_rms / mix_rms, 0.0), 1.0), 2)


def rms(samples: list[int]) -> float | None:
    """Return root mean square amplitude for integer PCM samples."""

    if not samples:
        return None
    return math.sqrt(sum(sample * sample for sample in samples) / len(samples))


def analyze_with_ffmpeg(path: Path) -> tuple[float, float, float | None] | None:
    """Return approximate loudness, energy, and optional BPM for ffmpeg-decodable formats."""

    if path.suffix.lower() not in FFMPEG_AUDIO_SUFFIXES or shutil.which("ffmpeg") is None:
        return None

    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-i",
        str(path),
        "-vn",
        "-af",
        "volumedetect",
        "-f",
        "null",
        "-",
    ]
    try:
        result = subprocess.run(
            command,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=FFMPEG_TIMEOUT_SEC,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    match = MEAN_VOLUME_PATTERN.search(result.stderr or "")
    if match is None:
        return None
    loudness = float(match.group(1))
    return loudness, loudness_to_unit(loudness), analyze_bpm_with_ffmpeg(path)


def analyze_bpm_with_ffmpeg(path: Path) -> float | None:
    """Estimate BPM from a short local ffmpeg PCM decode."""

    samples = decode_pcm_with_ffmpeg(path, PCM_ANALYSIS_RATE, PCM_ANALYSIS_SECONDS)
    if samples is None:
        return None
    return estimate_bpm(samples, PCM_ANALYSIS_RATE)


def decode_pcm_with_ffmpeg(path: Path, sample_rate: int, seconds: int) -> list[int] | None:
    """Decode one audio file to mono signed 16-bit PCM samples with ffmpeg."""

    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-t",
        str(seconds),
        "-f",
        "s16le",
        "-",
    ]
    try:
        result = subprocess.run(
            command,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=FFMPEG_TIMEOUT_SEC,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    stdout = getattr(result, "stdout", b"")
    if result.returncode != 0 or not stdout:
        return None
    return pcm_samples(stdout, 2)


def analyze_wave_file(path: Path) -> tuple[float, float, float | None] | None:
    """Return approximate loudness dBFS, normalized energy, and optional BPM for PCM WAV."""

    pcm = decode_wave_pcm(path)
    if pcm is None:
        return None
    samples, sample_rate, sample_width = pcm
    max_amplitude = float(2 ** (sample_width * 8 - 1))
    level = rms(samples)
    if not level:
        return -60.0, 0.0, estimate_bpm(samples, sample_rate)
    ratio = level / max_amplitude
    return max(20.0 * math.log10(ratio), -60.0), min(ratio, 1.0), estimate_bpm(samples, sample_rate)


def decode_wave_pcm(path: Path) -> tuple[list[int], int, int] | None:
    """Decode a PCM WAV file into samples, sample rate and width."""

    try:
        with wave.open(str(path), "rb") as handle:
            sample_width = handle.getsampwidth()
            sample_rate = handle.getframerate()
            frames = handle.readframes(handle.getnframes())
    except (wave.Error, OSError, EOFError):
        return None

    samples = pcm_samples(frames, sample_width)
    if not samples:
        return None
    return samples, sample_rate, sample_width


def pcm_samples(frames: bytes, sample_width: int) -> list[int]:
    """Decode little-endian PCM samples from WAV frame bytes."""

    if sample_width not in {1, 2, 3, 4}:
        return []

    samples: list[int] = []
    for index in range(0, len(frames) - sample_width + 1, sample_width):
        chunk = frames[index : index + sample_width]
        if sample_width == 1:
            samples.append(chunk[0] - 128)
        else:
            samples.append(int.from_bytes(chunk, byteorder="little", signed=True))
    return samples


def estimate_bpm(samples: list[int], sample_rate: int) -> float | None:
    """Estimate BPM from a coarse energy envelope, returning None when ambiguous."""

    if sample_rate <= 0 or len(samples) < sample_rate * 8:
        return None

    frame_size = max(sample_rate // 10, 1)
    envelope: list[float] = []
    for index in range(0, len(samples) - frame_size + 1, frame_size):
        frame = samples[index : index + frame_size]
        envelope.append(sum(abs(sample) for sample in frame) / len(frame))
    if len(envelope) < 80:
        return None

    mean = sum(envelope) / len(envelope)
    centered = [max(value - mean, 0.0) for value in envelope]
    if max(centered, default=0.0) <= 0.0:
        return None

    onset = [max(centered[index] - centered[index - 1], 0.0) for index in range(1, len(centered))]
    if sum(1 for value in onset if value > 0) < 8:
        return None

    frame_rate = sample_rate / frame_size
    min_lag = max(int(frame_rate * 60.0 / 180.0), 1)
    max_lag = max(int(frame_rate * 60.0 / 50.0), min_lag + 1)
    best_lag = 0
    best_score = 0.0
    total_energy = sum(value * value for value in onset)
    if total_energy <= 0.0:
        return None

    for lag in range(min_lag, min(max_lag + 1, len(onset) // 2)):
        score = sum(onset[index] * onset[index - lag] for index in range(lag, len(onset))) / total_energy
        if score > best_score:
            best_score = score
            best_lag = lag

    if best_lag <= 0 or best_score < 0.25:
        return None
    bpm = 60.0 * frame_rate / best_lag
    if bpm < 50.0 or bpm > 180.0:
        return None
    return round(bpm, 1)


def estimate_vocalness(samples: list[int], sample_rate: int) -> float | None:
    """Estimate vocalness from simple spectral concentration features."""

    if sample_rate <= 0 or len(samples) < sample_rate * 8:
        return None

    window_size = min(max(sample_rate, 1024), len(samples))
    windows: list[list[int]] = []
    for index in range(0, len(samples) - window_size + 1, window_size):
        window = samples[index : index + window_size]
        rms = math.sqrt(sum(sample * sample for sample in window) / len(window))
        if rms > 500:
            windows.append(window)
    if len(windows) < 6:
        return None

    scores: list[float] = []
    for window in windows[:VOCALNESS_SECONDS]:
        low = band_power(window, sample_rate, (80.0, 100.0, 120.0, 180.0, 240.0, 320.0))
        mid = band_power(window, sample_rate, (500.0, 900.0, 1400.0, 2200.0))
        high = band_power(window, sample_rate, (3200.0, 4500.0))
        total = low + mid + high
        if total <= 0.0:
            continue
        mid_ratio = mid / total
        high_ratio = high / total
        zcr = zero_crossing_rate(window)
        vocal_score = 0.15 + 0.85 * mid_ratio
        if 0.02 <= zcr <= 0.18:
            vocal_score += 0.15
        if high_ratio > 0.42:
            vocal_score -= 0.2
        scores.append(min(max(vocal_score, 0.0), 1.0))

    if len(scores) < 4:
        return None
    average = sum(scores) / len(scores)
    if 0.42 <= average <= 0.58:
        return None
    return round(average, 2)


def band_power(samples: list[int], sample_rate: int, frequencies: tuple[float, ...]) -> float:
    """Return average Goertzel power for a few representative frequencies."""

    if not samples:
        return 0.0
    return sum(goertzel_power(samples, sample_rate, frequency) for frequency in frequencies) / len(frequencies)


def goertzel_power(samples: list[int], sample_rate: int, frequency: float) -> float:
    """Return normalized power around one target frequency."""

    if sample_rate <= 0 or frequency <= 0.0:
        return 0.0
    coefficient = 2.0 * math.cos(2.0 * math.pi * frequency / sample_rate)
    previous = 0.0
    previous2 = 0.0
    for sample in samples:
        value = float(sample) + coefficient * previous - previous2
        previous2 = previous
        previous = value
    power = previous2 * previous2 + previous * previous - coefficient * previous * previous2
    return max(power / (len(samples) * len(samples)), 0.0)


def zero_crossing_rate(samples: list[int]) -> float:
    """Return the fraction of adjacent samples that change sign."""

    if len(samples) < 2:
        return 0.0
    crossings = 0
    previous = samples[0]
    for sample in samples[1:]:
        if (previous < 0 <= sample) or (previous >= 0 > sample):
            crossings += 1
        previous = sample
    return crossings / (len(samples) - 1)
