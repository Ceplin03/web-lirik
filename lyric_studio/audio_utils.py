from __future__ import annotations

import subprocess
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.signal import butter, sosfiltfilt


def get_audio_duration(audio_path: str | Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def decode_audio_mono(audio_path: str | Path, sample_rate: int = 16000) -> np.ndarray:
    """Decode any audio file to mono float32 numpy array via FFmpeg."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(audio_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.float32)


def compute_waveform_peaks(audio_path: str | Path, num_bins: int = 1200) -> dict:
    """Compute normalized min/max amplitude peaks for UI waveform rendering."""
    sr = 8000
    samples = decode_audio_mono(audio_path, sample_rate=sr)
    duration = len(samples) / sr
    if len(samples) == 0:
        return {"duration": 0.0, "peaks": []}

    chunk_size = max(1, len(samples) // num_bins)
    usable = (len(samples) // chunk_size) * chunk_size
    reshaped = samples[:usable].reshape(-1, chunk_size)
    peaks = np.max(np.abs(reshaped), axis=1)
    max_val = float(np.max(peaks)) or 1.0
    norm_peaks = np.round(peaks / max_val, 4).tolist()
    return {"duration": round(duration, 3), "peaks": norm_peaks}


def compute_vocal_envelope(
    audio_path: str | Path, hop_ms: int = 10, sample_rate: int = 16000
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute smoothed vocal-band (250Hz-3500Hz) RMS energy envelope."""
    samples = decode_audio_mono(audio_path, sample_rate=sample_rate)
    if len(samples) < 256:
        return np.array([0.0]), np.array([0.0])

    sos = butter(4, [250.0, 3500.0], btype="bandpass", fs=sample_rate, output="sos")
    vocal_band = sosfiltfilt(sos, samples)

    hop = max(1, int(sample_rate * hop_ms / 1000))
    win = hop * 3
    pad = np.pad(vocal_band, (win // 2, win // 2))
    sq = pad ** 2
    csum = np.cumsum(np.insert(sq, 0, 0.0))
    frame_starts = np.arange(0, len(vocal_band), hop)
    rms = np.sqrt(np.maximum(0.0, (csum[frame_starts + win] - csum[frame_starts]) / win))

    times = frame_starts / float(sample_rate)
    # Normalize to 0..1 using 98th percentile so occasional peaks don't crush normal singing
    p98 = float(np.percentile(rms, 98)) or 1.0
    rms_norm = np.clip(rms / p98, 0.0, 1.5)
    return times, rms_norm


def snap_timings_to_vocal_onsets(
    lines: List[dict],
    audio_path: str | Path,
    max_shift: float = 0.28,
) -> List[dict]:
    """Refine line start timestamps gently toward nearby vocal-band energy rises.

    Only snaps when a clear energy rise exists near the predicted start,
    never violating monotonic line ordering.
    """
    if not lines:
        return lines

    times, env = compute_vocal_envelope(audio_path, hop_ms=10)
    if len(times) < 10:
        return lines

    # Energy derivative (positive = onset)
    dt = float(times[1] - times[0])
    diff = np.gradient(env, dt)
    duration = float(times[-1])

    refined = [dict(item) for item in lines]
    for i, item in enumerate(refined):
        if item.get("is_instrumental"):
            continue
        orig_start = float(item["start"])
        orig_end = float(item["end"])
        prev_end = float(refined[i - 1]["end"]) if i > 0 else 0.0
        next_start = float(refined[i + 1]["start"]) if i + 1 < len(refined) else duration

        lo = max(prev_end + 0.02, orig_start - max_shift, 0.0)
        hi = min(orig_end - 0.25, orig_start + max_shift, next_start - 0.15)
        if hi <= lo:
            continue

        mask = (times >= lo) & (times <= hi)
        if not np.any(mask):
            continue

        sub_times = times[mask]
        sub_diff = diff[mask]
        sub_env = env[mask]

        # Score favors strong positive energy slope with low prior energy and close distance
        dist_penalty = np.abs(sub_times - orig_start) * 1.4
        onset_score = sub_diff * 0.6 + sub_env * 0.4 - dist_penalty
        best_idx = int(np.argmax(onset_score))
        best_score = float(onset_score[best_idx])

        # Only accept snap if there's an actual vocal onset signal
        if best_score > 0.15:
            new_start = round(float(sub_times[best_idx]), 3)
            shift = new_start - orig_start
            item["start"] = new_start
            # Also shift word timestamps proportionally if present
            if item.get("words") and abs(shift) > 0.01:
                for w in item["words"]:
                    w["start"] = round(max(new_start, float(w["start"]) + shift * 0.5), 3)
                    w["end"] = round(max(w["start"] + 0.04, float(w["end"]) + shift * 0.5), 3)

    return refined
