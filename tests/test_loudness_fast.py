"""Unit & FFmpeg smoke tests for Checkpoint 1 single-pass pyloudnorm + alimiter loudness."""

from __future__ import annotations

import subprocess
import wave
from pathlib import Path

import numpy as np
import soundfile as sf

from worker.audio_polish import (
    build_single_pass_loudness_filter,
    measure_gain_db_bs1770,
)


def _sine_pcm(freq_hz: float, amp: float, duration_sec: float, sr: int = 48000) -> np.ndarray:
    t = np.linspace(0.0, duration_sec, int(round(sr * duration_sec)), endpoint=False, dtype=np.float32)
    wave_1d = (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    return np.stack([wave_1d, wave_1d], axis=1)


def test_pyloudnorm_accuracy_and_guards(tmp_path: Path):
    sr = 48000
    # 1. Known moderate-level waveform -> verify resulting integrated LUFS lands within 0.5 LU of -14.0
    quiet_wave = _sine_pcm(440.0, 0.05, 2.0, sr=sr)
    wav_path = tmp_path / "quiet.wav"
    sf.write(str(wav_path), quiet_wave, sr, subtype="FLOAT")

    gain_db = measure_gain_db_bs1770(wav_path, target_lufs=-14.0, sample_rate=sr)
    assert 12.0 <= gain_db <= 16.0

    import pyloudnorm as pyln

    scaled = quiet_wave * (10.0 ** (gain_db / 20.0))
    post_lufs = float(pyln.Meter(sr).integrated_loudness(scaled))
    assert abs(post_lufs - (-14.0)) <= 0.5

    # 2. Ultra-short (< 0.4s) guard -> safely returns 0.0 dB
    short_wave = _sine_pcm(440.0, 0.1, 0.25, sr=sr)
    assert measure_gain_db_bs1770(short_wave, target_lufs=-14.0, sample_rate=sr) == 0.0

    # 3. Digital silence guard -> safely returns 0.0 dB
    silent = np.zeros((sr * 2, 2), dtype=np.float32)
    assert measure_gain_db_bs1770(silent, target_lufs=-14.0, sample_rate=sr) == 0.0

    # 4. Gain clamping [-12.0, +16.0] dB
    super_loud = _sine_pcm(440.0, 0.99, 2.0, sr=sr)
    assert measure_gain_db_bs1770(super_loud, target_lufs=-20.0, sample_rate=sr) == -12.0

    super_quiet = _sine_pcm(440.0, 0.002, 2.0, sr=sr)
    assert measure_gain_db_bs1770(super_quiet, target_lufs=-14.0, sample_rate=sr) == 16.0

    # 5. keep_intervals excludes dead air before BS.1770 measurement
    combined = np.concatenate([np.zeros((sr * 2, 2), dtype=np.float32), quiet_wave], axis=0)
    gain_full = measure_gain_db_bs1770(combined, target_lufs=-14.0, sample_rate=sr)
    gain_trimmed = measure_gain_db_bs1770(
        combined,
        target_lufs=-14.0,
        sample_rate=sr,
        keep_intervals=[(2.0, 4.0)],
    )
    assert abs(gain_trimmed - gain_db) <= 0.15
    assert gain_trimmed != gain_full or gain_trimmed == 16.0


def test_ffmpeg_alimiter_brickwall_smoke(tmp_path: Path):
    sr = 48000
    # 0.7 amp sine boosted by +12 dB would clip way past +0 dBFS without brickwall limiter
    hot_in = tmp_path / "hot_in.wav"
    limited_out = tmp_path / "limited_out.wav"
    pcm = _sine_pcm(1000.0, 0.5, 1.5, sr=sr)
    sf.write(str(hot_in), pcm, sr, subtype="PCM_16")

    af = build_single_pass_loudness_filter(12.0)
    assert "alimiter=limit=0.891:level=false:attack=5:release=50:latency=true" in af

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(hot_in),
        "-af",
        af,
        "-ar",
        str(sr),
        str(limited_out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr
    assert limited_out.exists()

    out_data, out_sr = sf.read(str(limited_out), dtype="float32")
    assert out_sr == sr
    peak_linear = float(np.max(np.abs(out_data)))
    # -0.9 dBFS ~ 0.9015 linear
    assert peak_linear <= 0.902, f"Expected brickwall peak <= -0.9 dBFS (0.902), got {peak_linear}"
