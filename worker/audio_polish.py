"""Studio Audio Polish: Music auto-bypass, DeepFilterNet3/ClearVoice denoising, and 2-pass loudnorm."""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
import subprocess
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from worker.hardware import HardwareProfile, detect_hardware_profile
from worker.ingest import probe_media

logger = logging.getLogger(__name__)

_DEEPFILTER_LOCK = threading.Lock()
_DEEPFILTER_MODEL: Any | None = None

_CLEARVOICE_LOCK = threading.Lock()
_CLEARVOICE_INSTANCE: Any | None = None

_RESEMBLE_LOCK = threading.Lock()


def decode_audio_pcm(video_path: Path, sample_rate: int = 16000) -> np.ndarray:
    """Decode mono float32 PCM [-1, 1] via FFmpeg subprocess + numpy (no torchaudio)."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-f",
        "s16le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=120)
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def _decode_audio_float_for_bs1770(
    audio_path: Path,
    sample_rate: int = 48000,
) -> tuple[np.ndarray, int]:
    """Decode mono/stereo float32 PCM cleanly in RAM via soundfile (WAV/FLAC) or fast FFmpeg pipe."""
    suffix = audio_path.suffix.lower()
    if suffix in (".wav", ".flac", ".ogg", ".aiff", ".aif"):
        try:
            import soundfile as sf  # type: ignore

            data, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
            if isinstance(data, np.ndarray) and data.size > 0 and sr > 0:
                return np.ascontiguousarray(data, dtype=np.float32), int(sr)
        except Exception:
            pass

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-vn",
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=120)
    if proc.returncode != 0 or not proc.stdout:
        return np.zeros(0, dtype=np.float32), sample_rate
    usable_bytes = (len(proc.stdout) // 8) * 8
    if usable_bytes <= 0:
        return np.zeros(0, dtype=np.float32), sample_rate
    pcm = np.frombuffer(proc.stdout[:usable_bytes], dtype=np.float32).reshape(-1, 2)
    return np.ascontiguousarray(pcm, dtype=np.float32), sample_rate


def build_single_pass_loudness_filter(gain_db: float) -> str:
    """Single-pass BS.1770 gain + lookahead brickwall limiter (-1.0 dBTP = 0.891, level=false)."""
    return f"volume={float(gain_db):.2f}dB,alimiter=limit=0.891:level=false:attack=5:release=50:latency=true"


def measure_gain_db_bs1770(
    audio_path_or_pcm: Path | str | np.ndarray,
    target_lufs: float = -14.0,
    sample_rate: int = 48000,
    keep_intervals: Sequence[tuple[float, float]] | None = None,
) -> float:
    """Measure ITU-R BS.1770-4 integrated loudness via pyloudnorm and return clamped gain [-12, +16] dB."""
    import pyloudnorm as pyln  # type: ignore

    sr = max(8000, int(sample_rate))
    if isinstance(audio_path_or_pcm, np.ndarray):
        data = np.asarray(audio_path_or_pcm, dtype=np.float32)
    else:
        data, sr = _decode_audio_float_for_bs1770(Path(audio_path_or_pcm), sample_rate=sr)

    if data.size == 0:
        return 0.0

    if keep_intervals:
        n_total = data.shape[0]
        slices = []
        for s0, s1 in keep_intervals:
            i0 = max(0, min(n_total, int(round(float(s0) * sr))))
            i1 = max(0, min(n_total, int(round(float(s1) * sr))))
            if i1 > i0:
                slices.append(data[i0:i1])
        data = np.concatenate(slices, axis=0) if slices else np.zeros(0, dtype=np.float32)

    if data.size == 0 or data.shape[0] < int(0.4 * sr):
        return 0.0

    if float(np.max(np.abs(data))) < 1e-6:
        return 0.0

    meter = pyln.Meter(sr)
    loudness = float(meter.integrated_loudness(data))
    if not math.isfinite(loudness):
        return 0.0

    gain_db = float(target_lufs) - loudness
    clamped = max(-12.0, min(16.0, gain_db))
    return round(clamped, 3)


def _write_wav_pcm16(path: Path, samples: np.ndarray, sample_rate: int = 48000) -> Path:
    clipped = np.clip(samples.reshape(-1), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return path


def _get_deepfilter_model() -> Any:
    """Thread-safe singleton loader for DeepFilterNet3 ONNX model."""
    global _DEEPFILTER_MODEL
    with _DEEPFILTER_LOCK:
        if _DEEPFILTER_MODEL is None:
            from deepfilter_stream import DeepFilterModel

            _DEEPFILTER_MODEL = DeepFilterModel()
        return _DEEPFILTER_MODEL


def _get_clearvoice_model() -> Any:
    """Thread-safe singleton loader for ClearVoice MossFormer2_SE_48K (Modal CUDA)."""
    global _CLEARVOICE_INSTANCE
    with _CLEARVOICE_LOCK:
        if _CLEARVOICE_INSTANCE is None:
            from clearvoice import ClearVoice  # type: ignore

            _CLEARVOICE_INSTANCE = ClearVoice(
                task="speech_enhancement",
                model_names=["MossFormer2_SE_48K"],
            )
        return _CLEARVOICE_INSTANCE


def _estimate_vad_speech_ratio(samples_16k: np.ndarray) -> float | None:
    """Compute fraction of audio duration containing speech via Silero VAD ONNX singleton."""
    if samples_16k.size < 1600:
        return None
    try:
        import torch
        from silero_vad import get_speech_timestamps

        from worker.jumpcut import get_silero_vad_model

        vad = get_silero_vad_model()
        tensor = torch.from_numpy(np.ascontiguousarray(samples_16k, dtype=np.float32))
        stamps = get_speech_timestamps(
            tensor,
            vad,
            threshold=0.45,
            sampling_rate=16000,
            min_speech_duration_ms=150,
            min_silence_duration_ms=150,
            return_seconds=True,
        )
        total_sec = float(samples_16k.size) / 16000.0
        speech_sec = sum(max(0.0, float(s["end"]) - float(s["start"])) for s in stamps)
        return min(1.0, speech_sec / max(0.01, total_sec))
    except Exception:
        return None


_MUSIC_TITLE_RE = re.compile(
    r"\b(?:official\s+(?:music\s+)?video|official\s+audio|music\s+video|lyric(?:al)?\s+video|"
    r"full\s+(?:video\s+)?song|audio\s+song|jukebox|remix|unplugged|coke\s+studio|"
    r"acoustic\s+session|live\s+concert)\b",
    re.IGNORECASE,
)


def is_music_metadata(
    source_category: str = "",
    source_title: str = "",
    source_tags: Sequence[str] = (),
) -> bool:
    """Return True when video metadata explicitly identifies a song / music video."""
    cat = (source_category or "").strip().lower()
    if cat in {"music", "music & audio"}:
        return True
    if _MUSIC_TITLE_RE.search(source_title or ""):
        return True
    tag_blob = " ".join(str(t).lower() for t in (source_tags or ()))
    music_tag_hits = sum(
        1
        for tok in ("song", "songs", "album", "punjabipop", "hindisong", "musicvideo", "lyrical", "jukebox")
        if tok in tag_blob
    )
    return music_tag_hits >= 2


def detect_music_dominant(
    samples_16k: np.ndarray,
    sample_rate: int = 16000,
    *,
    source_category: str = "",
    source_title: str = "",
    source_tags: Sequence[str] = (),
) -> tuple[bool, dict[str, float]]:
    """Detect if clip audio is music-centric (metadata OR acoustic bed) so vocal-isolation/denoising is bypassed."""
    if is_music_metadata(source_category=source_category, source_title=source_title, source_tags=source_tags):
        return True, {"speech_ratio": 0.5, "spectral_flatness": 0.0, "active_ratio": 1.0, "metadata_music": 1.0}

    if samples_16k.size < int(sample_rate * 0.4):
        return False, {"speech_ratio": 1.0, "spectral_flatness": 0.0, "active_ratio": 0.0}

    frame_len = max(256, int(0.05 * sample_rate))
    n_frames = samples_16k.size // frame_len
    if n_frames <= 0:
        return False, {"speech_ratio": 1.0, "spectral_flatness": 0.0, "active_ratio": 0.0}

    framed = samples_16k[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(framed * framed, axis=1) + 1e-12)
    active_mask = rms > max(0.008, float(np.max(rms)) * 0.15)
    active_ratio = float(np.mean(active_mask))
    p10_rms = float(np.percentile(rms, 10))
    p90_rms = float(np.percentile(rms, 90))
    floor_ratio = p10_rms / max(1e-5, p90_rms)

    win = np.hanning(frame_len).astype(np.float32)
    freqs = np.fft.rfftfreq(frame_len, d=1.0 / max(1, sample_rate))
    sub_mask = (freqs >= 20.0) & (freqs <= 180.0)
    full_mask = (freqs >= 20.0) & (freqs <= 4000.0)
    flatness_vals: list[float] = []
    sub_ratios: list[float] = []
    for idx in range(n_frames):
        if not active_mask[idx]:
            continue
        spec = np.abs(np.fft.rfft(framed[idx] * win)) ** 2 + 1e-12
        geom = float(np.exp(np.mean(np.log(spec))))
        arith = float(np.mean(spec))
        flatness_vals.append(geom / max(1e-12, arith))
        sub_e = float(np.sum(spec[sub_mask]))
        full_e = float(np.sum(spec[full_mask]))
        sub_ratios.append(sub_e / max(1e-12, full_e))
    median_flatness = float(np.median(flatness_vals)) if flatness_vals else 0.0
    median_sub_ratio = float(np.median(sub_ratios)) if sub_ratios else 0.0

    speech_ratio = _estimate_vad_speech_ratio(samples_16k)
    if speech_ratio is None:
        # Envelope modulation fallback when VAD is unavailable
        env_mod = float(np.std(rms) / max(1e-5, float(np.mean(rms))))
        speech_ratio = 0.65 if env_mod >= 0.35 else 0.10

    vocal_music_bed = bool(active_ratio > 0.88 and floor_ratio > 0.16 and median_sub_ratio > 0.10)
    is_music = bool(
        (speech_ratio < 0.15 and active_ratio > 0.45)
        or (median_flatness > 0.42 and speech_ratio < 0.25)
        or vocal_music_bed
    )
    metrics = {
        "speech_ratio": round(float(speech_ratio), 3),
        "spectral_flatness": round(float(median_flatness), 3),
        "active_ratio": round(float(active_ratio), 3),
        "floor_ratio": round(float(floor_ratio), 3),
        "sub_bass_ratio": round(float(median_sub_ratio), 3),
    }
    return is_music, metrics


def _denoise_deepfilter_48k(samples_48k: np.ndarray) -> np.ndarray:
    """Run DeepFilterNet3 ONNX streaming denoiser on 48 kHz mono PCM."""
    model = _get_deepfilter_model()
    stream = model.new_stream(atten_lim_db=20.0)
    processed = stream.process(samples_48k, 48000)
    tail = stream.flush()
    out = np.concatenate([processed, tail]) if tail.size else processed
    if out.size > samples_48k.size:
        # Trim framing/lookahead padding to keep exact A/V sync
        trim_head = min(int(getattr(model, "frame_size", 0)), out.size - samples_48k.size)
        out = out[trim_head : trim_head + samples_48k.size]
    elif out.size < samples_48k.size:
        out = np.pad(out, (0, samples_48k.size - out.size))
    return np.ascontiguousarray(out, dtype=np.float32)


def _measure_loudnorm_pass1(audio_source: Path, target_lufs: float = -14.0) -> dict[str, str] | None:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i",
        str(audio_source),
        "-vn",
        "-af",
        f"loudnorm=I={target_lufs}:TP=-1.0:LRA=11:print_format=json",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    matches = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", proc.stderr or "", flags=re.DOTALL)
    if not matches:
        return None
    try:
        parsed = json.loads(matches[-1])
        required = ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
        if all(k in parsed for k in required):
            return {k: str(parsed[k]) for k in required}
    except Exception:
        return None
    return None


def _remux_loudnorm_pass2(
    *,
    video_path: Path,
    audio_path: Path,
    output_video_path: Path,
    loudnorm_filter: str,
    audio_filter_prefix: str = "",
) -> None:
    same_file = video_path.resolve() == audio_path.resolve()
    af_chain = f"{audio_filter_prefix},{loudnorm_filter}" if audio_filter_prefix else loudnorm_filter
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
    ]
    if not same_file:
        cmd.extend(["-i", str(audio_path), "-map", "0:v:0", "-map", "1:a:0"])
    else:
        cmd.extend(["-map", "0:v:0", "-map", "0:a:0"])
    cmd.extend(
        [
            "-c:v",
            "copy",
            "-af",
            af_chain,
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(output_video_path),
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0 or not output_video_path.exists() or output_video_path.stat().st_size == 0:
        raise RuntimeError(f"Audio polish FFmpeg remux failed: {proc.stderr.strip()}")


def polish_clip_audio(
    input_video_path: Path,
    output_video_path: Path,
    enable_audio_polish: bool = True,
    enable_dereverb: bool = False,
    hw: HardwareProfile | None = None,
    *,
    source_category: str = "",
    source_title: str = "",
    source_tags: Sequence[str] = (),
) -> Path:
    """Polish clip speech via music bypass, neural denoising (ClearVoice CUDA / DeepFilterNet3 CPU / afftdn), and 2-pass loudnorm."""
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    meta = probe_media(input_video_path)
    if not meta.has_audio or not enable_audio_polish:
        if input_video_path.resolve() != output_video_path.resolve():
            shutil.copy2(input_video_path, output_video_path)
        return output_video_path

    hw_profile = hw or detect_hardware_profile()

    with tempfile.TemporaryDirectory(prefix="clipu_polish_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        samples_16k = decode_audio_pcm(input_video_path, sample_rate=16000)
        is_music, metrics = detect_music_dominant(
            samples_16k,
            sample_rate=16000,
            source_category=source_category,
            source_title=source_title,
            source_tags=source_tags,
        )

        audio_source = input_video_path
        filter_prefix = ""

        if is_music:
            logger.info("Audio polish bypassed neural denoise (music-dominant %s)", metrics)
        else:
            samples_48k = decode_audio_pcm(input_video_path, sample_rate=48000)
            denoised_wav = tmp_root / "polished_48k.wav"
            neural_ok = False

            # CUDA path: ClearVoice MossFormer2_SE_48K + optional Resemble-Enhance dereverb
            if hw_profile.stt_device == "cuda":
                try:
                    import importlib.util

                    if importlib.util.find_spec("clearvoice") is not None and samples_48k.size > 0:
                        raw_48k_wav = _write_wav_pcm16(tmp_root / "raw_48k.wav", samples_48k, 48000)
                        cv_model = _get_clearvoice_model()
                        enhanced = cv_model(input_path=str(raw_48k_wav), online_write=False)
                        if isinstance(enhanced, np.ndarray) and enhanced.size > 0:
                            if enable_dereverb and importlib.util.find_spec("resemble_enhance") is not None:
                                try:
                                    import torch
                                    from resemble_enhance.enhancer.inference import denoise as _re_denoise  # type: ignore

                                    with _RESEMBLE_LOCK:
                                        enh_t, _sr = _re_denoise(
                                            torch.from_numpy(enhanced.reshape(-1)).float(),
                                            48000,
                                            "cuda",
                                        )
                                        enhanced = enh_t.detach().cpu().numpy()
                                except Exception as re_exc:
                                    logger.warning("Resemble dereverb skipped (%s)", re_exc)
                            _write_wav_pcm16(denoised_wav, enhanced.reshape(-1), 48000)
                            audio_source = denoised_wav
                            neural_ok = True
                except Exception as cv_exc:
                    logger.warning("ClearVoice CUDA polish failed (%s); falling back", cv_exc)

            # Local CPU / DirectML path: DeepFilterNet3 ONNX 48 kHz
            if not neural_ok and samples_48k.size > 0:
                try:
                    cleaned = _denoise_deepfilter_48k(samples_48k)
                    _write_wav_pcm16(denoised_wav, cleaned, 48000)
                    audio_source = denoised_wav
                    neural_ok = True
                except Exception as df_exc:
                    logger.warning(
                        "DeepFilterNet3 polish failed (%s); falling back to FFmpeg afftdn",
                        df_exc,
                    )

            if not neural_ok:
                filter_prefix = "afftdn=nf=-25:tn=1"

        try:
            gain_db = measure_gain_db_bs1770(audio_source, target_lufs=-14.0)
            loudnorm_filter = build_single_pass_loudness_filter(gain_db)
        except ImportError:
            stats = _measure_loudnorm_pass1(audio_source, target_lufs=-14.0)
            if stats:
                loudnorm_filter = (
                    f"loudnorm=I=-14.0:TP=-1.0:LRA=11:"
                    f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
                    f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
                    f"offset={stats['target_offset']}:linear=true"
                )
            else:
                loudnorm_filter = "loudnorm=I=-14.0:TP=-1.0:LRA=11"

        target_out = output_video_path
        in_place = input_video_path.resolve() == output_video_path.resolve()
        if in_place:
            target_out = tmp_root / "polished_out.mp4"

        _remux_loudnorm_pass2(
            video_path=input_video_path,
            audio_path=audio_source,
            output_video_path=target_out,
            loudnorm_filter=loudnorm_filter,
            audio_filter_prefix=filter_prefix,
        )
        if in_place:
            shutil.move(str(target_out), str(output_video_path))
    return output_video_path
