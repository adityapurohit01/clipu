"""Stage 2: Chunked OpenRouter STT (multi-language) + 100ms & 1s RMS acoustic energy curves."""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from backend.config import Settings, get_settings

logger = logging.getLogger(__name__)

OPENROUTER_TRANSCRIPTION_TIMEOUT_SECONDS = 58.0  # Inside 60s OpenRouter upstream timeout
MAX_UPLOAD_BYTES = 24 * 1024 * 1024  # Strictly under 25 MB multipart limit


@dataclass
class TranscriptWord:
    word: str
    start: float
    end: float
    confidence: float = 1.0


@dataclass
class TranscriptSegment:
    text: str
    start: float
    end: float


@dataclass
class TranscriptResult:
    words: list[TranscriptWord]
    segments: list[TranscriptSegment]
    energy_timeline: list[float]  # 1-second RMS summaries
    peak_seconds: list[int]
    duration: float
    energy_100ms: list[float] = field(default_factory=list)  # 100 ms RMS curve
    ambient_silence_floor: float = 0.01
    language: str = "en"
    cost_usd: float = 0.0
    confidence_available: bool = False
    episode_pack: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "words": [asdict(w) for w in self.words],
            "segments": [asdict(s) for s in self.segments],
            "energy_timeline": self.energy_timeline,
            "energy_100ms": self.energy_100ms,
            "ambient_silence_floor": self.ambient_silence_floor,
            "peak_seconds": self.peak_seconds,
            "duration": self.duration,
            "language": self.language,
            "cost_usd": self.cost_usd,
            "confidence_available": self.confidence_available,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TranscriptResult":
        return cls(
            words=[TranscriptWord(**w) for w in data.get("words", [])],
            segments=[TranscriptSegment(**s) for s in data.get("segments", [])],
            energy_timeline=list(data.get("energy_timeline", [])),
            energy_100ms=list(data.get("energy_100ms", [])),
            ambient_silence_floor=float(data.get("ambient_silence_floor", 0.01)),
            peak_seconds=list(data.get("peak_seconds", [])),
            duration=float(data.get("duration", 0.0)),
            language=str(data.get("language", "en")),
            cost_usd=float(data.get("cost_usd", 0.0)),
            confidence_available=bool(data.get("confidence_available", False)),
        )


def _probe_audio_duration(audio_path: Path) -> float:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            str(audio_path),
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if proc.returncode != 0:
        return 0.0
    try:
        data = json.loads(proc.stdout)
        return float(data.get("format", {}).get("duration", 0.0))
    except Exception:
        return 0.0


def split_audio_into_chunks(
    audio_mp3: Path,
    chunks_dir: Path,
    chunk_seconds: int = 600,
) -> list[tuple[Path, float]]:
    """Split 16 kHz mono MP3 into <=15-min chunks (<25 MB each), returning (path, offset_sec)."""
    chunks_dir.mkdir(parents=True, exist_ok=True)
    for existing in chunks_dir.glob("chunk_*.mp3"):
        existing.unlink()

    total_duration = _probe_audio_duration(audio_mp3)
    file_size = audio_mp3.stat().st_size

    if total_duration <= chunk_seconds and file_size <= MAX_UPLOAD_BYTES:
        single = chunks_dir / "chunk_000.mp3"
        single.write_bytes(audio_mp3.read_bytes())
        return [(single, 0.0)]

    pattern = str(chunks_dir / "chunk_%03d.mp3")
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_mp3),
        "-f",
        "segment",
        "-segment_time",
        str(chunk_seconds),
        "-c",
        "copy",
        "-reset_timestamps",
        "1",
        pattern,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed splitting audio into chunks: {proc.stderr.strip()}")

    chunk_files = sorted(chunks_dir.glob("chunk_*.mp3"))
    if not chunk_files:
        raise RuntimeError("Audio chunk splitter produced 0 files")

    result: list[tuple[Path, float]] = []
    offset = 0.0
    for chunk_file in chunk_files:
        if chunk_file.stat().st_size > MAX_UPLOAD_BYTES:
            raise RuntimeError(
                f"Audio chunk {chunk_file.name} exceeds 25 MB OpenRouter multipart upload limit"
            )
        result.append((chunk_file, round(offset, 4)))
        dur = _probe_audio_duration(chunk_file)
        offset += dur if dur > 0 else float(chunk_seconds)
    return result


def compute_acoustic_curves(
    audio_mp3: Path,
    sample_rate: int = 16000,
) -> tuple[list[float], list[float], list[int], float]:
    """Compute 100 ms RMS curve, 1-second RMS summaries, peak seconds, and ambient silence floor."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_mp3),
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
        return [], [], [], 0.01

    samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        return [], [], [], 0.01

    # 100 ms bins (1600 samples at 16 kHz)
    bin_100ms = max(1, sample_rate // 10)
    n_100ms = int(np.ceil(samples.size / bin_100ms))
    padded_100ms = np.zeros(n_100ms * bin_100ms, dtype=np.float32)
    padded_100ms[: samples.size] = samples
    frames_100ms = padded_100ms.reshape(n_100ms, bin_100ms)
    rms_100ms = np.sqrt(np.mean(frames_100ms * frames_100ms, axis=1))
    energy_100ms = [round(float(v), 5) for v in rms_100ms]

    # Ambient silence floor from 20th percentile of 100ms RMS energy
    if rms_100ms.size > 0:
        p20 = float(np.percentile(rms_100ms, 20))
        p50 = float(np.percentile(rms_100ms, 50))
        ambient_floor = round(max(0.008, min(p50 * 0.65, p20 * 2.2)), 5)
    else:
        ambient_floor = 0.01

    # Aggregate 1-second RMS summaries
    n_sec = int(np.ceil(samples.size / sample_rate))
    padded_1s = np.zeros(n_sec * sample_rate, dtype=np.float32)
    padded_1s[: samples.size] = samples
    frames_1s = padded_1s.reshape(n_sec, sample_rate)
    rms_1s = np.sqrt(np.mean(frames_1s * frames_1s, axis=1))
    energy_timeline = [round(float(val), 5) for val in rms_1s]

    if rms_1s.size == 0 or float(np.max(rms_1s)) < 1e-4:
        return energy_timeline, energy_100ms, [], ambient_floor

    mean_e = float(np.mean(rms_1s))
    std_e = float(np.std(rms_1s))
    threshold = max(mean_e + 1.35 * std_e, float(np.percentile(rms_1s, 88)))
    peaks = [int(i) for i, val in enumerate(rms_1s) if float(val) >= threshold and float(val) > 0.01]
    return energy_timeline, energy_100ms, peaks, ambient_floor


def compute_acoustic_energy(audio_mp3: Path, sample_rate: int = 16000) -> tuple[list[float], list[int]]:
    """Backward-compatible wrapper returning (1s_energy_timeline, peak_seconds)."""
    energy_1s, _energy_100ms, peaks, _floor = compute_acoustic_curves(audio_mp3, sample_rate=sample_rate)
    return energy_1s, peaks


async def _transcribe_single_chunk(
    client: httpx.AsyncClient,
    chunk_path: Path,
    offset_sec: float,
    settings: Settings,
    semaphore: asyncio.Semaphore,
    stt_mode: str = "auto_cheap",
) -> tuple[float, dict[str, Any]]:
    """POST a single <=15m MP3 chunk to OpenRouter /audio/transcriptions.

    Strictly avoids OpenRouter chat routing fields (`order`, `allow_fallbacks`, `sort`).
    """
    url = f"{settings.openrouter_base_url.rstrip('/')}/audio/transcriptions"
    headers = {"Authorization": f"Bearer {settings.openrouter_api_key}"}
    stt_model, forced_language = settings.resolve_stt_spec(stt_mode)
    # Deepgram Nova-3 defaults to English-only if language is omitted, dropping Hindi speech in Hinglish audio.
    # Passing language="hi" captures both verbatim English code-switched words AND crisp Hindi words.
    if stt_mode == "hinglish_pro" and forced_language is None:
        forced_language = "hi"

    async with semaphore:
        audio_bytes = chunk_path.read_bytes()
        if len(audio_bytes) > MAX_UPLOAD_BYTES:
            raise RuntimeError(f"Chunk {chunk_path.name} exceeds 25 MB limit")

        files = {"file": (chunk_path.name, audio_bytes, "audio/mpeg")}
        data: dict[str, Any] = {
            "model": stt_model,
            "response_format": "verbose_json",
            "timestamp_granularities[]": ["word", "segment"],
        }
        if forced_language:
            data["language"] = forced_language

        last_err: Exception | None = None
        for attempt in range(4):
            try:
                resp = await client.post(
                    url,
                    headers=headers,
                    data=data,
                    files=files,
                    timeout=OPENROUTER_TRANSCRIPTION_TIMEOUT_SECONDS,
                )
                if resp.status_code == 402 and "in_flight_budget_exhausted" in resp.text:
                    retry_after = float(resp.headers.get("Retry-After", "10") or "10")
                    wait_s = min(30.0, max(3.0, retry_after / 4.0)) * (attempt + 1)
                    logger.warning(
                        "OpenRouter in-flight budget exhausted for %s; waiting %.1fs before retry",
                        chunk_path.name,
                        wait_s,
                    )
                    await asyncio.sleep(wait_s)
                    raise httpx.HTTPStatusError(
                        f"Upstream 402 in-flight limit: {resp.text[:300]}",
                        request=resp.request,
                        response=resp,
                    )
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise httpx.HTTPStatusError(
                        f"Upstream {resp.status_code}: {resp.text[:300]}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                return offset_sec, resp.json()
            except Exception as exc:
                last_err = exc
                if attempt < 3 and "402 in-flight" not in str(exc):
                    await asyncio.sleep(1.5 * (attempt + 1))
        raise RuntimeError(
            f"OpenRouter STT failed for {chunk_path.name}: {type(last_err).__name__}: {last_err}"
        ) from last_err


def stitch_chunk_transcripts(
    chunk_responses: list[tuple[float, dict[str, Any]]],
    overlap_epsilon: float = 0.08,
) -> tuple[list[TranscriptWord], list[TranscriptSegment]]:
    """Stitch chunked verbose_json responses into one strictly monotonic word & segment timeline."""
    words: list[TranscriptWord] = []
    segments: list[TranscriptSegment] = []

    for offset_sec, payload in sorted(chunk_responses, key=lambda item: item[0]):
        raw_words = payload.get("words") or []
        raw_segments = payload.get("segments") or []

        if not raw_words and raw_segments:
            for seg in raw_segments:
                seg_words = seg.get("words") or []
                if seg_words:
                    raw_words.extend(seg_words)
                else:
                    tokens = str(seg.get("text", "")).strip().split()
                    s0 = float(seg.get("start", 0.0))
                    s1 = float(seg.get("end", s0 + max(0.3, 0.25 * len(tokens))))
                    span = max(0.05, (s1 - s0) / max(1, len(tokens)))
                    for idx, tok in enumerate(tokens):
                        raw_words.append(
                            {
                                "word": tok,
                                "start": s0 + idx * span,
                                "end": s0 + (idx + 1) * span,
                            }
                        )

        for w in raw_words:
            text = str(w.get("word", "")).strip()
            if not text:
                continue
            w_start = round(max(0.0, offset_sec + float(w.get("start", 0.0))), 3)
            w_end = round(max(w_start + 0.04, offset_sec + float(w.get("end", w_start + 0.1))), 3)
            raw_prob = w.get("probability")
            if raw_prob is None:
                raw_prob = w.get("confidence")
            w_conf = round(max(0.0, min(1.0, float(raw_prob if raw_prob is not None else 1.0))), 2)

            if words:
                prev = words[-1]
                # Deduplicate overlapping chunk seam words
                if w_start < prev.end - overlap_epsilon and text.lower() == prev.word.lower():
                    continue
                # Enforce strict monotonic non-decreasing start across chunks
                if w_start < prev.start:
                    w_start = prev.start
                elif w_start < prev.end:
                    w_start = max(prev.start, prev.end)
                if w_end <= w_start:
                    w_end = round(w_start + 0.04, 3)

            words.append(TranscriptWord(word=text, start=w_start, end=w_end, confidence=w_conf))

        for seg in raw_segments:
            seg_text = str(seg.get("text", "")).strip()
            if not seg_text:
                continue
            s_start = round(max(0.0, offset_sec + float(seg.get("start", 0.0))), 3)
            s_end = round(max(s_start + 0.1, offset_sec + float(seg.get("end", s_start + 0.5))), 3)
            if segments:
                prev_s = segments[-1]
                if s_start < prev_s.end - overlap_epsilon and seg_text == prev_s.text:
                    continue
                if s_start < prev_s.start:
                    s_start = prev_s.start
                    if s_end <= s_start:
                        s_end = round(s_start + 0.1, 3)
            segments.append(TranscriptSegment(text=seg_text, start=s_start, end=s_end))

    return words, segments


def _detect_transcript_language(
    chunk_responses: list[tuple[float, dict[str, Any]]],
    words: list[TranscriptWord],
    stt_mode: str,
) -> str:
    has_devanagari = any(any("\u0900" <= ch <= "\u097F" for ch in w.word) for w in words)
    has_latin = any(any("a" <= ch.lower() <= "z" for ch in w.word) for w in words)
    if stt_mode == "hinglish_pro" or (has_devanagari and has_latin):
        return "hinglish"
    if stt_mode == "hindi_clean" or has_devanagari:
        return "hi"
    chunk_langs: list[str] = []
    for _, payload in chunk_responses:
        lang = str(payload.get("language", "")).strip().lower()
        if lang in ("hindi", "hi"):
            chunk_langs.append("hi")
        elif lang in ("english", "en"):
            chunk_langs.append("en")
        elif lang:
            chunk_langs.append(lang[:8])
    if chunk_langs:
        counts: dict[str, int] = {}
        for l_code in chunk_langs:
            counts[l_code] = counts.get(l_code, 0) + 1
        return max(counts.items(), key=lambda kv: kv[1])[0]
    return "en"


def format_transcript_with_peaks(
    words: list[TranscriptWord],
    peak_seconds: list[int],
    window_start: float = 0.0,
    window_end: float | None = None,
    heatmap_peaks: list[int] | None = None,
) -> str:
    """Format transcript with [XXX.Xs | MM:SS], AUDIO_PEAK, YT_MOST_REPLAYED_PEAK, and Hindi danda breaks."""
    if not words:
        return ""

    filtered = [
        w
        for w in words
        if w.end >= window_start and (window_end is None or w.start <= window_end)
    ]
    if not filtered:
        return ""

    peak_set = {
        p for p in peak_seconds if p >= int(window_start) and (window_end is None or p <= int(window_end))
    }
    heatmap_set = {
        p for p in (heatmap_peaks or [])
        if p >= int(window_start) and (window_end is None or p <= int(window_end))
    }
    emitted_peaks: set[int] = set()
    emitted_heat: set[int] = set()
    lines: list[str] = []
    bucket_words: list[TranscriptWord] = []
    bucket_start = filtered[0].start

    def _fmt_ts(sec: float) -> str:
        s = max(0, int(sec))
        return f"{s // 60:02d}:{s % 60:02d}"

    def _flush_bucket() -> None:
        if not bucket_words:
            return
        b0 = int(bucket_words[0].start)
        b1 = int(bucket_words[-1].end)
        tags: list[str] = []
        for p in range(b0, b1 + 1):
            if p in peak_set and p not in emitted_peaks:
                emitted_peaks.add(p)
                tags.append(f"[{_fmt_ts(p)} - AUDIO_PEAK]")
                break
        for hp in range(b0, b1 + 1):
            if hp in heatmap_set and hp not in emitted_heat:
                emitted_heat.add(hp)
                tags.append(f"[{_fmt_ts(hp)} - YT_MOST_REPLAYED_PEAK]")
                break
        text = " ".join(w.word for w in bucket_words)
        t_sec = bucket_words[0].start
        t_end = bucket_words[-1].end
        tag_str = (" " + " ".join(tags)) if tags else ""
        lines.append(f"[{t_sec:.1f}s-{t_end:.1f}s | {_fmt_ts(t_sec)}]{tag_str} {text}")

    for w in filtered:
        bucket_words.append(w)
        # Treat Hindi danda (।) alongside . ? ! as sentence boundaries
        if (w.end - bucket_start >= 8.0) or w.word.endswith((".", "?", "!", "।")):
            _flush_bucket()
            bucket_words = []
            bucket_start = w.end

    _flush_bucket()
    return "\n".join(lines)


def _collect_faster_whisper_results(segments_iter: Any, info: Any) -> tuple[list[TranscriptWord], list[TranscriptSegment], str]:
    words: list[TranscriptWord] = []
    segments: list[TranscriptSegment] = []
    for seg in segments_iter:
        seg_text = str(getattr(seg, "text", "") or "").strip()
        s_start = round(max(0.0, float(getattr(seg, "start", 0.0))), 3)
        s_end = round(max(s_start + 0.05, float(getattr(seg, "end", s_start + 0.5))), 3)
        if seg_text:
            segments.append(TranscriptSegment(text=seg_text, start=s_start, end=s_end))
        for w in getattr(seg, "words", None) or []:
            w_txt = str(getattr(w, "word", "") or "").strip()
            if not w_txt:
                continue
            ws = round(max(0.0, float(getattr(w, "start", s_start))), 3)
            we = round(max(ws + 0.04, float(getattr(w, "end", ws + 0.1))), 3)
            raw_prob = getattr(w, "probability", None)
            w_conf = round(max(0.0, min(1.0, float(raw_prob if raw_prob is not None else 1.0))), 2)
            if words and ws < words[-1].start:
                ws = words[-1].start
                we = max(round(ws + 0.04, 3), we)
            words.append(TranscriptWord(word=w_txt, start=ws, end=we, confidence=w_conf))
    detected_lang = str(getattr(info, "language", "") or "en").strip().lower()[:8] or "en"
    return words, segments, detected_lang


def _normalize_detected_lang(raw: str | None) -> str:
    code = str(raw or "").strip().lower()
    if code in ("hindi", "hi"):
        return "hi"
    if code in ("english", "en"):
        return "en"
    if code in ("chinese", "zh"):
        return "zh"
    return code[:8] or "en"


def detect_language_3point(
    audio_path: Path,
    duration: float | None = None,
    *,
    model: Any | None = None,
    model_size: str = "large-v3-turbo",
    hw: Any = None,
    detector_fn: Any | None = None,
    stt_mode: str = "auto_cheap",
) -> str | None:
    """Detect majority spoken language from three 15s slices at 10%, 50%, and 85% for >90s audio."""
    import tempfile
    import wave

    if (stt_mode or "auto_cheap").strip().lower() != "auto_cheap":
        return None

    dur = float(duration if duration is not None else _probe_audio_duration(audio_path))
    if dur <= 90.0:
        return None

    local_model = model
    if detector_fn is None and local_model is None:
        try:
            import faster_whisper  # type: ignore
            from worker.hardware import detect_hardware_profile

            hw_profile = hw or detect_hardware_profile()
            if hw_profile.stt_device == "cuda":
                local_model = faster_whisper.WhisperModel(model_size, device="cuda", compute_type="float16")
            else:
                # Use lightweight tiny model on CPU for <3s mel-only language classification
                local_model = faster_whisper.WhisperModel("tiny", device="cpu", compute_type="int8")
        except Exception as exc:
            logger.info("3-point language detection skipped (faster-whisper unavailable: %s)", exc)
            return None

    slice_len = 15.0
    sample_fractions = (0.10, 0.50, 0.85)
    votes: list[tuple[str, float]] = []
    hi_secondary_probs: list[float] = []

    def _read_wav_f32(wav_file: Path) -> np.ndarray | None:
        try:
            with wave.open(str(wav_file), "rb") as wf:
                raw_pcm = wf.readframes(wf.getnframes())
            if not raw_pcm:
                return None
            return np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
        except Exception:
            return None

    with tempfile.TemporaryDirectory(prefix="clipu_lang3_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, frac in enumerate(sample_fractions):
            start_s = round(max(0.0, min(dur - slice_len, dur * frac)), 3)
            slice_wav = tmp_root / f"slice_{idx}.wav"
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{start_s:.3f}",
                    "-t",
                    f"{slice_len:.3f}",
                    "-i",
                    str(audio_path),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "wav",
                    str(slice_wav),
                ],
                capture_output=True,
                timeout=30,
            )
            if proc.returncode != 0 or not slice_wav.exists():
                continue
            try:
                if detector_fn is not None:
                    raw_lang, raw_prob = detector_fn(slice_wav)
                elif hasattr(local_model, "detect_language"):
                    audio_f32 = _read_wav_f32(slice_wav)
                    try:
                        res = local_model.detect_language(audio_f32 if audio_f32 is not None else str(slice_wav))
                    except TypeError:
                        res = local_model.detect_language(str(slice_wav))
                    raw_lang = res[0] if isinstance(res, tuple) and len(res) >= 1 else "en"
                    raw_prob = float(res[1]) if isinstance(res, tuple) and len(res) >= 2 else 1.0
                    if isinstance(res, tuple) and len(res) >= 3 and isinstance(res[2], (list, tuple)):
                        for item in res[2]:
                            if isinstance(item, (list, tuple)) and len(item) >= 2 and str(item[0]).lower() in ("hi", "hindi"):
                                try:
                                    hi_secondary_probs.append(float(item[1]))
                                except (TypeError, ValueError):
                                    pass
                else:
                    _segs, info = local_model.transcribe(str(slice_wav), beam_size=1)
                    raw_lang = getattr(info, "language", "en")
                    raw_prob = float(getattr(info, "language_probability", 1.0) or 1.0)
                lang_code = _normalize_detected_lang(str(raw_lang))
                prob_val = max(0.0, min(1.0, float(raw_prob)))
                votes.append((lang_code, prob_val))
            except Exception as exc:
                logger.warning("3-point language slice %d failed (%s)", idx, exc)

    if not votes:
        return None

    counts: dict[str, int] = {}
    sum_probs: dict[str, float] = {}
    max_probs: dict[str, float] = {}
    for lang_code, prob_val in votes:
        counts[lang_code] = counts.get(lang_code, 0) + 1
        sum_probs[lang_code] = sum_probs.get(lang_code, 0.0) + prob_val
        max_probs[lang_code] = max(max_probs.get(lang_code, 0.0), prob_val)

    winner = max(
        counts.keys(),
        key=lambda lc: (counts[lc], round(max_probs[lc], 6), round(sum_probs[lc], 6)),
    )
    if winner == "en":
        hi_hint = max(
            max(hi_secondary_probs, default=0.0),
            max_probs.get("hi", 0.0),
        )
        # Code-switched Hinglish indicator: English wins narrowly alongside meaningful Hindi signal
        if hi_hint >= 0.15 and max_probs.get("en", 1.0) < 0.92:
            winner = "hinglish"
    logger.info("3-point language votes=%s -> winner=%s", votes, winner)
    return winner


def transcribe_local_faster_whisper(
    audio_path: Path,
    model_size: str = "large-v3-turbo",
    language: str | None = None,
    hw: Any = None,
) -> tuple[list[TranscriptWord], list[TranscriptSegment], str]:
    """Run local faster-whisper using BatchedInferencePipeline on CUDA with OOM retry & CPU int8 fallback."""
    import faster_whisper  # type: ignore
    from worker.hardware import detect_hardware_profile

    hw_profile = hw or detect_hardware_profile()
    total_dur = _probe_audio_duration(audio_path)

    if hw_profile.stt_device == "cuda":
        try:
            model = faster_whisper.WhisperModel(model_size, device="cuda", compute_type="float16")
            effective_lang = language
            if effective_lang is None and total_dur > 90.0:
                detected_3pt = detect_language_3point(audio_path, duration=total_dur, model=model, hw=hw_profile)
                effective_lang = "hi" if detected_3pt == "hinglish" else detected_3pt
            if hw_profile.stt_batch_size > 1:
                batched = faster_whisper.BatchedInferencePipeline(model=model)
                try:
                    segs, info = batched.transcribe(
                        str(audio_path),
                        batch_size=hw_profile.stt_batch_size,
                        word_timestamps=True,
                        language=effective_lang,
                    )
                    return _collect_faster_whisper_results(segs, info)
                except RuntimeError as oom_exc:
                    logger.warning(
                        "CUDA batched STT (batch_size=%d) failed (%s); retrying with batch_size=4",
                        hw_profile.stt_batch_size,
                        oom_exc,
                    )
                    try:
                        import torch  # type: ignore

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                    segs, info = batched.transcribe(
                        str(audio_path),
                        batch_size=4,
                        word_timestamps=True,
                        language=effective_lang,
                    )
                    return _collect_faster_whisper_results(segs, info)
            else:
                segs, info = model.transcribe(
                    str(audio_path),
                    word_timestamps=True,
                    language=effective_lang,
                )
                return _collect_faster_whisper_results(segs, info)
        except RuntimeError as cuda_exc:
            logger.warning("CUDA faster-whisper failed (%s); falling back to CPU int8", cuda_exc)

    # Low-memory sequential CPU path
    cpu_model = faster_whisper.WhisperModel(model_size, device="cpu", compute_type="int8")
    effective_cpu_lang = language
    if effective_cpu_lang is None and total_dur > 90.0:
        detected_3pt_cpu = detect_language_3point(audio_path, duration=total_dur, hw=hw_profile)
        effective_cpu_lang = "hi" if detected_3pt_cpu == "hinglish" else detected_3pt_cpu
    segs, info = cpu_model.transcribe(
        str(audio_path),
        word_timestamps=True,
        language=effective_cpu_lang,
    )
    return _collect_faster_whisper_results(segs, info)


def _needs_hinglish_recovery(
    chunk_results: list[tuple[float, dict[str, Any]]],
    words: list[TranscriptWord],
) -> bool:
    """Detect Whisper-auto Urdu script drift, Hindi-tagged hallucinations, or >3x phrase loops."""
    if not words:
        return False
    # Urdu / Arabic script instead of Devanagari/Latin
    if any(any("\u0600" <= ch <= "\u06FF" for ch in w.word) for w in words):
        return True
    # Whisper auto reporting Hindi/Urdu while producing garbled repeated phrases
    for _, payload in chunk_results:
        lang = str(payload.get("language", "")).strip().lower()
        if lang in ("urdu", "ur", "hindi", "hi"):
            return True
    # Repeated 3-gram loop >= 4 times in a row (classic Whisper mis-language loop on Hinglish)
    tokens = [w.word.strip().lower().strip(".,!?।") for w in words if w.word.strip()]
    if len(tokens) >= 12:
        streak = 1
        for i in range(3, len(tokens) - 2, 3):
            if tokens[i : i + 3] == tokens[i - 3 : i]:
                streak += 1
                if streak >= 4:
                    return True
            else:
                streak = 1
    return False


async def transcribe_and_analyze_audio(
    audio_mp3: Path,
    job_dir: Path,
    settings: Settings | None = None,
    stt_mode: str = "auto_cheap",
    stt_transport: httpx.AsyncBaseTransport | None = None,
) -> TranscriptResult:
    """Run Stage 2: chunked OpenRouter STT (or local faster-whisper) + parallel 100ms & 1s RMS curves."""
    settings = settings or get_settings()
    total_duration = _probe_audio_duration(audio_mp3)
    energy_task = asyncio.to_thread(compute_acoustic_curves, audio_mp3)

    if (settings.openrouter_stt_model or "").strip().lower() == "local/faster-whisper":
        from worker.hardware import detect_hardware_profile

        hw = detect_hardware_profile(settings)
        _, lang = settings.resolve_stt_spec(stt_mode)
        (words, segments, detected_lang), (energy_timeline, energy_100ms, peak_seconds, ambient_floor) = await asyncio.gather(
            asyncio.to_thread(transcribe_local_faster_whisper, audio_mp3, "large-v3-turbo", lang, hw),
            energy_task,
        )
        result = TranscriptResult(
            words=words,
            segments=segments,
            energy_timeline=energy_timeline,
            energy_100ms=energy_100ms,
            ambient_silence_floor=ambient_floor,
            peak_seconds=peak_seconds,
            duration=total_duration,
            language=detected_lang,
            cost_usd=0.0,
            confidence_available=True,
        )
        (job_dir / "transcript.json").write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        return result

    chunks_dir = job_dir / "stt_chunks"
    chunks = split_audio_into_chunks(
        audio_mp3=audio_mp3,
        chunks_dir=chunks_dir,
        chunk_seconds=settings.stt_chunk_seconds,
    )

    if not settings.openrouter_api_key and stt_transport is None:
        raise RuntimeError(
            "OPENROUTER_API_KEY is missing in .env; cannot call OpenRouter /audio/transcriptions."
        )

    semaphore = asyncio.Semaphore(max(1, min(3, settings.stt_max_concurrency)))
    client_kwargs: dict[str, Any] = {}
    if stt_transport is not None:
        client_kwargs["transport"] = stt_transport

    effective_stt_mode = stt_mode
    async with httpx.AsyncClient(**client_kwargs) as client:
        stt_tasks = [
            _transcribe_single_chunk(client, chunk_path, offset_sec, settings, semaphore, stt_mode=effective_stt_mode)
            for chunk_path, offset_sec in chunks
        ]
        chunk_results, (energy_timeline, energy_100ms, peak_seconds, ambient_floor) = await asyncio.gather(
            asyncio.gather(*stt_tasks),
            energy_task,
        )

        words, segments = stitch_chunk_transcripts(list(chunk_results))
        if effective_stt_mode == "auto_cheap" and stt_transport is None and _needs_hinglish_recovery(list(chunk_results), words):
            logger.info("Auto STT detected Hindi/Urdu/repetition pattern; re-transcribing with hinglish_pro (nova-3 hi)")
            effective_stt_mode = "hinglish_pro"
            retry_tasks = [
                _transcribe_single_chunk(client, chunk_path, offset_sec, settings, semaphore, stt_mode="hinglish_pro")
                for chunk_path, offset_sec in chunks
            ]
            chunk_results = list(await asyncio.gather(*retry_tasks))
            words, segments = stitch_chunk_transcripts(list(chunk_results))

    detected_lang = _detect_transcript_language(list(chunk_results), words, effective_stt_mode)
    total_cost = 0.0
    for _, payload in chunk_results:
        usage = payload.get("usage")
        if isinstance(usage, dict) and usage.get("cost") is not None:
            try:
                total_cost += float(usage["cost"])
            except (TypeError, ValueError):
                pass
    has_real_probs = any(
        w.get("probability") is not None
        for _, payload in chunk_results
        for w in (payload.get("words") or [])
    )
    result = TranscriptResult(
        words=words,
        segments=segments,
        energy_timeline=energy_timeline,
        energy_100ms=energy_100ms,
        ambient_silence_floor=ambient_floor,
        peak_seconds=peak_seconds,
        duration=total_duration,
        language=detected_lang,
        cost_usd=round(total_cost, 6),
        confidence_available=has_real_probs,
    )
    (job_dir / "transcript.json").write_text(
        json.dumps(result.to_dict(), indent=2),
        encoding="utf-8",
    )
    return result
