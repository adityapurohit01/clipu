"""Silero VAD ONNX Silence & Isolated Filler Jump-Cuts (FFmpeg + numpy, no torchaudio)."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from worker.audio_polish import decode_audio_pcm
from worker.edl_schema import TimeRange
from worker.ingest import probe_media
from worker.transcribe import TranscriptWord

logger = logging.getLogger(__name__)

_VAD_LOCK = threading.Lock()
_VAD_MODEL: Any | None = None

_FILLER_TOKENS = frozenset({"um", "uh", "uhm", "umm", "erm", "er", "ah", "ahh", "hmm"})
_PUNCT_STRIP_RE = re.compile(r"[^a-zA-Z0-9\u0900-\u097F]")


def get_silero_vad_model() -> Any:
    """Thread-safe singleton loader for Silero VAD ONNX model (no torchaudio)."""
    global _VAD_MODEL
    with _VAD_LOCK:
        if _VAD_MODEL is None:
            from silero_vad import load_silero_vad

            _VAD_MODEL = load_silero_vad(onnx=True)
        return _VAD_MODEL


def _normalize_word_token(word: str) -> str:
    return _PUNCT_STRIP_RE.sub("", word or "").lower().strip()


def _find_isolated_filler_indices(
    clip_words: Sequence[TranscriptWord],
    min_gap_sec: float = 0.14,
) -> set[int]:
    """Identify standalone non-lexical filler tokens separated from connected speech."""
    isolated: set[int] = set()
    n = len(clip_words)
    for idx, w in enumerate(clip_words):
        tok = _normalize_word_token(w.word)
        if tok not in _FILLER_TOKENS:
            continue
        prev_gap = (w.start - clip_words[idx - 1].end) if idx > 0 else min_gap_sec
        next_gap = (clip_words[idx + 1].start - w.end) if idx + 1 < n else min_gap_sec
        low_conf = float(getattr(w, "confidence", 1.0)) < 0.78
        if (prev_gap >= min_gap_sec and next_gap >= min_gap_sec) or (
            low_conf and (prev_gap >= 0.08 or next_gap >= 0.08)
        ):
            isolated.add(idx)
    return isolated


def _merge_intervals(
    intervals: Sequence[tuple[float, float]],
    gap_tol: float = 0.45,
) -> list[tuple[float, float]]:
    ordered = sorted(
        [(float(s), float(e)) for s, e in intervals if float(e) > float(s) + 0.01],
        key=lambda x: (x[0], x[1]),
    )
    if not ordered:
        return []
    merged: list[tuple[float, float]] = [ordered[0]]
    for s0, e0 in ordered[1:]:
        ps, pe = merged[-1]
        if s0 - pe <= gap_tol:
            merged[-1] = (ps, max(pe, e0))
        else:
            merged.append((s0, e0))
    return [(round(s, 3), round(e, 3)) for s, e in merged]


def _subtract_intervals(
    base: Sequence[tuple[float, float]],
    cuts: Sequence[tuple[float, float]],
    min_piece_sec: float = 0.12,
) -> list[tuple[float, float]]:
    if not cuts:
        return list(base)
    res = list(base)
    for cs, ce in sorted(cuts):
        next_res: list[tuple[float, float]] = []
        for bs, be in res:
            if ce <= bs or cs >= be:
                next_res.append((bs, be))
                continue
            if cs > bs + min_piece_sec:
                next_res.append((bs, round(cs, 3)))
            if be > ce + min_piece_sec:
                next_res.append((round(ce, 3), be))
        res = next_res
    return res


def remap_time_through_keep_intervals(
    t: float,
    keep_intervals: Sequence[tuple[float, float]],
) -> float:
    """Map an original clip-relative timestamp onto the compacted post-jumpcut timeline."""
    acc = 0.0
    for s0, e0 in keep_intervals:
        if t <= s0:
            return round(acc, 3)
        if s0 <= t <= e0:
            return round(acc + (t - s0), 3)
        acc += e0 - s0
    return round(acc, 3)


def _ffmpeg_concat_keep_intervals(
    input_video_path: Path,
    output_video_path: Path,
    keep_intervals: Sequence[tuple[float, float]],
    has_audio: bool,
) -> None:
    """Trim and concatenate keep_intervals cleanly with short audio cross/micro-fades."""
    n = len(keep_intervals)
    fg_lines: list[str] = []
    if n == 1:
        s0, e0 = keep_intervals[0]
        fg_lines.append(f"[0:v]trim=start={s0:.3f}:end={e0:.3f},setpts=PTS-STARTPTS[vout]")
        if has_audio:
            seg_d = max(0.05, e0 - s0)
            fade_out_st = max(0.0, seg_d - 0.008)
            fade = (
                f",afade=t=in:st=0:d=0.008,afade=t=out:st={fade_out_st:.3f}:d=0.008"
                if seg_d >= 0.08
                else ""
            )
            fg_lines.append(f"[0:a]atrim=start={s0:.3f}:end={e0:.3f},asetpts=PTS-STARTPTS{fade}[aout]")
    else:
        v_splits = "".join(f"[vs{i}]" for i in range(n))
        fg_lines.append(f"[0:v]split={n}{v_splits}")
        if has_audio:
            a_splits = "".join(f"[as{i}]" for i in range(n))
            fg_lines.append(f"[0:a]asplit={n}{a_splits}")
        v_concat_ins: list[str] = []
        a_concat_ins: list[str] = []
        for i, (s0, e0) in enumerate(keep_intervals):
            fg_lines.append(f"[vs{i}]trim=start={s0:.3f}:end={e0:.3f},setpts=PTS-STARTPTS[vc{i}]")
            v_concat_ins.append(f"[vc{i}]")
            if has_audio:
                seg_d = max(0.05, e0 - s0)
                fade_out_st = max(0.0, seg_d - 0.008)
                fade = (
                    f",afade=t=in:st=0:d=0.008,afade=t=out:st={fade_out_st:.3f}:d=0.008"
                    if seg_d >= 0.08
                    else ""
                )
                fg_lines.append(
                    f"[as{i}]atrim=start={s0:.3f}:end={e0:.3f},asetpts=PTS-STARTPTS{fade}[ac{i}]"
                )
                a_concat_ins.append(f"[ac{i}]")
        if has_audio:
            paired = "".join(f"{v_concat_ins[i]}{a_concat_ins[i]}" for i in range(n))
            fg_lines.append(f"{paired}concat=n={n}:v=1:a=1[vout][aout]")
        else:
            fg_lines.append(f"{''.join(v_concat_ins)}concat=n={n}:v=1:a=0[vout]")

    with tempfile.TemporaryDirectory(prefix="clipu_jcut_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        fscript = tmp_root / "jumpcut_filter.txt"
        fscript.write_text(";\n".join(fg_lines), encoding="utf-8")
        target_out = tmp_root / "cut_out.mp4" if input_video_path.resolve() == output_video_path.resolve() else output_video_path

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_video_path),
            "-filter_complex_script",
            str(fscript),
            "-map",
            "[vout]",
        ]
        if has_audio:
            cmd.extend(["-map", "[aout]", "-c:a", "aac", "-ar", "48000", "-b:a", "192k"])
        else:
            cmd.append("-an")
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(target_out),
            ]
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        if proc.returncode != 0 or not target_out.exists() or target_out.stat().st_size == 0:
            raise RuntimeError(f"Jump-cut FFmpeg concat failed: {proc.stderr.strip()}")
        if target_out != output_video_path:
            shutil.move(str(target_out), str(output_video_path))


def remap_protected_pauses(
    protected_pauses: Sequence[TimeRange],
    keep_intervals: Sequence[tuple[float, float]],
) -> list[TimeRange]:
    """Remap protected pause intervals through jump-cut keep_intervals."""
    out: list[TimeRange] = []
    for pp in protected_pauses or ():
        ns = remap_time_through_keep_intervals(float(pp.start), keep_intervals)
        ne = remap_time_through_keep_intervals(float(pp.end), keep_intervals)
        if ne - ns >= 0.15:
            out.append(TimeRange(start=ns, end=ne, reason=pp.reason))
    return out


def apply_whole_phrase_speedup(
    input_video_path: Path,
    output_video_path: Path,
    clip_words: Sequence[TranscriptWord],
    speed_factor: float = 1.06,
    target_fps: int = 30,
    protected_pauses: Sequence[TimeRange] = (),
    climax_ts: float | None = None,
) -> tuple[Path, list[TranscriptWord], list[TimeRange], float | None]:
    """Apply whole-phrase CFR-locked pitch-preserved speedup (atempo + setpts=PTS/speed).

    Ensures strict CFR (-r {target_fps} -fps_mode cfr) and aresample=async=1:first_pts=0
    so abs(v_dur - a_dur) < 0.05s, and scales all word/pause/climax timestamps by 1 / speed_factor.
    """
    speed = max(1.0, min(1.25, float(speed_factor or 1.0)))
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    if speed <= 1.005:
        if input_video_path.resolve() != output_video_path.resolve():
            shutil.copy2(input_video_path, output_video_path)
        return output_video_path, list(clip_words), list(protected_pauses), climax_ts

    meta = probe_media(input_video_path)
    fps_val = max(24, int(round(target_fps or meta.fps or 30)))

    # Chain atempo filters if ever > 2.0 (here 1.05..1.08 fits in single atempo)
    vf_expr = f"setpts=PTS/{speed:.6f},fps={fps_val}"
    af_expr = f"atempo={speed:.6f},aresample=async=1:first_pts=0"

    with tempfile.TemporaryDirectory(prefix="clipu_atempo_") as td:
        tmp_out = Path(td) / "speedup.mp4"
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_video_path),
            "-vf",
            vf_expr,
            "-r",
            str(fps_val),
            "-fps_mode",
            "cfr",
        ]
        if meta.has_audio:
            cmd.extend(["-af", af_expr, "-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "192k"])
        else:
            cmd.append("-an")
        cmd.extend(
            [
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(tmp_out),
            ]
        )
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        if proc.returncode != 0 or not tmp_out.exists() or tmp_out.stat().st_size == 0:
            raise RuntimeError(f"Whole-phrase speedup FFmpeg failed: {proc.stderr.strip()}")
        shutil.move(str(tmp_out), str(output_video_path))

    inv = 1.0 / speed
    scaled_words = [
        TranscriptWord(
            word=w.word,
            start=round(float(w.start) * inv, 3),
            end=round(max(float(w.start) * inv + 0.04, float(w.end) * inv), 3),
            confidence=round(max(0.0, min(1.0, float(getattr(w, "confidence", 1.0)))), 2),
        )
        for w in clip_words
    ]
    scaled_pauses = [
        TimeRange(
            start=round(float(pp.start) * inv, 3),
            end=round(float(pp.end) * inv, 3),
            reason=pp.reason,
        )
        for pp in (protected_pauses or ())
        if float(pp.end) > float(pp.start)
    ]
    scaled_climax = round(float(climax_ts) * inv, 3) if climax_ts is not None else None
    return output_video_path, scaled_words, scaled_pauses, scaled_climax


def apply_jump_cuts(
    input_video_path: Path,
    output_video_path: Path,
    clip_words: Sequence[TranscriptWord],
    enable_jumpcuts: bool = True,
    min_silence_cut_sec: float = 0.45,
    pad_sec: float = 0.12,
    min_clip_keep_sec: float = 2.0,
    protected_pauses: Sequence[TimeRange] = (),
) -> tuple[Path, list[TranscriptWord], list[tuple[float, float]]]:
    """Remove dead silence gaps and isolated fillers via Silero VAD ONNX, remapping word timestamps."""
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    meta = probe_media(input_video_path)
    dur = max(0.0, float(meta.duration))

    if not enable_jumpcuts or not meta.has_audio or dur < min_clip_keep_sec:
        if input_video_path.resolve() != output_video_path.resolve():
            shutil.copy2(input_video_path, output_video_path)
        return output_video_path, list(clip_words), [(0.0, round(dur, 3))]

    samples_16k = decode_audio_pcm(input_video_path, sample_rate=16000)
    if samples_16k.size < 1600:
        if input_video_path.resolve() != output_video_path.resolve():
            shutil.copy2(input_video_path, output_video_path)
        return output_video_path, list(clip_words), [(0.0, round(dur, 3))]

    vad_intervals: list[tuple[float, float]] = []
    try:
        import torch
        from silero_vad import get_speech_timestamps

        vad_model = get_silero_vad_model()
        tensor = torch.from_numpy(np.ascontiguousarray(samples_16k, dtype=np.float32))
        stamps = get_speech_timestamps(
            tensor,
            vad_model,
            threshold=0.45,
            sampling_rate=16000,
            min_speech_duration_ms=150,
            min_silence_duration_ms=250,
            speech_pad_ms=int(round(pad_sec * 1000)),
            return_seconds=True,
        )
        for st in stamps:
            s0 = max(0.0, float(st["start"]))
            e0 = min(dur, float(st["end"]))
            if e0 > s0 + 0.05:
                vad_intervals.append((s0, e0))
    except Exception as exc:
        logger.warning("Silero VAD jump-cut detection failed (%s); skipping jump cuts", exc)
        if input_video_path.resolve() != output_video_path.resolve():
            shutil.copy2(input_video_path, output_video_path)
        return output_video_path, list(clip_words), [(0.0, round(dur, 3))]

    filler_indices = _find_isolated_filler_indices(clip_words)
    filler_cuts: list[tuple[float, float]] = []
    word_intervals: list[tuple[float, float]] = []

    for idx, w in enumerate(clip_words):
        if idx in filler_indices:
            cs = max(0.0, float(w.start) + 0.01)
            ce = min(dur, float(w.end) - 0.01)
            if ce > cs + 0.08:
                filler_cuts.append((cs, ce))
        else:
            ws = max(0.0, float(w.start) - pad_sec)
            we = min(dur, float(w.end) + pad_sec)
            if we > ws + 0.05:
                word_intervals.append((ws, we))

    # Never chop a clip that has neither VAD speech nor words (e.g., synthetic instrumental/tone)
    if not vad_intervals and not word_intervals:
        if input_video_path.resolve() != output_video_path.resolve():
            shutil.copy2(input_video_path, output_video_path)
        return output_video_path, list(clip_words), [(0.0, round(dur, 3))]

    # Preserve any silence overlapping protected_pauses (padded ±0.08s)
    protected_intervals: list[tuple[float, float]] = []
    for pp in protected_pauses or ():
        ps = max(0.0, float(pp.start) - 0.08)
        pe = min(dur, float(pp.end) + 0.08)
        if pe > ps + 0.05:
            protected_intervals.append((ps, pe))

    combined_keep = _merge_intervals(
        vad_intervals + word_intervals + protected_intervals,
        gap_tol=min_silence_cut_sec,
    )
    if filler_cuts:
        filtered_filler_cuts = [
            fc
            for fc in filler_cuts
            if not any(not (fc[1] <= ps or fc[0] >= pe) for ps, pe in protected_intervals)
        ]
        if filtered_filler_cuts:
            combined_keep = _subtract_intervals(combined_keep, filtered_filler_cuts, min_piece_sec=0.14)
            combined_keep = _merge_intervals(combined_keep, gap_tol=0.06)

    kept_total = sum(e - s for s, e in combined_keep)
    saved_total = dur - kept_total
    if not combined_keep or kept_total < min_clip_keep_sec or saved_total < 0.25:
        if input_video_path.resolve() != output_video_path.resolve():
            shutil.copy2(input_video_path, output_video_path)
        return output_video_path, list(clip_words), [(0.0, round(dur, 3))]

    _ffmpeg_concat_keep_intervals(
        input_video_path=input_video_path,
        output_video_path=output_video_path,
        keep_intervals=combined_keep,
        has_audio=meta.has_audio,
    )

    remapped_words: list[TranscriptWord] = []
    for idx, w in enumerate(clip_words):
        if idx in filler_indices:
            continue
        ns = remap_time_through_keep_intervals(float(w.start), combined_keep)
        ne = remap_time_through_keep_intervals(float(w.end), combined_keep)
        if ne <= ns:
            ne = round(ns + 0.06, 3)
        remapped_words.append(
            TranscriptWord(
                word=w.word,
                start=ns,
                end=ne,
                confidence=round(max(0.0, min(1.0, float(getattr(w, "confidence", 1.0)))), 2),
            )
        )

    logger.info(
        "Jump-cuts trimmed %.2fs -> %.2fs (%d keep spans, %d filler words cut)",
        dur,
        kept_total,
        len(combined_keep),
        len(filler_indices),
    )
    return output_video_path, remapped_words, combined_keep
