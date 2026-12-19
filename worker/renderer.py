"""Stage 7b: Single-Pass FFmpeg Compositor, Karaoke Burn-In & Two-Pass Loudnorm Renderer."""

from __future__ import annotations

import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from backend.config import (
    HARD_MAX_CLIP_DURATION_SEC,
    SAFE_RENDER_CEILING_SEC,
    Settings,
    get_settings,
)
from worker.captions import generate_ass_subtitles, generate_depth_hero_ass
from worker.compute_adapter import get_compute_profile
from worker.hardware import HardwareProfile, detect_hardware_profile
from worker.ingest import probe_media
from worker.manifest import CaptionWord, ClipManifest, DepthHeroBeat, PaneSpec, ShotSpec
from worker.matte_stabilizer import stabilize_matte_sequence
from worker.matting import MattingBackend, get_matting_backend, run_selective_matting
from worker.spatial_layout import sync_manifest_from_text_layout
from worker.templates import get_template
from worker.thumbnail import generate_thumbnails_from_raw

logger = logging.getLogger(__name__)


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape Windows/POSIX paths for FFmpeg filtergraph script arguments."""
    resolved = path.resolve().as_posix()
    escaped = resolved.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    return f"'{escaped}'"


def _detect_nonsilent_intervals(
    video_path: Path,
    silence_trim_ms: int,
    total_duration: float,
    fps: float,
) -> list[tuple[float, float]]:
    """Use FFmpeg silencedetect to identify speech intervals when silence trimming is enabled."""
    if silence_trim_ms <= 0:
        return [(0.0, total_duration)]

    min_sil = max(0.2, silence_trim_ms / 1000.0)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(video_path),
            "-af",
            f"silencedetect=noise=-35dB:d={min_sil:.3f}",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    stderr = proc.stderr or ""
    starts = [float(m.group(1)) for m in re.finditer(r"silence_start:\s*([0-9.]+)", stderr)]
    ends = [float(m.group(1)) for m in re.finditer(r"silence_end:\s*([0-9.]+)", stderr)]

    if not starts:
        return [(0.0, total_duration)]

    pad = 2.0 / max(1.0, fps)
    silences: list[tuple[float, float]] = []
    for idx, s0 in enumerate(starts):
        s1 = ends[idx] if idx < len(ends) else total_duration
        trim_s = s0 + pad
        trim_e = s1 - pad
        if trim_e > trim_s + 0.05:
            silences.append((trim_s, trim_e))

    if not silences:
        return [(0.0, total_duration)]

    kept: list[tuple[float, float]] = []
    cursor = 0.0
    for s0, s1 in silences:
        if s0 > cursor + 0.05:
            kept.append((round(cursor, 4), round(s0, 4)))
        cursor = max(cursor, s1)
    if total_duration > cursor + 0.05:
        kept.append((round(cursor, 4), round(total_duration, 4)))
    return kept or [(0.0, total_duration)]


def _remap_time_through_intervals(t: float, intervals: Sequence[tuple[float, float]]) -> float:
    acc = 0.0
    for s0, s1 in intervals:
        if t <= s0:
            return round(acc, 3)
        if s0 <= t <= s1:
            return round(acc + (t - s0), 3)
        acc += s1 - s0
    return round(acc, 3)


def _remap_words_for_silence_trim(
    words: list[CaptionWord],
    intervals: Sequence[tuple[float, float]],
) -> list[CaptionWord]:
    out: list[CaptionWord] = []
    for w in words:
        ns = _remap_time_through_intervals(w.start, intervals)
        ne = _remap_time_through_intervals(w.end, intervals)
        if ne <= ns:
            ne = round(ns + 0.06, 3)
        out.append(CaptionWord(id=w.id, word=w.word, start=ns, end=ne, emphasis=w.emphasis))
    return out


def _simplify_piecewise_points(
    points: Sequence[tuple[float, float]],
    tol_px: float = 0.5,
) -> list[tuple[float, float]]:
    """Collapse plateaus and collinear runs within tol_px to keep FFmpeg crop expressions compact."""
    ordered: list[tuple[float, float]] = []
    for raw_t, raw_v in points:
        t = float(raw_t)
        v = float(raw_v)
        if ordered and t <= ordered[-1][0] + 1e-4:
            ordered[-1] = (ordered[-1][0], v)
        else:
            ordered.append((t, v))

    if len(ordered) <= 1:
        return ordered

    vals = [v for _, v in ordered]
    if max(vals) - min(vals) <= tol_px:
        return [(ordered[0][0], ordered[0][1])]

    keep = [False] * len(ordered)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, len(ordered) - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo <= 1:
            continue
        t0, v0 = ordered[lo]
        t1, v1 = ordered[hi]
        dt = max(1e-6, t1 - t0)
        max_err = -1.0
        split_idx = -1
        for idx in range(lo + 1, hi):
            ti, vi = ordered[idx]
            interp = v0 + (v1 - v0) * ((ti - t0) / dt)
            err = abs(vi - interp)
            if err > max_err:
                max_err = err
                split_idx = idx
        if max_err > tol_px and split_idx > lo:
            keep[split_idx] = True
            stack.append((lo, split_idx))
            stack.append((split_idx, hi))

    return [pt for pt, k in zip(ordered, keep) if k]


def _build_piecewise_expr(points: list[tuple[float, float]]) -> str:
    """Build balanced binary-tree piecewise linear FFmpeg expression over time `t`.

    Using O(log N) binary splits ``if(lt(t,t_mid),left,right)`` instead of O(N)
    right-nested ``if(between(t,...))`` prevents FFmpeg ``libavutil/eval`` from
    hitting its ~100-level AST nesting limit on long DYNAMIC_PAN clips (50-180s).
    """
    pts = _simplify_piecewise_points(points, tol_px=0.5)
    if not pts:
        return "0.00"
    if len(pts) == 1:
        return f"{pts[0][1]:.2f}"

    segs: list[tuple[float, str]] = []
    if pts[0][0] > 0.001:
        segs.append((pts[0][0], f"{pts[0][1]:.2f}"))

    for idx in range(len(pts) - 1):
        t0, v0 = pts[idx]
        t1, v1 = pts[idx + 1]
        if abs(v1 - v0) <= 0.01:
            seg_expr = f"{v0:.2f}"
        else:
            dt = max(0.001, t1 - t0)
            slope = (v1 - v0) / dt
            seg_expr = f"({v0:.2f}+({slope:.4f})*(t-{t0:.3f}))"
        segs.append((t1, seg_expr))

    # Clamp t >= last keyframe time to final coordinate instead of extrapolating.
    segs.append((float("inf"), f"{pts[-1][1]:.2f}"))

    def _build_tree(lo: int, hi: int) -> str:
        if lo == hi:
            return segs[lo][1]
        mid = (lo + hi) // 2
        t_split = segs[mid][0]
        return f"if(lt(t,{t_split:.3f}),{_build_tree(lo, mid)},{_build_tree(mid + 1, hi)})"

    return _build_tree(0, len(segs) - 1)


def _build_pane_filter(
    in_label: str,
    out_label: str,
    pane: PaneSpec,
    target_w: int,
    target_h: int,
    src_w: int,
    src_h: int,
) -> str:
    """Build crop+scale+setsar=1 filter chain for STATIONARY or DYNAMIC_PAN pane."""
    x1, y1, x2, y2 = pane.crop_box
    cw = max(2, min(src_w, x2 - x1))
    ch = max(2, min(src_h, y2 - y1))
    cw -= cw % 2
    ch -= ch % 2
    x1 = max(0, min(src_w - cw, x1))
    y1 = max(0, min(src_h - ch, y1))

    if pane.mode == "DYNAMIC_PAN" and len(pane.keyframes) >= 2:
        x_pts = [(kf.t, float(kf.crop_box[0] * 2)) for kf in pane.keyframes]
        y_pts = [(kf.t, float(kf.crop_box[1] * 2)) for kf in pane.keyframes]
        x_expr = _build_piecewise_expr(x_pts)
        y_expr = _build_piecewise_expr(y_pts)
        return (
            f"[{in_label}]scale=iw*2:ih*2:flags=bilinear,"
            f"crop=w={cw * 2}:h={ch * 2}:x='{x_expr}':y='{y_expr}',"
            f"scale={target_w}:{target_h}:flags=lanczos,setsar=1[{out_label}]"
        )

    return (
        f"[{in_label}]crop=w={cw}:h={ch}:x={x1}:y={y1},"
        f"scale={target_w}:{target_h}:flags=lanczos,setsar=1[{out_label}]"
    )


def _measure_loudnorm(
    input_video: Path,
    target_lufs: float,
    keep_intervals: Sequence[tuple[float, float]] | None = None,
) -> dict[str, str] | None:
    """Loudnorm Pass 1: measure integrated loudness, true peak, LRA, and threshold."""
    if keep_intervals and len(keep_intervals) > 1:
        segs = []
        labels = []
        for idx, (s0, s1) in enumerate(keep_intervals):
            segs.append(f"[0:a]atrim=start={s0:.4f}:end={s1:.4f},asetpts=PTS-STARTPTS[a{idx}]")
            labels.append(f"[a{idx}]")
        fc = (
            ";".join(segs)
            + f";{''.join(labels)}concat=n={len(keep_intervals)}:v=0:a=1[am];"
            f"[am]loudnorm=I={target_lufs}:TP=-1.0:LRA=11:print_format=json[aout]"
        )
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(input_video),
            "-filter_complex",
            fc,
            "-map",
            "[aout]",
            "-ar",
            "48000",
            "-f",
            "null",
            "-",
        ]
    else:
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(input_video),
            "-vn",
            "-af",
            f"loudnorm=I={target_lufs}:TP=-1.0:LRA=11:print_format=json",
            "-ar",
            "48000",
            "-f",
            "null",
            "-",
        ]

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    match = re.search(r"\{\s*\"input_i\"\s*:.*?\}", proc.stderr or "", re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def _build_shot_filter_graph(
    shot: ShotSpec,
    in_label: str,
    out_label: str,
    src_w: int,
    src_h: int,
    out_w: int,
    out_h: int,
) -> list[str]:
    """Build filtergraph lines for one shot according to its layout template."""
    lines: list[str] = []
    half_h = out_h // 2

    if shot.layout in ("SPLIT", "SCREENCAST", "GAMING"):
        top_pane = shot.panes.get("top") or PaneSpec(crop_box=[0, 0, src_w, src_h])
        bot_pane = shot.panes.get("bottom") or PaneSpec(crop_box=[0, 0, src_w, src_h])
        t_in = f"{in_label}_t"
        b_in = f"{in_label}_b"
        t_out = f"{in_label}_to"
        b_out = f"{in_label}_bo"
        lines.append(f"[{in_label}]split=2[{t_in}][{b_in}]")
        lines.append(_build_pane_filter(t_in, t_out, top_pane, out_w, half_h, src_w, src_h))
        lines.append(_build_pane_filter(b_in, b_out, bot_pane, out_w, half_h, src_w, src_h))
        lines.append(f"[{t_out}][{b_out}]vstack=inputs=2,setsar=1[{out_label}]")
        return lines

    if shot.layout == "WIDE_BLUR":
        main_pane = shot.panes.get("main") or PaneSpec(crop_box=[0, 0, src_w, src_h])
        x1, y1, x2, y2 = main_pane.crop_box
        cw = max(2, min(src_w, x2 - x1))
        ch = max(2, min(src_h, y2 - y1))
        cw -= cw % 2
        ch -= ch % 2
        bg_in = f"{in_label}_bg"
        fg_in = f"{in_label}_fg"
        bg_out = f"{in_label}_bgo"
        fg_out = f"{in_label}_fgo"
        lines.append(f"[{in_label}]split=2[{bg_in}][{fg_in}]")
        lines.append(
            f"[{bg_in}]scale={out_w}:{out_h}:force_original_aspect_ratio=increase:flags=bilinear,"
            f"crop={out_w}:{out_h},boxblur=25:5,setsar=1[{bg_out}]"
        )
        lines.append(
            f"[{fg_in}]crop=w={cw}:h={ch}:x={x1}:y={y1},"
            f"scale={out_w}:{out_h}:force_original_aspect_ratio=decrease:flags=lanczos,setsar=1[{fg_out}]"
        )
        lines.append(f"[{bg_out}][{fg_out}]overlay=(W-w)/2:(H-h)/2,setsar=1[{out_label}]")
        return lines

    main_pane = shot.panes.get("main") or PaneSpec(crop_box=[0, 0, src_w, src_h])
    lines.append(_build_pane_filter(in_label, out_label, main_pane, out_w, out_h, src_w, src_h))
    return lines


def validate_clip_relative_shots(shots: list[ShotSpec], clip_duration: float) -> list[ShotSpec]:
    """Validate shots are strictly monotonic, contiguous, non-overlapping, and <= clip_duration."""
    if not shots:
        raise ValueError("Manifest contains no shots to render")
    for i, s in enumerate(shots):
        if s.end <= s.start:
            raise ValueError(f"Invalid shot {s.shot_id}: [{s.start}, {s.end}]")
        if s.end > clip_duration + 0.15:
            if i == len(shots) - 1:
                s.end = round(clip_duration, 3)
            else:
                raise ValueError(
                    f"Shot {s.shot_id} end ({s.end}) exceeds source_clip duration ({clip_duration})"
                )
        if i > 0:
            prev = shots[i - 1]
            if s.start < prev.end - 0.02:
                raise ValueError(
                    f"Overlapping shots before render: {prev.shot_id} ({prev.end}) -> {s.shot_id} ({s.start})"
                )
            if abs(s.start - prev.end) > 0.05:
                raise ValueError(
                    f"Non-contiguous shots before render: {prev.shot_id} ({prev.end}) -> {s.shot_id} ({s.start})"
                )
    return shots


def _merge_intervals(intervals: Sequence[Sequence[float]], tol: float = 0.08) -> list[list[float]]:
    cleaned = sorted(
        [
            [round(max(0.0, float(iv[0])), 3), round(max(0.0, float(iv[1])), 3)]
            for iv in intervals
            if len(iv) >= 2 and float(iv[1]) > float(iv[0])
        ],
        key=lambda x: (x[0], x[1]),
    )
    if not cleaned:
        return []
    merged = [cleaned[0]]
    for s0, e0 in cleaned[1:]:
        if s0 <= merged[-1][1] + tol:
            merged[-1][1] = round(max(merged[-1][1], e0), 3)
        else:
            merged.append([s0, e0])
    return merged


def _intervals_cover_beats(
    covered_intervals: Sequence[Sequence[float]],
    beats: Sequence[DepthHeroBeat],
    slack: float = 0.12,
) -> bool:
    merged = _merge_intervals(covered_intervals)
    if not merged:
        return False
    for b in beats:
        if b.promote_to_front:
            continue
        ok = any((iv[0] - slack) <= b.start_sec and b.end_sec <= (iv[1] + slack) for iv in merged)
        if not ok:
            return False
    return True


def _uncovered_beats_and_intervals(
    covered_intervals: Sequence[Sequence[float]],
    beats: Sequence[DepthHeroBeat],
    slack: float = 0.12,
) -> tuple[list[DepthHeroBeat], list[list[float]]]:
    merged = _merge_intervals(covered_intervals)
    missing: list[DepthHeroBeat] = []
    for b in beats:
        if b.promote_to_front:
            continue
        ok = any((iv[0] - slack) <= b.start_sec and b.end_sec <= (iv[1] + slack) for iv in merged)
        if not ok:
            missing.append(b)
    return missing, _merge_intervals([[b.start_sec, b.end_sec] for b in missing])


def _resolve_effective_depth_beats(manifest: ClipManifest, total_dur: float) -> list[DepthHeroBeat]:
    """Clamp existing hero beats (or text_layout depth_beats) to clip duration or synthesize fallback."""
    sync_manifest_from_text_layout(manifest)
    beats: list[DepthHeroBeat] = []
    src_beats = list(manifest.depth_hero_beats or [])
    if not src_beats and manifest.captions.template_plan and manifest.captions.template_plan.depth_beats:
        src_beats = [
            DepthHeroBeat(
                text=b.text,
                start_sec=b.start_sec,
                end_sec=b.end_sec,
                emphasis=b.emphasis,
                template_id=b.template_id,
                variant=b.variant,
            )
            for b in manifest.captions.template_plan.depth_beats
        ]
    for beat in src_beats:
        s = max(0.0, min(total_dur, float(beat.start_sec)))
        e = max(0.0, min(total_dur, float(beat.end_sec)))
        if e - s < 0.15 or not (beat.text or "").strip():
            continue
        beats.append(
            DepthHeroBeat(
                text=beat.text.strip(),
                start_sec=round(s, 3),
                end_sec=round(e, 3),
                emphasis=beat.emphasis,
                template_id=beat.template_id,
                variant=beat.variant,
                y_pos=beat.y_pos,
                promote_to_front=beat.promote_to_front,
            )
        )
    if beats:
        return beats

    fallback_raw = (manifest.on_screen_hook or manifest.hook_title or "").strip()
    if not fallback_raw:
        emph = [w.word for w in manifest.captions.words if w.emphasis]
        fallback_raw = " ".join(emph[:2]) if emph else " ".join(w.word for w in manifest.captions.words[:2])
    tokens = fallback_raw.split()
    hero_txt = " ".join(tokens[:2]).strip()
    if not hero_txt:
        return []
    return [
        DepthHeroBeat(
            text=hero_txt,
            start_sec=0.0,
            end_sec=round(min(3.5, max(0.5, total_dur)), 3),
            emphasis="hook",
        )
    ]


def _read_video_frames_bgr(video_path: Path) -> list[np.ndarray]:
    """Decode all frames from a short reframed clip sequentially for matte inference."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open reframed video for matting: {video_path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames.append(frame)
    finally:
        cap.release()
    return frames


def _encode_matte_temp_mp4(
    mattes_uint8: Sequence[np.ndarray],
    matte_path: Path,
    fps: float,
    out_w: int,
    out_h: int,
    threads: int,
) -> None:
    """Pipe 8-bit full-range matte frames into matte_temp.mp4 without -shortest."""
    if not mattes_uint8:
        raise ValueError("Cannot encode empty matte sequence")

    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{fps:.3f}",
        "-i",
        "-",
        "-threads",
        str(max(1, threads)),
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "14",
        "-bf",
        "0",
        "-pix_fmt",
        "yuv420p",
        "-color_range",
        "pc",
        "-an",
        str(matte_path),
    ]
    payload = b"".join(np.ascontiguousarray(m, dtype=np.uint8).tobytes() for m in mattes_uint8)
    proc = subprocess.run(cmd, input=payload, capture_output=True, timeout=300)
    if proc.returncode != 0 or not matte_path.exists():
        err = proc.stderr.decode("utf-8", errors="replace").strip() if proc.stderr else "unknown error"
        raise RuntimeError(f"matte_temp.mp4 encode failed: {err}")


def _build_overlay_enable_expr(beats: Sequence[DepthHeroBeat]) -> str:
    """Build FFmpeg between(t,s,e) enable expression strictly for active depth hero intervals."""
    parts = [
        f"between(t,{max(0.0, b.start_sec):.3f},{max(b.start_sec + 0.05, b.end_sec):.3f})"
        for b in beats
        if not b.promote_to_front
    ]
    return "+".join(parts) if parts else "0"


def _encode_stacked_depth_proxy(
    reframed_path: Path,
    matte_path: Path,
    proxy_path: Path,
    out_fps: float,
    threads: int,
) -> bool:
    """Build compact 360x1280 H.264 stacked-alpha preview proxy (RGB top 640px, full-range matte bottom 640px)."""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(reframed_path),
        "-i",
        str(matte_path),
        "-filter_complex",
        "[0:v]scale=360:640,setsar=1,format=yuv420p[v_rgb];"
        "[1:v]scale=360:640:in_range=full:out_range=full,setsar=1,format=gray,format=yuv420p[v_m];"
        "[v_rgb][v_m]vstack=inputs=2[v_stacked]",
        "-map",
        "[v_stacked]",
        "-map",
        "0:a?",
        "-t",
        f"{SAFE_RENDER_CEILING_SEC:.1f}",
        "-r",
        f"{out_fps:.3f}",
        "-threads",
        str(max(1, threads)),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "24",
        "-pix_fmt",
        "yuv420p",
        "-color_range",
        "pc",
        "-bf",
        "0",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        str(proxy_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0 or not proxy_path.exists():
        logger.warning("stacked_depth_proxy encode failed (%s)", proc.stderr.strip())
        proxy_path.unlink(missing_ok=True)
        return False
    return True


def _encoder_candidates_for_hw(hw: HardwareProfile, profile: Any) -> list[tuple[str, list[str]]]:
    if hw.video_encoder == "h264_nvenc":
        return [
            ("h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-pix_fmt", "yuv420p"]),
            ("libx264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]),
        ]
    candidates: list[tuple[str, list[str]]] = [(profile.encoder.codec, profile.encoder.args)]
    if profile.encoder.codec != "libx264":
        candidates.append(
            ("libx264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"])
        )
    return candidates


def _try_depth_composited_render(
    *,
    manifest: ClipManifest,
    source_clip_path: Path,
    output_mp4_path: Path,
    settings: Settings,
    hw: HardwareProfile,
    profile: Any,
    resolved_threads: int,
    base_fg_lines: list[str],
    v_pre_ass: str,
    a_pre_loud: str,
    loudnorm_filter: str,
    remapped_words: list[CaptionWord],
    is_wm: bool,
    shots: list[ShotSpec],
    total_dur: float,
    generate_thumbnails: bool,
    thumbs_raw_dir: Path,
    matting_backend: MattingBackend | None,
) -> tuple[bool, str | None]:
    """Attempt depth hero matting + single-pass split=3/alphamerge FFmpeg composite.

    Returns (True, codec_name) on success, or (False, None) to gracefully fall back to standard render.
    """
    clip_dir = output_mp4_path.parent
    beats = _resolve_effective_depth_beats(manifest, total_dur)
    if not beats:
        return False, None

    effective_depth_mode = (
        "full_clip"
        if getattr(manifest, "depth_render_mode", "hero_only") == "full_behind"
        else manifest.depth_mode
    )
    backend = matting_backend or get_matting_backend(
        hw=hw,
        settings=settings,
        depth_mode=effective_depth_mode,
    )
    if matting_backend is None and not backend.is_available():
        logger.warning(
            "Matting backend %s weights unavailable for clip %s; falling back to foreground captions",
            backend.backend_name,
            manifest.clip_id,
        )
        manifest.metadata.matting_backend = "fallback_foreground"
        manifest.depth_applied = False
        manifest.depth_fallback_reason = "weights_unavailable"
        return False, None

    clean_reframed_path = clip_dir / "clean_reframed.mp4"
    reframed_script = clip_dir / "reframed_filter.txt"
    reframed_fc = list(base_fg_lines) + [f"[{a_pre_loud}]{loudnorm_filter}[aclean]"]
    reframed_script.write_text(";\n".join(reframed_fc), encoding="utf-8")
    out_w = manifest.output_video.width
    out_h = manifest.output_video.height
    out_fps = manifest.output_video.fps

    prep_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source_clip_path),
        "-filter_complex_script",
        str(reframed_script),
        "-map",
        f"[{v_pre_ass}]",
        "-map",
        "[aclean]",
        "-t",
        f"{SAFE_RENDER_CEILING_SEC:.1f}",
        "-r",
        f"{out_fps:.3f}",
        "-threads",
        str(resolved_threads),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "48000",
        "-movflags",
        "+faststart",
        str(clean_reframed_path),
    ]
    prep_proc = subprocess.run(prep_cmd, capture_output=True, text=True, timeout=300)
    if prep_proc.returncode != 0 or not clean_reframed_path.exists():
        logger.warning(
            "Clean reframed pre-pass failed for depth clip %s (%s); falling back to foreground captions",
            manifest.clip_id,
            prep_proc.stderr.strip(),
        )
        manifest.metadata.matting_backend = "fallback_foreground"
        return False, None

    try:
        frames_bgr = _read_video_frames_bgr(clean_reframed_path)
        if not frames_bgr:
            raise RuntimeError("Decoded 0 frames from clean_reframed.mp4")

        mat_res = run_selective_matting(
            frames_bgr=frames_bgr,
            fps=out_fps,
            depth_hero_beats=beats,
            backend=backend,
            depth_mode=effective_depth_mode,
            hw=hw,
        )
        if not mat_res.succeeded:
            raise RuntimeError(mat_res.reason or "Matting inference did not succeed")

        eff_choke = settings.matte_choke_px if manifest.matte_choke_px is None else int(manifest.matte_choke_px)
        eff_feather = settings.matte_feather_px if manifest.matte_feather_px is None else float(manifest.matte_feather_px)
        stab = stabilize_matte_sequence(
            frames_bgr=frames_bgr,
            raw_alphas=mat_res.alphas,
            fps=out_fps,
            beats=beats,
            shots=shots,
            matte_choke_px=eff_choke,
            matte_feather_px=eff_feather,
        )
        manifest.depth_hero_beats = stab.adjusted_beats
        active_depth_beats = [b for b in stab.adjusted_beats if not b.promote_to_front]
        if not active_depth_beats:
            logger.info(
                "All depth hero beats promoted to foreground for clip %s; using foreground compositor",
                manifest.clip_id,
            )
            manifest.metadata.matting_backend = "fallback_foreground"
            manifest.depth_applied = False
            manifest.depth_fallback_reason = "all_beats_promoted"
            return False, None

        matte_path = clip_dir / "depth_matte.mp4"
        _encode_matte_temp_mp4(
            stab.mattes_uint8,
            matte_path=matte_path,
            fps=out_fps,
            out_w=out_w,
            out_h=out_h,
            threads=resolved_threads,
        )
        manifest.depth_matte_intervals = (
            [[0.0, round(total_dur, 3)]]
            if effective_depth_mode == "full_clip"
            else _merge_intervals([[b.start_sec, b.end_sec] for b in active_depth_beats])
        )

        depth_ass_path = clip_dir / "depth_hero.ass"
        fg_ass_path = clip_dir / "foreground_captions.ass"
        generate_depth_hero_ass(manifest, depth_ass_path, beats=active_depth_beats)
        generate_ass_subtitles(
            manifest,
            fg_ass_path,
            remapped_words=remapped_words,
            watermark=is_wm,
            fonts_dir=settings.assets_fonts_dir,
            include_depth_hero=False,
            promoted_beats=stab.adjusted_beats,
        )

        esc_depth_ass = _escape_ffmpeg_filter_path(depth_ass_path)
        esc_fg_ass = _escape_ffmpeg_filter_path(fg_ass_path)
        esc_fonts = _escape_ffmpeg_filter_path(settings.assets_fonts_dir)
        enable_expr = _build_overlay_enable_expr(active_depth_beats)

        comp_lines: list[str] = [
            "[0:v]split=3[v_thumb][v_bg][v_fg_src]",
            "[v_thumb]fps=1,format=yuvj420p[v_thumb_out]" if generate_thumbnails else "[v_thumb]nullsink",
            f"[v_bg]ass={esc_depth_ass}:fontsdir={esc_fonts}:shaping=complex[v_bg_text]",
            "[v_fg_src]format=yuva420p[v_fg_fmt]",
            f"[1:v]scale={out_w}:{out_h},format=gray[v_matte]",
            "[v_fg_fmt][v_matte]alphamerge[v_fg_cutout]",
            f"[v_bg_text][v_fg_cutout]overlay=format=auto:enable='{enable_expr}'[v_depth]",
            f"[v_depth]ass={esc_fg_ass}:fontsdir={esc_fonts}:shaping=complex,format=yuv420p[vfinal]",
        ]
        filter_script_path = clip_dir / "filter_complex.txt"
        filter_script_path.write_text(";\n".join(comp_lines), encoding="utf-8")

        if generate_thumbnails:
            if thumbs_raw_dir.exists():
                for stale in thumbs_raw_dir.glob("*.jpg"):
                    stale.unlink(missing_ok=True)
            thumbs_raw_dir.mkdir(parents=True, exist_ok=True)

        last_err = ""
        for codec_name, codec_args in _encoder_candidates_for_hw(hw, profile):
            pix_fmt_args = [] if "-pix_fmt" in codec_args else ["-pix_fmt", "yuv420p"]
            cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(clean_reframed_path),
                "-i",
                str(matte_path),
                "-filter_complex_script",
                str(filter_script_path),
                "-map",
                "[vfinal]",
                "-map",
                "0:a?",
                "-t",
                f"{SAFE_RENDER_CEILING_SEC:.1f}",
                "-r",
                f"{out_fps:.3f}",
                "-threads",
                str(resolved_threads),
                *codec_args,
                *pix_fmt_args,
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                str(output_mp4_path),
            ]
            if generate_thumbnails:
                cmd.extend(
                    [
                        "-map",
                        "[v_thumb_out]",
                        "-an",
                        "-t",
                        f"{SAFE_RENDER_CEILING_SEC:.1f}",
                        "-q:v",
                        "4",
                        "-f",
                        "image2",
                        str(thumbs_raw_dir / "frame_%04d.jpg"),
                    ]
                )
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if proc.returncode == 0 and output_mp4_path.exists():
                out_probe = probe_media(output_mp4_path)
                if out_probe.duration > HARD_MAX_CLIP_DURATION_SEC:
                    raise RuntimeError(
                        f"Rendered MP4 duration {out_probe.duration:.2f}s exceeded {HARD_MAX_CLIP_DURATION_SEC:.1f}s limit"
                    )
                manifest.metadata.matting_backend = backend.backend_name
                manifest.metadata.encoder = codec_name
                manifest.depth_applied = True
                manifest.depth_fallback_reason = ""
                proxy_path = clip_dir / "stacked_depth_proxy.mp4"
                _encode_stacked_depth_proxy(
                    reframed_path=clean_reframed_path,
                    matte_path=matte_path,
                    proxy_path=proxy_path,
                    out_fps=out_fps,
                    threads=resolved_threads,
                )
                return True, codec_name
            last_err = proc.stderr.strip()
            logger.warning("Depth composite FFmpeg failed with %s (%s); trying fallback", codec_name, last_err)

        raise RuntimeError(f"Depth FFmpeg compositor failed: {last_err}")
    except Exception as exc:
        logger.warning(
            "Depth compositing degraded gracefully to foreground captions for %s: %s",
            manifest.clip_id,
            exc,
        )
        manifest.metadata.matting_backend = "fallback_foreground"
        manifest.depth_applied = False
        if not manifest.depth_fallback_reason:
            manifest.depth_fallback_reason = "matting_fallback"
        return False, None


def render_clip_from_manifest(
    manifest: ClipManifest,
    source_clip_path: Path,
    output_mp4_path: Path,
    settings: Settings | None = None,
    generate_thumbnails: bool = True,
    tracks_by_shot: dict[str, list[Any]] | None = None,
    energy_100ms: Sequence[float] | None = None,
    watermark: bool | None = None,
    ffmpeg_threads: int | None = None,
    matting_backend: MattingBackend | None = None,
) -> Path:
    """Single-pass FFmpeg compositor on source_clip.mp4 + karaoke burn-in + two-pass loudnorm + clean thumbnail tap."""
    settings = settings or get_settings()
    hw = detect_hardware_profile(settings)
    profile = get_compute_profile(settings.compute_mode)
    resolved_threads = max(1, int(ffmpeg_threads if ffmpeg_threads is not None else hw.ffmpeg_threads_per_worker))
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)

    clip_probe = probe_media(source_clip_path)
    clip_dur = max(0.5, clip_probe.duration)
    src_w = manifest.source_video.width
    src_h = manifest.source_video.height
    out_w = manifest.output_video.width
    out_h = manifest.output_video.height
    fps = manifest.source_video.fps

    shots = manifest.shots or [
        ShotSpec(
            shot_id="s1",
            start=0.0,
            end=round(clip_dur, 3),
            layout="TRACK",
            panes={"main": PaneSpec(crop_box=[0, 0, src_w, src_h])},
            caption_y=1150,
        )
    ]
    if manifest.shots and max(s.end for s in manifest.shots) > SAFE_RENDER_CEILING_SEC + 0.01:
        raise ValueError(
            f"Clip {manifest.clip_id} duration {max(s.end for s in manifest.shots):.2f}s exceeds {SAFE_RENDER_CEILING_SEC:.1f}s safe ceiling"
        )
    shots = validate_clip_relative_shots(shots, clip_dur)
    total_dur = max(s.end for s in shots)
    if total_dur > SAFE_RENDER_CEILING_SEC + 0.01:
        raise ValueError(
            f"Clip {manifest.clip_id} duration {total_dur:.2f}s exceeds {SAFE_RENDER_CEILING_SEC:.1f}s safe ceiling"
        )

    # Optional silence trimming
    keep_intervals: list[tuple[float, float]] = [(0.0, total_dur)]
    remapped_words = manifest.captions.words
    if manifest.audio.silence_trim_ms > 0:
        keep_intervals = _detect_nonsilent_intervals(
            source_clip_path,
            manifest.audio.silence_trim_ms,
            total_dur,
            fps,
        )
        if len(keep_intervals) > 1 or keep_intervals[0] != (0.0, total_dur):
            remapped_words = _remap_words_for_silence_trim(manifest.captions.words, keep_intervals)

    is_wm = manifest.watermark if watermark is None else bool(watermark)
    manifest.watermark = is_wm

    # Pass 1: Loudness measurement
    loud_stats = _measure_loudnorm(
        source_clip_path,
        manifest.audio.target_lufs,
        keep_intervals=keep_intervals if len(keep_intervals) > 1 else None,
    )
    if loud_stats:
        loudnorm_filter = (
            f"loudnorm=I={manifest.audio.target_lufs}:TP=-1.0:LRA=11:"
            f"measured_I={loud_stats['input_i']}:measured_TP={loud_stats['input_tp']}:"
            f"measured_LRA={loud_stats['input_lra']}:measured_thresh={loud_stats['input_thresh']}:"
            f"offset={loud_stats['target_offset']}:linear=true"
        )
    else:
        loudnorm_filter = f"loudnorm=I={manifest.audio.target_lufs}:TP=-1.0:LRA=11"

    # Build single-pass video & audio filtergraph per shot with setpts/asetpts=PTS-STARTPTS
    fg_lines: list[str] = []
    n_shots = len(shots)
    if n_shots == 1:
        s0 = shots[0]
        fg_lines.append(f"[0:v]trim=start={s0.start:.3f}:end={s0.end:.3f},setpts=PTS-STARTPTS[sv0]")
        fg_lines.append(f"[0:a]atrim=start={s0.start:.3f}:end={s0.end:.3f},asetpts=PTS-STARTPTS[sa0]")
    else:
        v_split_labels = "".join(f"[sraw{i}]" for i in range(n_shots))
        a_split_labels = "".join(f"[araw{i}]" for i in range(n_shots))
        fg_lines.append(f"[0:v]split={n_shots}{v_split_labels}")
        fg_lines.append(f"[0:a]asplit={n_shots}{a_split_labels}")
        for i, shot in enumerate(shots):
            fg_lines.append(
                f"[sraw{i}]trim=start={shot.start:.3f}:end={shot.end:.3f},setpts=PTS-STARTPTS[sv{i}]"
            )
            fg_lines.append(
                f"[araw{i}]atrim=start={shot.start:.3f}:end={shot.end:.3f},asetpts=PTS-STARTPTS[sa{i}]"
            )

    shot_outs: list[str] = []
    ashot_outs: list[str] = []
    for i, shot in enumerate(shots):
        out_lbl = f"vshot{i}"
        fg_lines.extend(_build_shot_filter_graph(shot, f"sv{i}", out_lbl, src_w, src_h, out_w, out_h))
        shot_outs.append(f"[{out_lbl}]")
        ashot_outs.append(f"[sa{i}]")

    if n_shots == 1:
        v_concat_label = "vshot0"
        a_concat_label = "sa0"
    else:
        fg_lines.append(f"{''.join(shot_outs)}concat=n={n_shots}:v=1:a=0[vconcat]")
        fg_lines.append(f"{''.join(ashot_outs)}concat=n={n_shots}:v=0:a=1[aconcat]")
        v_concat_label = "vconcat"
        a_concat_label = "aconcat"

    if len(keep_intervals) > 1 or (
        len(keep_intervals) == 1 and (keep_intervals[0][0] > 0.05 or keep_intervals[0][1] < total_dur - 0.05)
    ):
        v_parts = []
        a_parts = []
        v_split = "".join(f"[vk{i}]" for i in range(len(keep_intervals)))
        a_split = "".join(f"[ak{i}]" for i in range(len(keep_intervals)))
        fg_lines.append(f"[{v_concat_label}]split={len(keep_intervals)}{v_split}")
        fg_lines.append(f"[{a_concat_label}]asplit={len(keep_intervals)}{a_split}")
        for i, (k0, k1) in enumerate(keep_intervals):
            fg_lines.append(f"[vk{i}]trim=start={k0:.4f}:end={k1:.4f},setpts=PTS-STARTPTS[vkc{i}]")
            fg_lines.append(f"[ak{i}]atrim=start={k0:.4f}:end={k1:.4f},asetpts=PTS-STARTPTS[akc{i}]")
            v_parts.append(f"[vkc{i}]")
            a_parts.append(f"[akc{i}]")
        fg_lines.append(f"{''.join(v_parts)}concat=n={len(keep_intervals)}:v=1:a=0[vtrimmed]")
        fg_lines.append(f"{''.join(a_parts)}concat=n={len(keep_intervals)}:v=0:a=1[atrimmed]")
        v_pre_ass = "vtrimmed"
        a_pre_loud = "atrimmed"
    else:
        v_pre_ass = v_concat_label
        a_pre_loud = a_concat_label

    thumbs_raw_dir = output_mp4_path.parent / "thumbs_raw"
    resolved_tid = manifest.captions.template_id or manifest.captions.preset
    if resolved_tid == "auto" and manifest.captions.template_plan is not None:
        resolved_tid = manifest.captions.template_plan.body_template_id
    template_spec = get_template(resolved_tid)
    plan = getattr(manifest.captions, "template_plan", None)
    plan_has_depth = bool(
        plan is not None
        and (
            plan.depth_beats
            or any(get_template(s.template_id).style.has_depth_hero for s in plan.foreground_segments)
        )
    )
    wants_depth_composite = bool(
        (template_spec.style.has_depth_hero or plan_has_depth)
        and manifest.has_headroom_portrait
        and getattr(manifest, "depth_render_mode", "hero_only") != "front_only"
    )
    if wants_depth_composite:
        depth_ok, _ = _try_depth_composited_render(
            manifest=manifest,
            source_clip_path=source_clip_path,
            output_mp4_path=output_mp4_path,
            settings=settings,
            hw=hw,
            profile=profile,
            resolved_threads=resolved_threads,
            base_fg_lines=list(fg_lines),
            v_pre_ass=v_pre_ass,
            a_pre_loud=a_pre_loud,
            loudnorm_filter=loudnorm_filter,
            remapped_words=remapped_words,
            is_wm=is_wm,
            shots=shots,
            total_dur=total_dur,
            generate_thumbnails=generate_thumbnails,
            thumbs_raw_dir=thumbs_raw_dir,
            matting_backend=matting_backend,
        )
        if depth_ok:
            if generate_thumbnails:
                thumb_text = (manifest.thumbnail.thumbnail_text or manifest.hook_title or "").strip()
                manifest.thumbnail = generate_thumbnails_from_raw(
                    clip_dir=output_mp4_path.parent,
                    thumbs_raw_dir=thumbs_raw_dir,
                    thumbnail_text=thumb_text,
                    show_text_overlay=manifest.thumbnail.show_text_overlay,
                    fps=fps,
                    shots=shots,
                    tracks_by_shot=tracks_by_shot,
                    energy_100ms=energy_100ms,
                    src_w=src_w,
                    src_h=src_h,
                    fonts_dir=settings.assets_fonts_dir,
                    sample_fps=1.0,
                )
            return output_mp4_path
    else:
        manifest.metadata.matting_backend = "none"
        manifest.depth_applied = False
        if template_spec.style.has_depth_hero or plan_has_depth:
            manifest.depth_fallback_reason = (
                "front_only_mode"
                if getattr(manifest, "depth_render_mode", "hero_only") == "front_only"
                else "non_portrait_layout"
            )

    # Standard single-pass foreground render (or graceful depth fallback)
    ass_path = output_mp4_path.parent / "clip.ass"
    generate_ass_subtitles(
        manifest,
        ass_path,
        remapped_words=remapped_words,
        watermark=is_wm,
        fonts_dir=settings.assets_fonts_dir,
        include_depth_hero=True,
        promoted_beats=manifest.depth_hero_beats,
    )

    has_banner = (
        (manifest.show_hook_banner and bool((manifest.on_screen_hook or "").strip()))
        or (manifest.hook_title_enabled and bool((manifest.hook_title or "").strip()))
    )
    need_ass = bool(manifest.captions.enabled or has_banner or is_wm)

    clean_reframed_path = output_mp4_path.parent / "clean_reframed.mp4"
    emit_clean_in_pass = not clean_reframed_path.exists()

    if generate_thumbnails and emit_clean_in_pass:
        if thumbs_raw_dir.exists():
            for stale in thumbs_raw_dir.glob("*.jpg"):
                stale.unlink(missing_ok=True)
        thumbs_raw_dir.mkdir(parents=True, exist_ok=True)
        fg_lines.append(f"[{v_pre_ass}]split=3[v_burn][v_thumb][v_clean]")
        fg_lines.append("[v_thumb]fps=1,format=yuvj420p[v_thumb_out]")
        fg_lines.append("[v_clean]format=yuv420p[v_clean_out]")
        v_burn_src = "v_burn"
    elif generate_thumbnails:
        if thumbs_raw_dir.exists():
            for stale in thumbs_raw_dir.glob("*.jpg"):
                stale.unlink(missing_ok=True)
        thumbs_raw_dir.mkdir(parents=True, exist_ok=True)
        fg_lines.append(f"[{v_pre_ass}]split=2[v_burn][v_thumb]")
        fg_lines.append("[v_thumb]fps=1,format=yuvj420p[v_thumb_out]")
        v_burn_src = "v_burn"
    elif emit_clean_in_pass:
        fg_lines.append(f"[{v_pre_ass}]split=2[v_burn][v_clean]")
        fg_lines.append("[v_clean]format=yuv420p[v_clean_out]")
        v_burn_src = "v_burn"
    else:
        v_burn_src = v_pre_ass

    if need_ass:
        esc_ass = _escape_ffmpeg_filter_path(ass_path)
        esc_fonts = _escape_ffmpeg_filter_path(settings.assets_fonts_dir)
        fg_lines.append(
            f"[{v_burn_src}]ass={esc_ass}:fontsdir={esc_fonts}:shaping=complex,format=yuv420p[vfinal]"
        )
    else:
        fg_lines.append(f"[{v_burn_src}]format=yuv420p[vfinal]")

    if emit_clean_in_pass:
        fg_lines.append(f"[{a_pre_loud}]{loudnorm_filter},asplit=2[afinal][aclean]")
    else:
        fg_lines.append(f"[{a_pre_loud}]{loudnorm_filter}[afinal]")

    filter_complex = ";\n".join(fg_lines)
    filter_script_path = output_mp4_path.parent / "filter_complex.txt"
    filter_script_path.write_text(filter_complex, encoding="utf-8")

    encoder_candidates = _encoder_candidates_for_hw(hw, profile)

    last_err = ""
    for codec_name, codec_args in encoder_candidates:
        pix_fmt_args = [] if "-pix_fmt" in codec_args else ["-pix_fmt", "yuv420p"]
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source_clip_path),
            "-filter_complex_script",
            str(filter_script_path),
            "-map",
            "[vfinal]",
            "-map",
            "[afinal]",
            "-t",
            f"{SAFE_RENDER_CEILING_SEC:.1f}",
            "-r",
            f"{manifest.output_video.fps:.3f}",
            "-threads",
            str(resolved_threads),
            *codec_args,
            *pix_fmt_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            str(output_mp4_path),
        ]
        if emit_clean_in_pass:
            cmd.extend(
                [
                    "-map",
                    "[v_clean_out]",
                    "-map",
                    "[aclean]",
                    "-t",
                    f"{SAFE_RENDER_CEILING_SEC:.1f}",
                    "-r",
                    f"{manifest.output_video.fps:.3f}",
                    "-threads",
                    str(resolved_threads),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "18",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-ar",
                    "48000",
                    "-movflags",
                    "+faststart",
                    str(clean_reframed_path),
                ]
            )
        if generate_thumbnails:
            cmd.extend(
                [
                    "-map",
                    "[v_thumb_out]",
                    "-an",
                    "-t",
                    f"{SAFE_RENDER_CEILING_SEC:.1f}",
                    "-q:v",
                    "4",
                    "-f",
                    "image2",
                    str(thumbs_raw_dir / "frame_%04d.jpg"),
                ]
            )
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if proc.returncode == 0 and output_mp4_path.exists():
            out_probe = probe_media(output_mp4_path)
            if out_probe.duration > HARD_MAX_CLIP_DURATION_SEC:
                raise RuntimeError(
                    f"Rendered MP4 duration {out_probe.duration:.2f}s exceeded {HARD_MAX_CLIP_DURATION_SEC:.1f}s limit"
                )
            manifest.metadata.encoder = codec_name
            if generate_thumbnails:
                thumb_text = (manifest.thumbnail.thumbnail_text or manifest.hook_title or "").strip()
                manifest.thumbnail = generate_thumbnails_from_raw(
                    clip_dir=output_mp4_path.parent,
                    thumbs_raw_dir=thumbs_raw_dir,
                    thumbnail_text=thumb_text,
                    show_text_overlay=manifest.thumbnail.show_text_overlay,
                    fps=fps,
                    shots=shots,
                    tracks_by_shot=tracks_by_shot,
                    energy_100ms=energy_100ms,
                    src_w=src_w,
                    src_h=src_h,
                    fonts_dir=settings.assets_fonts_dir,
                    sample_fps=1.0,
                )
            return output_mp4_path
        last_err = proc.stderr.strip()
        if output_mp4_path.exists() and output_mp4_path.stat().st_size == 0:
            output_mp4_path.unlink(missing_ok=True)
        logger.warning("FFmpeg render failed with %s (%s); trying fallback if available", codec_name, last_err)

    if output_mp4_path.exists() and output_mp4_path.stat().st_size == 0:
        output_mp4_path.unlink(missing_ok=True)
    raise RuntimeError(f"FFmpeg render failed for {manifest.clip_id}: {last_err}")


def bake_clip_from_clean_plate(
    manifest: ClipManifest,
    clip_dir: Path,
    settings: Settings | None = None,
    matting_backend: MattingBackend | None = None,
    ffmpeg_threads: int | None = None,
) -> tuple[Path, bool, list[list[float]]]:
    """Deferred HD Bake on retained clean_reframed.mp4 (and depth_matte.mp4 when covered).

    Returns (rendered_mp4_path, used_fast_bake, rematted_intervals).
    """
    settings = settings or get_settings()
    hw = detect_hardware_profile(settings)
    profile = get_compute_profile(settings.compute_mode)
    resolved_threads = max(1, int(ffmpeg_threads if ffmpeg_threads is not None else hw.ffmpeg_threads_per_worker))

    sync_manifest_from_text_layout(manifest)
    clean_path = clip_dir / "clean_reframed.mp4"
    output_mp4_path = clip_dir / "rendered.mp4"
    source_clip_path = clip_dir / "source_clip.mp4"

    if not clean_path.exists():
        if not source_clip_path.exists():
            raise FileNotFoundError(f"Neither clean_reframed.mp4 nor source_clip.mp4 exists in {clip_dir}")
        render_clip_from_manifest(
            manifest=manifest,
            source_clip_path=source_clip_path,
            output_mp4_path=output_mp4_path,
            settings=settings,
            generate_thumbnails=False,
            watermark=manifest.watermark,
            ffmpeg_threads=resolved_threads,
            matting_backend=matting_backend,
        )
        return output_mp4_path, False, []

    clean_probe = probe_media(clean_path)
    clip_dur = min(SAFE_RENDER_CEILING_SEC, max(0.5, clean_probe.duration))
    out_w = manifest.output_video.width
    out_h = manifest.output_video.height
    out_fps = manifest.output_video.fps or clean_probe.fps or 30.0
    is_wm = bool(manifest.watermark)

    resolved_tid = manifest.captions.template_id or manifest.captions.preset
    if resolved_tid == "auto" and manifest.captions.template_plan is not None:
        resolved_tid = manifest.captions.template_plan.body_template_id
    tpl_spec = get_template(resolved_tid)
    plan = getattr(manifest.captions, "template_plan", None)
    plan_has_depth = bool(
        plan is not None
        and (
            plan.depth_beats
            or any(get_template(s.template_id).style.has_depth_hero for s in plan.foreground_segments)
        )
    )
    active_behind = [
        b
        for b in (manifest.depth_hero_beats or [])
        if not b.promote_to_front and (b.end_sec - b.start_sec) >= 0.15
    ]
    wants_depth = bool(
        active_behind
        and (tpl_spec.style.has_depth_hero or plan_has_depth or bool(manifest.text_layout and manifest.text_layout.depth_beats))
        and manifest.has_headroom_portrait
        and getattr(manifest, "depth_render_mode", "hero_only") != "front_only"
    )

    rematted_intervals: list[list[float]] = []
    matte_path = clip_dir / "depth_matte.mp4"

    if wants_depth:
        missing_beats, uncovered_ivs = _uncovered_beats_and_intervals(
            manifest.depth_matte_intervals or [],
            active_behind,
        )
        need_matting = bool(missing_beats) or not matte_path.exists()
        if not need_matting:
            # Zero Re-Matting Fast Path!
            depth_ass_path = clip_dir / "depth_hero.ass"
            fg_ass_path = clip_dir / "foreground_captions.ass"
            generate_depth_hero_ass(manifest, depth_ass_path, beats=active_behind)
            generate_ass_subtitles(
                manifest,
                fg_ass_path,
                watermark=is_wm,
                fonts_dir=settings.assets_fonts_dir,
                include_depth_hero=False,
                promoted_beats=manifest.depth_hero_beats,
            )
            esc_depth_ass = _escape_ffmpeg_filter_path(depth_ass_path)
            esc_fg_ass = _escape_ffmpeg_filter_path(fg_ass_path)
            esc_fonts = _escape_ffmpeg_filter_path(settings.assets_fonts_dir)
            enable_expr = _build_overlay_enable_expr(active_behind)
            comp_lines = [
                "[0:v]split=2[v_bg][v_fg_src]",
                f"[v_bg]ass={esc_depth_ass}:fontsdir={esc_fonts}:shaping=complex[v_bg_text]",
                "[v_fg_src]format=yuva420p[v_fg_fmt]",
                f"[1:v]scale={out_w}:{out_h},format=gray[v_matte]",
                "[v_fg_fmt][v_matte]alphamerge[v_fg_cutout]",
                f"[v_bg_text][v_fg_cutout]overlay=format=auto:enable='{enable_expr}'[v_depth]",
                f"[v_depth]ass={esc_fg_ass}:fontsdir={esc_fonts}:shaping=complex,format=yuv420p[vfinal]",
            ]
            fscript = clip_dir / "filter_complex_bake.txt"
            fscript.write_text(";\n".join(comp_lines), encoding="utf-8")
            for codec_name, codec_args in _encoder_candidates_for_hw(hw, profile):
                pix_fmt_args = [] if "-pix_fmt" in codec_args else ["-pix_fmt", "yuv420p"]
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(clean_path),
                    "-i",
                    str(matte_path),
                    "-filter_complex_script",
                    str(fscript),
                    "-map",
                    "[vfinal]",
                    "-map",
                    "0:a?",
                    "-t",
                    f"{SAFE_RENDER_CEILING_SEC:.1f}",
                    "-r",
                    f"{out_fps:.3f}",
                    "-threads",
                    str(resolved_threads),
                    *codec_args,
                    *pix_fmt_args,
                    "-c:a",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(output_mp4_path),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                if proc.returncode == 0 and output_mp4_path.exists():
                    manifest.metadata.encoder = codec_name
                    manifest.depth_applied = True
                    manifest.depth_fallback_reason = ""
                    return output_mp4_path, True, []

        # Incremental Re-Matting on clean_reframed.mp4 ONLY for uncovered intervals
        effective_depth_mode = (
            "full_clip"
            if getattr(manifest, "depth_render_mode", "hero_only") == "full_behind"
            else manifest.depth_mode
        )
        backend = matting_backend or get_matting_backend(hw=hw, settings=settings, depth_mode=effective_depth_mode)
        if matting_backend is not None or backend.is_available():
            try:
                frames_bgr = _read_video_frames_bgr(clean_path)
                beats_for_mat = active_behind if not matte_path.exists() else missing_beats
                mat_res = run_selective_matting(
                    frames_bgr=frames_bgr,
                    fps=out_fps,
                    depth_hero_beats=beats_for_mat,
                    backend=backend,
                    depth_mode=effective_depth_mode,
                    hw=hw,
                )
                if not mat_res.succeeded:
                    raise RuntimeError(mat_res.reason or "Incremental matting failed")
                eff_choke = settings.matte_choke_px if manifest.matte_choke_px is None else int(manifest.matte_choke_px)
                eff_feather = settings.matte_feather_px if manifest.matte_feather_px is None else float(manifest.matte_feather_px)
                shots = manifest.shots or [
                    ShotSpec(shot_id="s1", start=0.0, end=round(clip_dur, 3), layout="TRACK")
                ]
                stab = stabilize_matte_sequence(
                    frames_bgr=frames_bgr,
                    raw_alphas=mat_res.alphas,
                    fps=out_fps,
                    beats=beats_for_mat,
                    shots=shots,
                    matte_choke_px=eff_choke,
                    matte_feather_px=eff_feather,
                )
                # Merge existing depth_matte.mp4 frames where already matted if incremental
                merged_mattes = list(stab.mattes_uint8)
                if matte_path.exists() and missing_beats and len(missing_beats) < len(active_behind):
                    existing_cap = cv2.VideoCapture(str(matte_path))
                    if existing_cap.isOpened():
                        idx = 0
                        while idx < len(merged_mattes):
                            ok, ex_f = existing_cap.read()
                            if not ok or ex_f is None:
                                break
                            t_sec = idx / max(1.0, out_fps)
                            in_missing = any(b.start_sec - 0.05 <= t_sec <= b.end_sec + 0.05 for b in missing_beats)
                            if not in_missing:
                                gray_ex = cv2.cvtColor(ex_f, cv2.COLOR_BGR2GRAY)
                                if gray_ex.shape[:2] == merged_mattes[idx].shape[:2]:
                                    merged_mattes[idx] = gray_ex
                            idx += 1
                        existing_cap.release()

                _encode_matte_temp_mp4(
                    merged_mattes,
                    matte_path=matte_path,
                    fps=out_fps,
                    out_w=out_w,
                    out_h=out_h,
                    threads=resolved_threads,
                )
                rematted_intervals = uncovered_ivs if matte_path.exists() else _merge_intervals(
                    [[b.start_sec, b.end_sec] for b in active_behind]
                )
                manifest.depth_matte_intervals = _merge_intervals(
                    list(manifest.depth_matte_intervals or []) + rematted_intervals
                )
                _encode_stacked_depth_proxy(
                    reframed_path=clean_path,
                    matte_path=matte_path,
                    proxy_path=clip_dir / "stacked_depth_proxy.mp4",
                    out_fps=out_fps,
                    threads=resolved_threads,
                )
                depth_ass_path = clip_dir / "depth_hero.ass"
                fg_ass_path = clip_dir / "foreground_captions.ass"
                generate_depth_hero_ass(manifest, depth_ass_path, beats=active_behind)
                generate_ass_subtitles(
                    manifest,
                    fg_ass_path,
                    watermark=is_wm,
                    fonts_dir=settings.assets_fonts_dir,
                    include_depth_hero=False,
                    promoted_beats=manifest.depth_hero_beats,
                )
                esc_depth_ass = _escape_ffmpeg_filter_path(depth_ass_path)
                esc_fg_ass = _escape_ffmpeg_filter_path(fg_ass_path)
                esc_fonts = _escape_ffmpeg_filter_path(settings.assets_fonts_dir)
                enable_expr = _build_overlay_enable_expr(active_behind)
                comp_lines = [
                    "[0:v]split=2[v_bg][v_fg_src]",
                    f"[v_bg]ass={esc_depth_ass}:fontsdir={esc_fonts}:shaping=complex[v_bg_text]",
                    "[v_fg_src]format=yuva420p[v_fg_fmt]",
                    f"[1:v]scale={out_w}:{out_h},format=gray[v_matte]",
                    "[v_fg_fmt][v_matte]alphamerge[v_fg_cutout]",
                    f"[v_bg_text][v_fg_cutout]overlay=format=auto:enable='{enable_expr}'[v_depth]",
                    f"[v_depth]ass={esc_fg_ass}:fontsdir={esc_fonts}:shaping=complex,format=yuv420p[vfinal]",
                ]
                fscript = clip_dir / "filter_complex_bake.txt"
                fscript.write_text(";\n".join(comp_lines), encoding="utf-8")
                for codec_name, codec_args in _encoder_candidates_for_hw(hw, profile):
                    pix_fmt_args = [] if "-pix_fmt" in codec_args else ["-pix_fmt", "yuv420p"]
                    cmd = [
                        "ffmpeg",
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-i",
                        str(clean_path),
                        "-i",
                        str(matte_path),
                        "-filter_complex_script",
                        str(fscript),
                        "-map",
                        "[vfinal]",
                        "-map",
                        "0:a?",
                        "-t",
                        f"{SAFE_RENDER_CEILING_SEC:.1f}",
                        "-r",
                        f"{out_fps:.3f}",
                        "-threads",
                        str(resolved_threads),
                        *codec_args,
                        *pix_fmt_args,
                        "-c:a",
                        "copy",
                        "-movflags",
                        "+faststart",
                        str(output_mp4_path),
                    ]
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                    if proc.returncode == 0 and output_mp4_path.exists():
                        manifest.metadata.matting_backend = backend.backend_name
                        manifest.metadata.encoder = codec_name
                        manifest.depth_applied = True
                        manifest.depth_fallback_reason = ""
                        return output_mp4_path, True, rematted_intervals
            except Exception as exc:
                logger.warning("Incremental depth bake degraded to foreground pass (%s)", exc)

    # Fast foreground-only bake directly on clean_reframed.mp4
    ass_path = clip_dir / "clip.ass"
    generate_ass_subtitles(
        manifest,
        ass_path,
        watermark=is_wm,
        fonts_dir=settings.assets_fonts_dir,
        include_depth_hero=True,
        promoted_beats=manifest.depth_hero_beats,
    )
    esc_ass = _escape_ffmpeg_filter_path(ass_path)
    esc_fonts = _escape_ffmpeg_filter_path(settings.assets_fonts_dir)
    vf_arg = f"ass={esc_ass}:fontsdir={esc_fonts}:shaping=complex,format=yuv420p"

    last_err = ""
    for codec_name, codec_args in _encoder_candidates_for_hw(hw, profile):
        pix_fmt_args = [] if "-pix_fmt" in codec_args else ["-pix_fmt", "yuv420p"]
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(clean_path),
            "-vf",
            vf_arg,
            "-t",
            f"{SAFE_RENDER_CEILING_SEC:.1f}",
            "-r",
            f"{out_fps:.3f}",
            "-threads",
            str(resolved_threads),
            *codec_args,
            *pix_fmt_args,
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(output_mp4_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode == 0 and output_mp4_path.exists():
            manifest.metadata.encoder = codec_name
            if not wants_depth:
                manifest.depth_applied = False
            return output_mp4_path, True, rematted_intervals
        last_err = proc.stderr.strip()

    raise RuntimeError(f"Fast bake FFmpeg failed for {manifest.clip_id}: {last_err}")
