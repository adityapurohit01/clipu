"""Stage 7b: Single-Pass FFmpeg Compositor, Karaoke Burn-In & Two-Pass Loudnorm Renderer."""

from __future__ import annotations

import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Any, Sequence

from backend.config import (
    HARD_MAX_CLIP_DURATION_SEC,
    SAFE_RENDER_CEILING_SEC,
    Settings,
    get_settings,
)
from worker.captions import generate_ass_subtitles
from worker.compute_adapter import get_compute_profile
from worker.hardware import detect_hardware_profile
from worker.ingest import probe_media
from worker.manifest import CaptionWord, ClipManifest, PaneSpec, ShotSpec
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


def _build_piecewise_expr(points: list[tuple[float, float]]) -> str:
    """Build piecewise linear FFmpeg expression over time `t`."""
    if len(points) == 1:
        return f"{points[0][1]:.2f}"
    expr = f"{points[-1][1]:.2f}"
    for idx in range(len(points) - 2, -1, -1):
        t0, v0 = points[idx]
        t1, v1 = points[idx + 1]
        dt = max(0.001, t1 - t0)
        slope = (v1 - v0) / dt
        seg = f"({v0:.2f}+({slope:.4f})*(t-{t0:.3f}))"
        expr = f"if(between(t,{t0:.3f},{t1:.3f}),{seg},{expr})"
    return expr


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

    ass_path = output_mp4_path.parent / "clip.ass"
    generate_ass_subtitles(manifest, ass_path, remapped_words=remapped_words, watermark=is_wm)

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

    has_banner = (
        (manifest.show_hook_banner and bool((manifest.on_screen_hook or "").strip()))
        or (manifest.hook_title_enabled and bool((manifest.hook_title or "").strip()))
    )
    need_ass = bool(manifest.captions.enabled or has_banner or is_wm)

    thumbs_raw_dir = output_mp4_path.parent / "thumbs_raw"
    if generate_thumbnails:
        if thumbs_raw_dir.exists():
            for stale in thumbs_raw_dir.glob("*.jpg"):
                stale.unlink(missing_ok=True)
        thumbs_raw_dir.mkdir(parents=True, exist_ok=True)
        fg_lines.append(f"[{v_pre_ass}]split=2[v_burn][v_thumb]")
        fg_lines.append("[v_thumb]fps=1,format=yuvj420p[v_thumb_out]")
        v_burn_src = "v_burn"
    else:
        v_burn_src = v_pre_ass

    if need_ass:
        esc_ass = _escape_ffmpeg_filter_path(ass_path)
        esc_fonts = _escape_ffmpeg_filter_path(settings.assets_fonts_dir)
        fg_lines.append(f"[{v_burn_src}]ass={esc_ass}:fontsdir={esc_fonts},format=yuv420p[vfinal]")
    else:
        fg_lines.append(f"[{v_burn_src}]format=yuv420p[vfinal]")

    fg_lines.append(f"[{a_pre_loud}]{loudnorm_filter}[afinal]")

    filter_complex = ";\n".join(fg_lines)
    filter_script_path = output_mp4_path.parent / "filter_complex.txt"
    filter_script_path.write_text(filter_complex, encoding="utf-8")

    if hw.video_encoder == "h264_nvenc":
        encoder_candidates = [
            ("h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-pix_fmt", "yuv420p"]),
            ("libx264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"]),
        ]
    else:
        encoder_candidates = [(profile.encoder.codec, profile.encoder.args)]
        if profile.encoder.codec != "libx264":
            encoder_candidates.append(
                ("libx264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"])
            )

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
        logger.warning("FFmpeg render failed with %s (%s); trying fallback if available", codec_name, last_err)

    raise RuntimeError(f"FFmpeg render failed for {manifest.clip_id}: {last_err}")
