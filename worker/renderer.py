"""Stage 7b: Single-Pass FFmpeg Compositor, Karaoke Burn-In & Two-Pass Loudnorm Renderer."""

from __future__ import annotations

import gc
import json
import logging
import re
import shutil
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
from worker.audio_polish import build_single_pass_loudness_filter, measure_gain_db_bs1770
from worker.compute_adapter import get_compute_profile
from worker.edl_schema import MographCue
from worker.font_registry import canvas_safe_rect, escape_ffmpeg_filter_path
from worker.hardware import HardwareProfile, detect_hardware_profile
from worker.ingest import probe_media
from worker.look_presets import LookPresetConfig, RoomGradeConfig, resolve_look_preset
from worker.manifest import CaptionWord, ClipManifest, DepthHeroBeat, PaneSpec, ShotSpec
from worker.mograph_engine import MographSceneRenderer, build_ffmpeg_burst_overlay_expr
from worker.studio_backdrop import compose_4layer_studio_frame
from worker.matte_stabilizer import (
    _apply_choke_feather_fullrange,
    _warp_alpha_by_flow,
    evaluate_hero_beats_from_strip_lookup,
    fast_guided_filter,
    is_hard_shot_cut,
    resolve_dis_flow_size,
)
from worker.matting import (
    MattingBackend,
    compute_active_beat_frame_indices,
    get_matting_backend,
    get_matting_semaphore,
)
from worker.polish_fx import (
    build_audio_fx_filtergraph,
    build_broll_overlay_filters,
    build_punch_zoom_filter_lines,
    build_punch_zoom_intervals,
    collect_sfx_cues,
    resolve_music_bed_path,
)
from worker.spatial_layout import sync_manifest_from_text_layout
from worker.templates import get_template
from worker.thumbnail import generate_thumbnails_from_raw
from worker.watermark import compute_watermark_rect, ensure_clipu_watermark_png

logger = logging.getLogger(__name__)


def _broadcast_output_args(codec_args: Sequence[str]) -> list[str]:
    args: list[str] = []
    if "-pix_fmt" not in codec_args:
        args.extend(["-pix_fmt", "yuv420p"])
    args.extend(["-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"])
    return args


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape Windows/POSIX paths for FFmpeg filtergraph script arguments."""
    return f"'{escape_ffmpeg_filter_path(path)}'"


def _extract_look_and_mograph(manifest: ClipManifest) -> tuple[LookPresetConfig, list[MographCue], bool]:
    """Read LookPresetConfig + MographCues from manifest.captions.template_overrides cleanly."""
    ov = dict(manifest.captions.template_overrides or {})
    pid = str(ov.get("look_preset") or "classic")
    raw_look = ov.get("look_config") if isinstance(ov.get("look_config"), dict) else None
    acc = str(ov.get("look_accent_color") or "").strip() or None
    look = resolve_look_preset(pid, custom_look_dict=raw_look, accent_color_override=acc)
    if ov.get("disable_virtual_room"):
        look = look.model_copy(update={"room_grade": look.room_grade.model_copy(update={"mode": "original"})})

    cues: list[MographCue] = []
    for raw_c in ov.get("mograph_cues") or []:
        try:
            cues.append(MographCue.model_validate(raw_c))
        except Exception:
            continue
    needs_streaming = bool(look.room_grade.mode != "original" or cues)
    return look, cues, needs_streaming


def _apply_brand_logo_overlay(
    lines: list[str],
    in_label: str,
    out_label: str,
    *,
    manifest: ClipManifest,
    first_input_idx: int,
    out_w: int = 1080,
    out_h: int = 1920,
) -> list[str]:
    ov = dict(manifest.captions.template_overrides or {})
    logo_raw = str(ov.get("brand_logo_path") or "").strip()
    if not logo_raw:
        lines.append(f"[{in_label}]null[{out_label}]")
        return []
    logo_p = Path(logo_raw)
    if not logo_p.is_file() or logo_p.stat().st_size == 0:
        lines.append(f"[{in_label}]null[{out_label}]")
        return []
    safe = canvas_safe_rect(out_w, out_h)
    rect = safe["brand_logo_default"]
    sz = int(rect["w"])
    lx, ly = int(rect["x"]), int(rect["y"])
    lines.append(f"[{first_input_idx}:v]scale={sz}:{sz}:force_original_aspect_ratio=decrease,format=rgba[brand_logo]")
    lines.append(f"[{in_label}][brand_logo]overlay=x={lx}:y={ly}:eof_action=repeat:format=auto[{out_label}]")
    return ["-i", str(logo_p)]


def _prepare_effective_fonts_dir(manifest: ClipManifest, clip_dir: Path, settings: Settings) -> Path:
    """Materialize user's custom .ttf/.otf alongside bundled assets/fonts/ when custom_font_object_key is set."""
    ov = manifest.captions.template_overrides or {}
    obj_key = str(ov.get("custom_font_object_key") or "").strip()
    if not obj_key:
        return settings.assets_fonts_dir

    custom_dir = clip_dir / "_fonts"
    custom_dir.mkdir(parents=True, exist_ok=True)
    if settings.assets_fonts_dir.exists():
        for fpath in settings.assets_fonts_dir.glob("*"):
            if fpath.is_file() and fpath.suffix.lower() in (".ttf", ".otf"):
                dst = custom_dir / fpath.name
                if not dst.exists():
                    shutil.copy2(fpath, dst)
    try:
        from backend.storage.manager import get_storage_backend

        storage = get_storage_backend(settings)
        font_dst = custom_dir / Path(obj_key).name
        if not font_dst.exists():
            storage.download_to_path(obj_key, font_dst)
    except Exception as exc:
        logger.warning("Could not materialize custom font %s (%s); using bundled fonts", obj_key, exc)
        return settings.assets_fonts_dir
    return custom_dir


def _resolve_valid_emoji_overlays(
    manifest: ClipManifest,
    settings: Settings,
    clip_dur: float | None = None,
) -> list[tuple[Any, Path]]:
    tl = getattr(manifest, "text_layout", None)
    if tl is None or not getattr(tl, "emoji_overlays", None):
        return []
    emojis_dir = settings.assets_emojis_dir
    if not emojis_dir.exists():
        return []
    out: list[tuple[Any, Path]] = []
    for ov in tl.emoji_overlays:
        clean_sc = re.sub(r"[^a-z0-9_]", "", (ov.shortcode or "").lower())
        png = emojis_dir / f"{clean_sc}.png"
        if not (clean_sc and png.exists() and ov.end_sec > ov.start_sec):
            continue
        if clip_dur is not None and clip_dur > 0.1:
            if ov.start_sec >= clip_dur - 0.05:
                continue
            clamped_end = min(float(ov.end_sec), round(float(clip_dur), 3))
            if clamped_end <= ov.start_sec + 0.05:
                continue
            if clamped_end != ov.end_sec:
                ov = ov.model_copy(update={"end_sec": clamped_end})
        out.append((ov, png))
    return out


def _apply_emoji_overlays_fg(
    fg_lines: list[str],
    in_label: str,
    out_label: str,
    emoji_items: Sequence[tuple[Any, Path]],
    first_input_idx: int,
    out_w: int = 1080,
    out_h: int = 1920,
) -> list[str]:
    if not emoji_items:
        fg_lines.append(f"[{in_label}]format=yuv420p[{out_label}]")
        return []
    extra_inputs: list[str] = []
    cur = in_label
    for k, (ov, png_path) in enumerate(emoji_items):
        inp_idx = first_input_idx + k
        extra_inputs.extend(["-i", str(png_path)])
        sz = max(36, min(180, int(ov.size_px)))
        x_pos = max(0, min(out_w - sz, int(ov.x_px) - sz // 2))
        y_pos = max(0, min(out_h - sz, int(ov.y_px) - sz // 2))
        is_last = k == len(emoji_items) - 1
        nxt = f"v_em_{k}"
        fg_lines.append(f"[{inp_idx}:v]scale={sz}:{sz}:flags=lanczos,format=rgba[em_s_{k}]")
        tail_fmt = ",format=yuv420p" if is_last else ""
        target_lbl = out_label if is_last else nxt
        fg_lines.append(
            f"[{cur}][em_s_{k}]overlay=x={x_pos}:y={y_pos}:eof_action=repeat:"
            f"enable='between(t,{ov.start_sec:.3f},{ov.end_sec:.3f})':format=auto{tail_fmt}[{target_lbl}]"
        )
        cur = nxt
    return extra_inputs


def _apply_png_watermark_overlay(
    lines: list[str],
    in_label: str,
    out_label: str,
    *,
    is_wm: bool,
    first_input_idx: int,
    settings: Settings,
    hook_bar: Any = None,
    out_w: int = 1080,
    out_h: int = 1920,
) -> list[str]:
    """Composite official Clipu RGBA PNG badge in safe zone (Windows/Linux safe) and lock tv BT.709 range."""
    if not is_wm:
        lines.append(f"[{in_label}]scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[{out_label}]")
        return []
    wm_png = ensure_clipu_watermark_png(settings.assets_branding_dir / "clipu_watermark.png")
    rect = compute_watermark_rect(hook_bar, width=out_w, height=out_h)
    lines.append(f"[{first_input_idx}:v]format=rgba[wm_badge]")
    lines.append(
        f"[{in_label}][wm_badge]overlay=x={int(rect['x'])}:y={int(rect['y'])}:eof_action=repeat:format=auto,"
        f"scale=out_color_matrix=bt709:out_range=tv,format=yuv420p[{out_label}]"
    )
    return ["-i", str(wm_png)]


def _resolve_active_broll_items(
    manifest: ClipManifest,
    clip_dir: Path,
    settings: Settings,
    active_depth_beats: Sequence[Any] = (),
) -> list[tuple[Any, Path]]:
    """Resolve locally downloaded B-roll MP4s, strictly excluding intervals overlapping depth_beats."""
    tl = getattr(manifest, "text_layout", None)
    if tl is None or not getattr(tl, "broll_beats", None):
        return []
    fx = getattr(tl, "fx", None)
    if fx is not None and getattr(fx, "enable_broll", True) is False:
        return []

    depth_spans = [
        (float(getattr(b, "start_sec", 0.0)), float(getattr(b, "end_sec", 0.0)))
        for b in active_depth_beats
        if not getattr(b, "promote_to_front", False)
    ]
    out: list[tuple[Any, Path]] = []
    for beat in tl.broll_beats:
        if not getattr(beat, "enabled", True):
            continue
        bs = float(getattr(beat, "start_sec", 0.0))
        be = float(getattr(beat, "end_sec", 0.0))
        if be <= bs + 0.2:
            continue
        # Never allow B-roll to overlap behind-speaker depth hero intervals
        if any(not (be <= ds - 0.15 or bs >= de + 0.15) for ds, de in depth_spans):
            continue

        local_cand = Path(str(getattr(beat, "local_path", "") or "")) if getattr(beat, "local_path", "") else None
        if local_cand and local_cand.exists() and local_cand.stat().st_size > 0:
            out.append((beat, local_cand))
            continue

        fallback_local = clip_dir / "broll" / f"{beat.id}.mp4"
        if fallback_local.exists() and fallback_local.stat().st_size > 0:
            out.append((beat, fallback_local))
            continue

        obj_key = str(getattr(beat, "object_key", "") or "").strip()
        if obj_key and not obj_key.startswith("http"):
            try:
                from backend.storage.manager import get_storage_backend

                storage = get_storage_backend(settings)
                downloaded = storage.download_to_path(obj_key, fallback_local)
                if downloaded.exists() and downloaded.stat().st_size > 0:
                    out.append((beat, downloaded))
            except Exception as exc:
                logger.debug("B-roll asset download skipped for %s (%s)", beat.id, exc)
    return out


def _append_wave3_fx_filters(
    *,
    lines: list[str],
    v_in_label: str,
    v_out_label: str,
    a_in_label: str | None,
    a_out_label: str,
    manifest: ClipManifest,
    clip_dir: Path,
    settings: Settings,
    first_input_idx: int,
    clip_dur: float,
    out_fps: float,
    out_w: int,
    out_h: int,
    has_audio: bool,
    active_depth_beats: Sequence[Any] = (),
) -> tuple[list[str], int, bool]:
    """Append B-roll overlays (under captions), 1.07x dynamic zooms, cue SFX, and auto-ducked music."""
    tl = getattr(manifest, "text_layout", None)
    fx = getattr(tl, "fx", None) if tl is not None else None
    enable_zooms = bool(getattr(fx, "enable_dynamic_zooms", False)) if fx is not None else False
    enable_sfx = bool(getattr(fx, "enable_sfx", False)) if fx is not None else False
    music_bed = str(getattr(fx, "music_bed", "none") or "none") if fx is not None else "none"

    broll_items = _resolve_active_broll_items(manifest, clip_dir, settings, active_depth_beats)
    zoom_ivs = (
        build_punch_zoom_intervals(
            clip_duration_sec=clip_dur,
            depth_beats=active_depth_beats or manifest.depth_hero_beats,
            jump_cut_times=[s.start for s in (manifest.shots or [])[1:]],
            broll_beats=[b for b, _ in broll_items],
        )
        if enable_zooms
        else []
    )

    cur_idx = first_input_idx
    extra_inputs: list[str] = []

    if broll_items:
        b_lines, b_inputs, cur_idx = build_broll_overlay_filters(
            in_label=v_in_label,
            out_label="v_w3_prezoom" if zoom_ivs else v_out_label,
            broll_items=broll_items,
            first_input_idx=cur_idx,
            out_fps=out_fps,
            out_w=out_w,
            out_h=out_h,
        )
        lines.extend(b_lines)
        extra_inputs.extend(b_inputs)
        if zoom_ivs:
            lines.extend(
                build_punch_zoom_filter_lines(
                    "v_w3_prezoom",
                    v_out_label,
                    zoom_ivs,
                    out_w=out_w,
                    out_h=out_h,
                )
            )
    elif zoom_ivs:
        lines.extend(
            build_punch_zoom_filter_lines(
                v_in_label,
                v_out_label,
                zoom_ivs,
                out_w=out_w,
                out_h=out_h,
            )
        )
    else:
        lines.append(f"[{v_in_label}]null[{v_out_label}]")

    has_audio_fx = False
    ov_fx = dict(manifest.captions.template_overrides or {})
    audio_vacuums = list(ov_fx.get("audio_vacuums") or [])
    if has_audio and a_in_label and (enable_sfx or music_bed != "none" or audio_vacuums):
        sfx_cues = collect_sfx_cues(
            clip_duration_sec=clip_dur,
            enable_sfx=enable_sfx,
            depth_beats=active_depth_beats or manifest.depth_hero_beats,
            broll_beats=[b for b, _ in broll_items],
            zoom_intervals=zoom_ivs,
            audio_dir=settings.assets_audio_dir,
        )
        bed_path = resolve_music_bed_path(
            music_bed,
            arc_type=manifest.arc_type,
            audio_dir=settings.assets_audio_dir,
        )
        if sfx_cues or bed_path is not None:
            afx = build_audio_fx_filtergraph(
                voice_in_label=a_in_label,
                out_label=a_out_label,
                clip_duration_sec=clip_dur,
                first_input_idx=cur_idx,
                sfx_cues=sfx_cues,
                music_bed_path=bed_path,
                audio_vacuums=audio_vacuums,
            )
            lines.extend(afx.filter_lines)
            extra_inputs.extend(afx.input_args)
            cur_idx = afx.next_input_idx
            has_audio_fx = True

    return extra_inputs, cur_idx, has_audio_fx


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
        out.append(
            CaptionWord(
                id=w.id,
                word=w.word,
                start=ns,
                end=ne,
                emphasis=w.emphasis,
                confidence=round(max(0.0, min(1.0, float(getattr(w, "confidence", 1.0)))), 2),
            )
        )
    return out


def _intersect_interval_lists(
    a: Sequence[tuple[float, float]],
    b: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for a0, a1 in a:
        for b0, b1 in b:
            lo = max(a0, b0)
            hi = min(a1, b1)
            if hi > lo + 0.05:
                out.append((round(lo, 4), round(hi, 4)))
    return out


def _compute_trim_by_text_intervals(
    total_dur: float,
    trim_start_sec: float = 0.0,
    trim_end_sec: float | None = None,
    cut_intervals: Sequence[Sequence[float]] = (),
) -> list[tuple[float, float]]:
    t0 = max(0.0, min(total_dur - 0.1, float(trim_start_sec or 0.0)))
    t1 = total_dur if trim_end_sec is None else max(t0 + 0.1, min(total_dur, float(trim_end_sec)))
    kept: list[tuple[float, float]] = [(round(t0, 4), round(t1, 4))]
    cuts = sorted(
        [(float(iv[0]), float(iv[1])) for iv in (cut_intervals or []) if len(iv) >= 2 and float(iv[1]) > float(iv[0]) + 0.02]
    )
    for cs, ce in cuts:
        nxt: list[tuple[float, float]] = []
        for bs, be in kept:
            if ce <= bs or cs >= be:
                nxt.append((bs, be))
                continue
            if cs > bs + 0.05:
                nxt.append((bs, round(cs, 4)))
            if be > ce + 0.05:
                nxt.append((round(ce, 4), be))
        kept = nxt
    return kept or [(0.0, round(total_dur, 4))]


def _filter_and_remap_words_for_trim(
    words: list[CaptionWord],
    keep_intervals: Sequence[tuple[float, float]],
    cut_intervals: Sequence[Sequence[float]] = (),
    trim_start_sec: float = 0.0,
    trim_end_sec: float | None = None,
) -> list[CaptionWord]:
    cuts = [(float(iv[0]), float(iv[1])) for iv in (cut_intervals or []) if len(iv) >= 2]
    filtered: list[CaptionWord] = []
    for w in words:
        w_mid = (w.start + w.end) / 2.0
        if w_mid < trim_start_sec - 0.02:
            continue
        if trim_end_sec is not None and w_mid > trim_end_sec + 0.02:
            continue
        if any(cs <= w_mid <= ce for cs, ce in cuts):
            continue
        filtered.append(w)
    return _remap_words_for_silence_trim(filtered, keep_intervals)


def _remap_text_layout_for_trim(
    manifest: ClipManifest,
    keep_intervals: Sequence[tuple[float, float]],
    cut_intervals: Sequence[Sequence[float]] = (),
    trim_start_sec: float = 0.0,
    trim_end_sec: float | None = None,
) -> ClipManifest:
    """Return a shallow-safe render copy of manifest with text_layout & depth_hero_beats mapped to keep_intervals."""
    if not manifest.text_layout and not manifest.depth_hero_beats:
        return manifest
    cuts = [(float(iv[0]), float(iv[1])) for iv in (cut_intervals or []) if len(iv) >= 2]

    def _is_dropped(mid: float) -> bool:
        if mid < trim_start_sec - 0.02:
            return True
        if trim_end_sec is not None and mid > trim_end_sec + 0.02:
            return True
        return any(cs <= mid <= ce for cs, ce in cuts)

    copy_m = manifest.model_copy(deep=True)
    if copy_m.text_layout is not None:
        new_cues = []
        for cue in copy_m.text_layout.foreground_cues:
            kept_words = []
            for w in cue.words:
                wm = (w.start_sec + w.end_sec) / 2.0
                if _is_dropped(wm):
                    continue
                ws = _remap_time_through_intervals(w.start_sec, keep_intervals)
                we = _remap_time_through_intervals(w.end_sec, keep_intervals)
                if we <= ws:
                    we = round(ws + 0.06, 3)
                kept_words.append(w.model_copy(update={"start_sec": ws, "end_sec": we}))
            if cue.words and not kept_words:
                continue
            if kept_words:
                cs = kept_words[0].start_sec
                ce = max(cs + 0.15, kept_words[-1].end_sec)
            else:
                if _is_dropped((cue.start_sec + cue.end_sec) / 2.0):
                    continue
                cs = _remap_time_through_intervals(cue.start_sec, keep_intervals)
                ce = max(cs + 0.15, _remap_time_through_intervals(cue.end_sec, keep_intervals))
            new_cues.append(
                cue.model_copy(update={"start_sec": cs, "end_sec": ce, "words": kept_words})
            )
        copy_m.text_layout.foreground_cues = new_cues

        new_tl_beats = []
        for b in copy_m.text_layout.depth_beats:
            if _is_dropped((b.start_sec + b.end_sec) / 2.0):
                continue
            bs = _remap_time_through_intervals(b.start_sec, keep_intervals)
            be = _remap_time_through_intervals(b.end_sec, keep_intervals)
            if be - bs >= 0.2:
                new_tl_beats.append(b.model_copy(update={"start_sec": bs, "end_sec": be}))
        copy_m.text_layout.depth_beats = new_tl_beats

    if copy_m.depth_hero_beats:
        new_beats = []
        for b in copy_m.depth_hero_beats:
            if _is_dropped((b.start_sec + b.end_sec) / 2.0):
                continue
            bs = _remap_time_through_intervals(b.start_sec, keep_intervals)
            be = _remap_time_through_intervals(b.end_sec, keep_intervals)
            if be - bs >= 0.2:
                new_beats.append(b.model_copy(update={"start_sec": bs, "end_sec": be}))
        copy_m.depth_hero_beats = new_beats
    return copy_m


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
            f"[{bg_in}]crop=w={cw}:h={ch}:x={x1}:y={y1},"
            f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase:flags=bilinear,"
            f"crop={out_w}:{out_h},gblur=sigma=32,setsar=1[{bg_out}]"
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


def _evaluate_occlusion_from_samples(
    sampled_strips: dict[int, tuple[int, np.ndarray]],
    fps: float,
    beats: Sequence[DepthHeroBeat],
    frame_w: int = 1080,
    frame_h: int = 1920,
    hero_band_h: int = 210,
    hero_y_min: int = 205,
    hero_y_max: int = 780,
    strip_x0: int = 0,
) -> list[DepthHeroBeat]:
    """Streaming Stage 5 Occlusion Readability Guard over sampled horizontal matte strips (low RAM)."""
    if not beats or not sampled_strips:
        return [b.model_copy() for b in beats]

    def _lookup(idx: int, y0: int, y1: int, tx0: int, tx1: int) -> np.ndarray | None:
        item = sampled_strips.get(idx)
        if item is None:
            return None
        strip_y0, strip = item
        ly0 = max(0, y0 - strip_y0)
        ly1 = min(strip.shape[0], y1 - strip_y0)
        lx0 = max(0, tx0 - strip_x0)
        lx1 = min(strip.shape[1], tx1 - strip_x0)
        if ly1 <= ly0 or lx1 <= lx0:
            return None
        return strip[ly0:ly1, lx0:lx1]

    def _span(f0: int, f1: int) -> list[int]:
        return sorted(k for k in sampled_strips if f0 <= k <= f1)

    return evaluate_hero_beats_from_strip_lookup(
        beats,
        fps,
        _lookup,
        _span,
        frame_w=frame_w,
        frame_h=frame_h,
        hero_band_h=hero_band_h,
        hero_y_min=hero_y_min,
        hero_y_max=hero_y_max,
    )


def _sync_depth_beats_to_text_layout(manifest: ClipManifest, adjusted_beats: Sequence[DepthHeroBeat]) -> None:
    """Propagate Stage 5 occlusion adjustments (y_pos, promote_to_front) into text_layout.depth_beats."""
    tl = getattr(manifest, "text_layout", None)
    if tl is None or not tl.depth_beats:
        return
    for idx, tb in enumerate(tl.depth_beats):
        if getattr(tb, "is_user_overridden", False):
            continue
        match = None
        if idx < len(adjusted_beats):
            cand = adjusted_beats[idx]
            if abs(cand.start_sec - tb.start_sec) <= 0.35 or (cand.text or "").strip().lower() == " ".join(tb.lines).strip().lower():
                match = cand
        if match is None:
            tb_txt = " ".join(tb.lines).strip().lower()
            match = next(
                (b for b in adjusted_beats if (b.text or "").strip().lower() == tb_txt),
                None,
            )
        if match is not None:
            if match.y_pos is not None:
                tb.y_px = int(match.y_pos)
                tb.ai_y_px = int(match.y_pos)
            tb.promote_to_front = bool(match.promote_to_front)
            tb.layer = "front" if match.promote_to_front else "behind"


def _stream_depth_matte_to_mp4(
    *,
    clean_video_path: Path,
    matte_out_path: Path,
    fps: float,
    out_w: int,
    out_h: int,
    beats: Sequence[DepthHeroBeat],
    shots: Sequence[ShotSpec],
    backend: MattingBackend,
    depth_mode: str,
    hw: HardwareProfile,
    choke_px: int,
    feather_px: float,
    threads: int,
    existing_matte_path: Path | None = None,
    merge_beats: Sequence[DepthHeroBeat] = (),
    stabilizer_override: Any | None = None,
) -> tuple[bool, list[DepthHeroBeat], str]:
    """Stream frames 1-by-1 through matting + optical-flow stabilization straight to FFmpeg stdin (<200MB RAM)."""
    cap = cv2.VideoCapture(str(clean_video_path))
    if not cap.isOpened():
        return False, list(beats), f"Could not open {clean_video_path}"

    total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_est <= 0:
        # Count once via fast grab without decoding pixels
        cnt = 0
        while cap.grab():
            cnt += 1
        cap.release()
        total_est = cnt
        cap = cv2.VideoCapture(str(clean_video_path))

    if total_est <= 0:
        cap.release()
        return False, list(beats), "Decoded 0 frames"

    active_indices = compute_active_beat_frame_indices(
        total_frames=total_est,
        fps=fps,
        depth_hero_beats=beats,
        depth_mode=depth_mode,
    )
    if not active_indices:
        cap.release()
        return False, list(beats), "no_active_hero_beats"

    active_set = set(active_indices)
    safe_fps = max(1.0, float(fps or 30.0))

    # Pick up to 8 sample frame indices per beat for Stage 5 occlusion guard (tiny crop strips only)
    sample_set: set[int] = set()
    for b in beats:
        if b.promote_to_front:
            continue
        bf0 = max(0, int(np.floor(b.start_sec * safe_fps)))
        bf1 = min(total_est - 1, int(np.ceil(b.end_sec * safe_fps)))
        step = max(1, (bf1 - bf0 + 1) // 8)
        for k in range(bf0, bf1 + 1, step):
            sample_set.add(k)

    strip_x0 = 0
    strip_x1 = out_w
    strip_y0 = max(0, 120)
    strip_y1 = min(out_h, 900)
    sampled_strips: dict[int, tuple[int, np.ndarray]] = {}

    tmp_matte_out = matte_out_path.with_name(f"._tmp_{matte_out_path.name}")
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
        "16",
        "-g",
        "15",
        "-bf",
        "0",
        "-pix_fmt",
        "yuv420p",
        "-color_range",
        "pc",
        "-colorspace",
        "bt709",
        "-an",
        str(tmp_matte_out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    existing_cap = cv2.VideoCapture(str(existing_matte_path)) if (existing_matte_path and existing_matte_path.exists()) else None
    white_bytes = np.full((out_h, out_w), 255, dtype=np.uint8).tobytes()

    dis_flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    flow_w, flow_h = resolve_dis_flow_size(out_w, out_h)
    shot_cut_frames: set[int] = {max(0, int(round(s.start * safe_fps))) for s in shots[1:]}
    prev_small_bgr: np.ndarray | None = None
    prev_flow_gray: np.ndarray | None = None
    prev_alpha_model: np.ndarray | None = None
    prev_active_idx = -2
    frames_written = 0

    skip_stride = max(1, int(getattr(backend, "tier_skip_n", 1)))
    use_gpu_vram = bool(stabilizer_override is not None or (hw.cuda_available and hasattr(backend, "predict_alpha_gpu")))
    gpu_stabilizer: Any = None
    gpu_prev_rgb: Any = None
    gpu_prev_alpha: Any = None
    gpu_torch = None
    if use_gpu_vram:
        try:
            import torch
            from worker.gpu_postprocess import (
                NeuFlowV2Stabilizer,
                gpu_fast_guided_filter,
                should_run_full_matte_adaptive,
            )

            gpu_torch = torch
            gpu_stabilizer = stabilizer_override or NeuFlowV2Stabilizer(
                model_cache_dir=getattr(backend, "cache_dir", Path("/models")),
                device="cuda" if torch.cuda.is_available() else "cpu",
            )
            if not gpu_stabilizer.is_available() and stabilizer_override is None:
                # If NeuFlow weights aren't present, force N=1 neural BiRefNet + GPU guided filter
                skip_stride = 1
        except Exception as exc:
            logger.debug("GPU postprocess unavailable (%s); using local CPU DIS+FGF", exc)
            use_gpu_vram = False

    try:
        sem = get_matting_semaphore(hw)
        with sem:
            idx = 0
            while True:
                if idx not in active_set:
                    if not cap.grab():
                        break
                    wrote_existing = False
                    if existing_cap is not None and existing_cap.isOpened():
                        ok_ex, ex_f = existing_cap.read()
                        if ok_ex and ex_f is not None:
                            t_sec = idx / safe_fps
                            in_merge = any(b.start_sec - 0.05 <= t_sec <= b.end_sec + 0.05 for b in merge_beats)
                            if not in_merge:
                                gray_ex = cv2.cvtColor(ex_f, cv2.COLOR_BGR2GRAY)
                                if gray_ex.shape[:2] != (out_h, out_w):
                                    gray_ex = cv2.resize(gray_ex, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
                                if idx in sample_set and strip_y1 > strip_y0 and strip_x1 > strip_x0:
                                    sampled_strips[idx] = (strip_y0, gray_ex[strip_y0:strip_y1, strip_x0:strip_x1].copy())
                                assert proc.stdin is not None
                                proc.stdin.write(np.ascontiguousarray(gray_ex, dtype=np.uint8).tobytes())
                                wrote_existing = True
                    if not wrote_existing:
                        assert proc.stdin is not None
                        proc.stdin.write(white_bytes)
                    prev_alpha_model = None
                    prev_small_bgr = None
                    prev_flow_gray = None
                    gpu_prev_rgb = None
                    gpu_prev_alpha = None
                    frames_written += 1
                    idx += 1
                    continue

                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if existing_cap is not None and existing_cap.isOpened():
                    existing_cap.grab()

                if frame.shape[1] != out_w or frame.shape[0] != out_h:
                    frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

                if use_gpu_vram and gpu_torch is not None:
                    # GPU-native path: keep matte + NeuFlow v2 + FP16 Guided Filter in VRAM
                    if idx != prev_active_idx + 1 or any(abs(idx - sc) <= 1 for sc in shot_cut_frames):
                        if any(abs(idx - sc) <= 1 for sc in shot_cut_frames):
                            gpu_prev_alpha = None
                            gpu_prev_rgb = None
                    rgb_f = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                    dev = gpu_stabilizer.device
                    dt = gpu_stabilizer.dtype
                    curr_rgb_t = gpu_torch.from_numpy(rgb_f.transpose(2, 0, 1)).unsqueeze(0).to(device=dev, dtype=dt)

                    run_full, _reason = should_run_full_matte_adaptive(
                        frame_idx=idx,
                        skip_stride=skip_stride,
                        shot_cut_frames=shot_cut_frames,
                        mean_flow_px=None,
                    )
                    flow_1080p = None
                    if not run_full and gpu_prev_rgb is not None and gpu_prev_alpha is not None and gpu_stabilizer.is_available():
                        flow_1080p, mean_disp = gpu_stabilizer.compute_backward_flow(curr_rgb_t, gpu_prev_rgb)
                        run_full, _reason = should_run_full_matte_adaptive(
                            frame_idx=idx,
                            skip_stride=skip_stride,
                            shot_cut_frames=shot_cut_frames,
                            mean_flow_px=mean_disp,
                        )
                    else:
                        run_full = True

                    if run_full or gpu_prev_alpha is None or flow_1080p is None:
                        if hasattr(backend, "predict_alpha_gpu"):
                            raw_t = backend.predict_alpha_gpu(curr_rgb_t)
                        else:
                            raw_np = np.clip(np.asarray(backend.predict_alpha(frame), dtype=np.float32), 0.0, 1.0)
                            raw_t = gpu_torch.from_numpy(raw_np).to(device=dev, dtype=dt).unsqueeze(0).unsqueeze(0)
                            raw_t = gpu_torch.nn.functional.interpolate(raw_t, size=(out_h, out_w), mode="bilinear", align_corners=False)
                        alpha_t = gpu_fast_guided_filter(curr_rgb_t, raw_t, radius=16, eps=1e-4, subsample=4)
                    else:
                        warped_t = gpu_stabilizer.warp_alpha(gpu_prev_alpha, flow_1080p)
                        alpha_t = gpu_fast_guided_filter(curr_rgb_t, warped_t, radius=16, eps=1e-4, subsample=4)

                    gpu_prev_rgb = curr_rgb_t
                    gpu_prev_alpha = alpha_t
                    prev_active_idx = idx
                    guided_np = np.clip(alpha_t[0, 0].float().cpu().numpy(), 0.0, 1.0).astype(np.float32)
                    u8 = _apply_choke_feather_fullrange(guided_np, choke_px=choke_px, feather_px=feather_px)
                else:
                    raw_alpha = backend.predict_alpha(frame)
                    small_bgr = cv2.resize(frame, (192, 340), interpolation=cv2.INTER_AREA)
                    flow_gray = cv2.cvtColor(
                        cv2.resize(frame, (flow_w, flow_h), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY,
                    )

                    if prev_alpha_model is not None and (
                        idx != prev_active_idx + 1
                        or idx in shot_cut_frames
                        or (prev_small_bgr is not None and is_hard_shot_cut(prev_small_bgr, small_bgr))
                    ):
                        prev_alpha_model = None

                    raw_f = np.clip(np.asarray(raw_alpha, dtype=np.float32), 0.0, 1.0)
                    if prev_alpha_model is not None and prev_flow_gray is not None and prev_alpha_model.shape == raw_f.shape:
                        warped_prev, blend_w = _warp_alpha_by_flow(
                            prev_alpha_model,
                            prev_flow_gray,
                            flow_gray,
                            dis_flow,
                            flow_size=(flow_w, flow_h),
                        )
                        stab_model = np.clip(blend_w * raw_f + (1.0 - blend_w) * warped_prev, 0.0, 1.0).astype(np.float32)
                    else:
                        stab_model = raw_f

                    prev_alpha_model = stab_model
                    prev_small_bgr = small_bgr
                    prev_flow_gray = flow_gray
                    prev_active_idx = idx

                    guided = fast_guided_filter(frame, stab_model, radius=4, eps=1e-4, subsample=2)
                    u8 = _apply_choke_feather_fullrange(guided, choke_px=choke_px, feather_px=feather_px)

                if idx in sample_set and strip_y1 > strip_y0 and strip_x1 > strip_x0:
                    sampled_strips[idx] = (strip_y0, u8[strip_y0:strip_y1, strip_x0:strip_x1].copy())

                assert proc.stdin is not None
                proc.stdin.write(np.ascontiguousarray(u8, dtype=np.uint8).tobytes())
                frames_written += 1
                idx += 1
                if frames_written % 300 == 0:
                    gc.collect()

        if proc.stdin is not None:
            proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="replace").strip() if proc.stderr else ""
        ret = proc.wait(timeout=300)
        if ret != 0 or frames_written == 0 or not tmp_matte_out.exists():
            tmp_matte_out.unlink(missing_ok=True)
            return False, list(beats), stderr_out or "matte stream encode failed"

        shutil.move(str(tmp_matte_out), str(matte_out_path))
        adjusted = _evaluate_occlusion_from_samples(
            sampled_strips=sampled_strips,
            fps=safe_fps,
            beats=beats,
            frame_w=out_w,
            frame_h=out_h,
            strip_x0=strip_x0,
        )
        return True, adjusted, "ok"
    except Exception as exc:
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass
        tmp_matte_out.unlink(missing_ok=True)
        return False, list(beats), str(exc)
    finally:
        cap.release()
        if existing_cap is not None:
            existing_cap.release()
        sampled_strips.clear()
        gc.collect()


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
    """Build compact 540x1920 H.264 stacked-alpha preview proxy (RGB top 960px, full-range matte bottom 960px)."""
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
        "[0:v]scale=540:960,setsar=1,format=yuv420p[v_rgb];"
        "[1:v]scale=540:960:in_range=full:out_range=full,setsar=1,format=gray,format=yuv420p[v_m];"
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


def _is_beat_promoted_front(cue: MographCue, beats: Sequence[DepthHeroBeat]) -> bool:
    """Return True only if an occlusion-adjusted DepthHeroBeat matching this behind_head_word promoted to front."""
    if cue.primitive != "behind_head_word":
        return False
    cue_txt = " ".join(str(cue.params.get("text") or "").split()).strip().lower()
    for b in beats:
        overlap = min(float(cue.end), float(b.end_sec)) - max(float(cue.start), float(b.start_sec))
        same_txt = cue_txt and cue_txt == " ".join((b.text or "").split()).strip().lower()
        if (overlap >= 0.25 or (abs(float(cue.start) - float(b.start_sec)) <= 0.35 and same_txt)) and bool(
            getattr(b, "promote_to_front", False)
        ):
            return True
    return False


def _filter_streaming_behind_cues(
    mograph_cues: Sequence[MographCue],
    all_depth_beats: Sequence[DepthHeroBeat],
    look: LookPresetConfig,
) -> list[MographCue]:
    """Keep behind-head MographCues mutually exclusive with promoted foreground DepthHero ASS beats."""
    behind_cues = [
        c
        for c in mograph_cues
        if c.layer == "behind_head" and not _is_beat_promoted_front(c, all_depth_beats)
    ]
    if not behind_cues:
        active_beats = [b for b in all_depth_beats if not b.promote_to_front]
        for idx_b, db in enumerate(active_beats, start=1):
            behind_cues.append(
                MographCue(
                    id=f"db_{idx_b:03d}",
                    primitive="behind_head_word",
                    layer="behind_head",
                    start=db.start_sec,
                    end=db.end_sec,
                    params={
                        "text": db.text,
                        "style": look.mograph.behind_head_style,
                        "accent_hex": look.captions.accent_hex,
                    },
                )
            )
    return behind_cues


def _sample_card_frames(video_path: Path | None, count: int = 3) -> list[np.ndarray]:
    """Grab up to `count` distinct evenly spaced 360px BGR frames for 3D landing_page_card_dive UI cards."""
    if video_path is None or not video_path.exists():
        return []
    import av

    out: list[np.ndarray] = []
    try:
        with av.open(str(video_path)) as c:
            vs = c.streams.video[0]
            dur = float((vs.duration * vs.time_base) if (vs.duration and vs.time_base) else 6.0)
            targets = [max(0.15, dur * frac) for frac in (0.15, 0.52, 0.84)[:count]]
            nxt_idx = 0
            for fr in c.decode(video=0):
                if nxt_idx >= len(targets):
                    break
                pts = float(fr.pts * fr.time_base) if (fr.pts is not None and fr.time_base) else 0.0
                if pts >= targets[nxt_idx]:
                    bgr = fr.to_ndarray(format="bgr24")
                    h, w = bgr.shape[:2]
                    nw = 360
                    nh = max(2, int(round(h * (nw / max(1, w)))))
                    out.append(cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA))
                    nxt_idx += 1
    except Exception:
        pass
    return out


def _append_foreground_burst_overlays(
    lines: list[str],
    in_label: str,
    out_label: str,
    *,
    manifest: ClipManifest,
    burst_dir: Path,
    first_input_idx: int,
    out_w: int,
    out_h: int,
    out_fps: float,
    clean_reframed_path: Path | None = None,
) -> tuple[list[str], int]:
    """Render and attach foreground/interstitial MographCues via sparse RGBA burst overlays cleanly."""
    _, mograph_cues, _ = _extract_look_and_mograph(manifest)
    burst_cues = [c for c in mograph_cues if c.layer in ("foreground", "interstitial")]
    if not burst_cues:
        lines.append(f"[{in_label}]null[{out_label}]")
        return [], first_input_idx

    burst_dir.mkdir(parents=True, exist_ok=True)
    ov = dict(manifest.captions.template_overrides or {})
    renderer = MographSceneRenderer()
    has_dive = any(c.primitive == "landing_page_card_dive" for c in burst_cues)
    ctx = {
        "text_layout": getattr(manifest, "text_layout", None),
        "opening_photo_paths": list(ov.get("opening_photo_paths") or []),
        "scene_layout_map": getattr(manifest, "scene_layout_map", None),
        "sample_frames": _sample_card_frames(clean_reframed_path) if has_dive else [],
    }
    extra_inputs: list[str] = []
    cur = in_label
    inp_idx = first_input_idx
    for idx, bc in enumerate(burst_cues):
        mov_p = burst_dir / f"fg_burst_{idx:02d}.mov"
        renderer.render_burst_clip(bc, mov_p, width=out_w, height=out_h, fps=out_fps, context=ctx)
        extra_inputs.extend(["-i", str(mov_p)])
        is_last = idx == len(burst_cues) - 1
        nxt = out_label if is_last else f"v_fgb_{inp_idx}"
        b_lines, b_out = build_ffmpeg_burst_overlay_expr(
            inp_idx,
            bc.start,
            bc.end,
            in_label=cur,
            out_label=nxt,
        )
        lines.extend(b_lines)
        cur = b_out
        inp_idx += 1
    return extra_inputs, inp_idx


def _render_streaming_4layer_master(
    *,
    manifest: ClipManifest,
    clean_reframed_path: Path,
    matte_path: Path | None,
    output_mp4_path: Path,
    fg_ass_path: Path,
    eff_fonts_dir: Path,
    settings: Settings,
    hw: HardwareProfile,
    profile: Any,
    resolved_threads: int,
    out_w: int,
    out_h: int,
    out_fps: float,
    total_dur: float,
    is_wm: bool,
    active_depth_beats: Sequence[DepthHeroBeat],
    emoji_items: Sequence[tuple[Any, Path]],
    generate_thumbnails: bool = False,
    thumbs_raw_dir: Path | None = None,
) -> str:
    """Stream clean_reframed + depth_matte 1 frame at a time through 4-Layer Studio Compositor -> FFmpeg."""
    import tempfile
    import av

    from worker.camera_smoother import build_damped_impact_shake_filter

    clip_dir = output_mp4_path.parent
    look, mograph_cues, _ = _extract_look_and_mograph(manifest)
    ov = dict(manifest.captions.template_overrides or {})
    renderer = MographSceneRenderer()
    has_dive = any(c.primitive == "landing_page_card_dive" for c in mograph_cues)
    ctx = {
        "text_layout": manifest.text_layout,
        "opening_photo_paths": list(ov.get("opening_photo_paths") or []),
        "scene_layout_map": getattr(manifest, "scene_layout_map", None),
        "sample_frames": _sample_card_frames(clean_reframed_path) if has_dive else [],
        "blur_applied": True,
    }

    all_beats_for_dedup = list(getattr(manifest, "depth_hero_beats", None) or active_depth_beats or ())
    behind_cues = _filter_streaming_behind_cues(mograph_cues, all_beats_for_dedup, look)
    burst_cues = [c for c in mograph_cues if c.layer in ("foreground", "interstitial")]

    clean_probe_fx = probe_media(clean_reframed_path)
    tl_cfg = getattr(manifest, "text_layout", None)
    hb = getattr(tl_cfg, "hook_bar", None) if tl_cfg is not None else None

    non_portrait_shots = [
        (float(s.start), float(s.end))
        for s in (manifest.shots or [])
        if s.layout in ("SPLIT", "SCREENCAST", "GAMING")
    ]
    orig_room_grade = look.room_grade.model_copy(update={"mode": "original"})

    with tempfile.TemporaryDirectory(prefix="clipu_4layer_") as td:
        td_path = Path(td)
        burst_inputs: list[str] = []
        burst_files: list[tuple[MographCue, Path]] = []
        for b_idx, bc in enumerate(burst_cues):
            mov_p = td_path / f"burst_{b_idx:02d}.mov"
            renderer.render_burst_clip(bc, mov_p, width=out_w, height=out_h, fps=out_fps, context=ctx)
            burst_files.append((bc, mov_p))

        comp_lines: list[str] = []
        cur_v = "0:v"
        if generate_thumbnails and thumbs_raw_dir is not None:
            if thumbs_raw_dir.exists():
                for stale in thumbs_raw_dir.glob("*.jpg"):
                    stale.unlink(missing_ok=True)
            thumbs_raw_dir.mkdir(parents=True, exist_ok=True)
            comp_lines.append("[0:v]split=2[v_stream][v_thumb]")
            comp_lines.append("[v_thumb]fps=1,format=yuvj420p[v_thumb_out]")
            cur_v = "v_stream"

        if look.camera_physics.enable_impact_shakes and behind_cues:
            shake_ts = [c.start for c in behind_cues[:4]]
            s_lines = build_damped_impact_shake_filter(
                cur_v,
                "v_shaken",
                shake_ts,
                out_w=out_w,
                out_h=out_h,
                fps=out_fps,
            )
            comp_lines.extend(s_lines)
            cur_v = "v_shaken"

        # Input 1 is clean_reframed_path (for audio); sparse burst clips start at input 2
        next_idx = 2
        for bc, mov_p in burst_files:
            burst_inputs.extend(["-i", str(mov_p)])
            b_lines, b_out = build_ffmpeg_burst_overlay_expr(
                next_idx,
                bc.start,
                bc.end,
                in_label=cur_v,
                out_label=f"v_b_{next_idx}",
            )
            comp_lines.extend(b_lines)
            cur_v = b_out
            next_idx += 1

        fx_inputs, next_idx, has_audio_fx = _append_wave3_fx_filters(
            lines=comp_lines,
            v_in_label=cur_v,
            v_out_label="v_fx",
            a_in_label="1:a" if clean_probe_fx.has_audio else None,
            a_out_label="afinal_fx",
            manifest=manifest,
            clip_dir=clip_dir,
            settings=settings,
            first_input_idx=next_idx,
            clip_dur=total_dur,
            out_fps=out_fps,
            out_w=out_w,
            out_h=out_h,
            has_audio=clean_probe_fx.has_audio,
            active_depth_beats=active_depth_beats,
        )
        esc_fg_ass = _escape_ffmpeg_filter_path(fg_ass_path)
        esc_fonts = _escape_ffmpeg_filter_path(eff_fonts_dir)
        comp_lines.append(f"[v_fx]ass={esc_fg_ass}:fontsdir={esc_fonts}:shaping=complex[v_ass]")

        emoji_inputs = _apply_emoji_overlays_fg(
            comp_lines,
            "v_ass",
            "v_pre_logo",
            emoji_items,
            first_input_idx=next_idx,
            out_w=out_w,
            out_h=out_h,
        )
        next_idx += len(emoji_items)
        logo_inputs = _apply_brand_logo_overlay(
            comp_lines,
            "v_pre_logo",
            "v_pre_wm",
            manifest=manifest,
            first_input_idx=next_idx,
            out_w=out_w,
            out_h=out_h,
        )
        next_idx += 1 if logo_inputs else 0
        wm_inputs = _apply_png_watermark_overlay(
            comp_lines,
            "v_pre_wm",
            "vfinal",
            is_wm=is_wm,
            first_input_idx=next_idx,
            settings=settings,
            hook_bar=hb,
            out_w=out_w,
            out_h=out_h,
        )

        fscript = td_path / "filter_4layer.txt"
        fscript.write_text(";\n".join(comp_lines), encoding="utf-8")
        audio_map_args = (
            ["-map", "[afinal_fx]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
            if has_audio_fx
            else (["-map", "1:a?", "-c:a", "copy"] if clean_probe_fx.has_audio else ["-an"])
        )

        last_err = ""
        for codec_name, codec_args in _encoder_candidates_for_hw(hw, profile):
            out_color_args = _broadcast_output_args(codec_args)
            cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{out_w}x{out_h}",
                "-r",
                f"{out_fps:.3f}",
                "-i",
                "-",
                "-i",
                str(clean_reframed_path),
                *burst_inputs,
                *fx_inputs,
                *emoji_inputs,
                *logo_inputs,
                *wm_inputs,
                "-filter_complex_script",
                str(fscript),
                "-map",
                "[vfinal]",
                *audio_map_args,
                "-t",
                f"{SAFE_RENDER_CEILING_SEC:.1f}",
                "-r",
                f"{out_fps:.3f}",
                "-threads",
                str(resolved_threads),
                *codec_args,
                *out_color_args,
                "-movflags",
                "+faststart+write_colr",
                str(output_mp4_path),
            ]
            if generate_thumbnails and thumbs_raw_dir is not None:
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

            stderr_log = td_path / "ffmpeg_4layer.log"
            in_container = av.open(str(clean_reframed_path))
            matte_container = av.open(str(matte_path)) if (matte_path is not None and matte_path.exists()) else None
            proc = None
            try:
                with open(stderr_log, "wb") as err_f:
                    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_f)
                    v_iter = in_container.decode(video=0)
                    m_iter = matte_container.decode(video=0) if matte_container is not None else None
                    white_alpha = np.full((out_h, out_w), 1.0, dtype=np.float32)

                    for f_idx, v_frame in enumerate(v_iter):
                        bgr = v_frame.to_ndarray(format="bgr24")
                        if bgr.shape[1] != out_w or bgr.shape[0] != out_h:
                            bgr = cv2.resize(bgr, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

                        if m_iter is not None:
                            try:
                                m_frame = next(m_iter)
                                alpha_u8 = m_frame.to_ndarray(format="gray")
                                alpha = alpha_u8.astype(np.float32) / 255.0
                            except StopIteration:
                                alpha = white_alpha
                        else:
                            alpha = white_alpha

                        t_sec = f_idx / max(1.0, float(out_fps or 30.0))
                        in_split_shot = any(s0 <= t_sec <= s1 for s0, s1 in non_portrait_shots)
                        mg_rgba: np.ndarray | None = None
                        if not in_split_shot:
                            for bc in behind_cues:
                                if bc.start <= t_sec <= bc.end:
                                    c_dur = max(0.1, bc.end - bc.start)
                                    c_total = max(1, int(round(c_dur * out_fps)))
                                    c_idx = max(0, min(c_total - 1, int(round((t_sec - bc.start) * out_fps))))
                                    mg_rgba = renderer.render_cue_frame(bc, c_idx, c_total, out_w, out_h, out_fps, context=ctx)
                                    break

                        comp_bgr = compose_4layer_studio_frame(
                            bgr,
                            alpha,
                            orig_room_grade if in_split_shot else look.room_grade,
                            midground_rgba=mg_rgba,
                            frame_idx=f_idx,
                        )
                        if any(bc.layer == "interstitial" and bc.start <= t_sec <= bc.end for bc in burst_cues):
                            comp_bgr = cv2.GaussianBlur(comp_bgr, (0, 0), sigmaX=17.0, sigmaY=17.0)
                        assert proc.stdin is not None
                        try:
                            proc.stdin.write(np.ascontiguousarray(comp_bgr, dtype=np.uint8).tobytes())
                        except BrokenPipeError:
                            break

                    if proc.stdin is not None:
                        proc.stdin.close()
                    ret = proc.wait(timeout=600)
            finally:
                in_container.close()
                if matte_container is not None:
                    matte_container.close()
                if proc is not None and proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)

            if ret == 0 and output_mp4_path.exists() and output_mp4_path.stat().st_size > 0:
                out_probe = probe_media(output_mp4_path)
                if out_probe.duration > HARD_MAX_CLIP_DURATION_SEC:
                    raise RuntimeError(
                        f"Rendered MP4 duration {out_probe.duration:.2f}s exceeded {HARD_MAX_CLIP_DURATION_SEC:.1f}s limit"
                    )
                manifest.metadata.encoder = codec_name
                manifest.depth_applied = bool(matte_path is not None and matte_path.exists())
                manifest.depth_fallback_reason = ""
                return codec_name

            last_err = stderr_log.read_text(encoding="utf-8", errors="replace").strip() if stderr_log.exists() else "unknown error"
            logger.warning("4-layer streaming render failed with %s (%s); trying fallback", codec_name, last_err)

        raise RuntimeError(f"Streaming 4-layer compositor failed: {last_err}")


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
    bake_upfront: bool = True,
) -> tuple[bool, str | None]:
    """Attempt depth hero matting + single-pass split=3/alphamerge FFmpeg composite.

    Returns (True, codec_name) on success, or (False, None) to gracefully fall back to standard render.
    """
    clip_dir = output_mp4_path.parent
    look_cfg, mograph_cues, needs_streaming = _extract_look_and_mograph(manifest)
    if (
        getattr(manifest, "depth_render_mode", "hero_only") == "front_only"
        or getattr(manifest, "depth_mode", "selective_burst") == "none"
        or look_cfg.matting_requirement == "none"
    ):
        manifest.depth_applied = False
        return False, None
    beats = _resolve_effective_depth_beats(manifest, total_dur)
    if not beats and not needs_streaming:
        return False, None
    if not beats and needs_streaming:
        beats = [
            DepthHeroBeat(
                text=str(c.params.get("text") or manifest.on_screen_hook or "HERO"),
                start_sec=c.start,
                end_sec=c.end,
                emphasis="hook",
            )
            for c in mograph_cues
            if c.layer == "behind_head"
        ] or [
            DepthHeroBeat(
                text=(manifest.on_screen_hook or manifest.hook_title or "FOCUS"),
                start_sec=0.0,
                end_sec=round(total_dur, 3),
                emphasis="hook",
            )
        ]

    effective_depth_mode = (
        "full_clip"
        if (
            look_cfg.matting_requirement == "full_behind"
            or getattr(manifest, "depth_render_mode", "hero_only") == "full_behind"
        )
        else ("selective_burst" if not bake_upfront else manifest.depth_mode)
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
    want_clean_thumbs = bool(generate_thumbnails and not bake_upfront)
    if want_clean_thumbs:
        if thumbs_raw_dir.exists():
            for stale in thumbs_raw_dir.glob("*.jpg"):
                stale.unlink(missing_ok=True)
        thumbs_raw_dir.mkdir(parents=True, exist_ok=True)
        reframed_fc = list(base_fg_lines) + [
            f"[{v_pre_ass}]split=2[v_clean_out][v_thumb]",
            "[v_thumb]fps=1,format=yuvj420p[v_thumb_out]",
            f"[{a_pre_loud}]{loudnorm_filter}[aclean]",
        ]
        clean_v_map = "[v_clean_out]"
    else:
        reframed_fc = list(base_fg_lines) + [f"[{a_pre_loud}]{loudnorm_filter}[aclean]"]
        clean_v_map = f"[{v_pre_ass}]"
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
        clean_v_map,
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
    if want_clean_thumbs:
        prep_cmd.extend(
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
        eff_choke = settings.matte_choke_px if manifest.matte_choke_px is None else int(manifest.matte_choke_px)
        eff_feather = settings.matte_feather_px if manifest.matte_feather_px is None else float(manifest.matte_feather_px)
        matte_path = clip_dir / "depth_matte.mp4"
        matte_target_beats = list(beats)
        if needs_streaming:
            for mc in mograph_cues:
                if mc.layer == "behind_head":
                    overlaps_existing = any(
                        min(float(mc.end), float(b.end_sec)) - max(float(mc.start), float(b.start_sec)) >= 0.2
                        for b in matte_target_beats
                    )
                    if not overlaps_existing:
                        matte_target_beats.append(
                            DepthHeroBeat(
                                text=str(mc.params.get("text") or mc.primitive),
                                start_sec=float(mc.start),
                                end_sec=float(mc.end),
                                emphasis="punchline",
                            )
                        )
        ok_stream, adjusted_beats, stream_err = _stream_depth_matte_to_mp4(
            clean_video_path=clean_reframed_path,
            matte_out_path=matte_path,
            fps=out_fps,
            out_w=out_w,
            out_h=out_h,
            beats=matte_target_beats,
            shots=shots,
            backend=backend,
            depth_mode=effective_depth_mode,
            hw=hw,
            choke_px=eff_choke,
            feather_px=eff_feather,
            threads=resolved_threads,
        )
        if not ok_stream:
            raise RuntimeError(stream_err or "Matting inference did not succeed")

        # Keep DepthHeroBeat occlusion state synced onto original hero word beats (exclude ambient gfx pseudobeats)
        orig_len = len(beats)
        adjusted_hero_beats = adjusted_beats[:orig_len]
        manifest.depth_hero_beats = adjusted_hero_beats
        _sync_depth_beats_to_text_layout(manifest, adjusted_hero_beats)
        active_depth_beats = [b for b in adjusted_hero_beats if not b.promote_to_front]
        streaming_behind_remaining = (
            _filter_streaming_behind_cues(mograph_cues, adjusted_hero_beats, look_cfg) if needs_streaming else []
        )
        if not active_depth_beats and not needs_streaming:
            logger.info(
                "All depth hero beats promoted to foreground for clip %s; using foreground compositor",
                manifest.clip_id,
            )
            matte_path.unlink(missing_ok=True)
            manifest.metadata.matting_backend = "fallback_foreground"
            manifest.depth_applied = False
            manifest.depth_fallback_reason = "all_beats_promoted"
            return False, None

        eff_intervals_src = (
            [[c.start, c.end] for c in streaming_behind_remaining]
            if (needs_streaming and streaming_behind_remaining)
            else [[b.start_sec, b.end_sec] for b in active_depth_beats]
        )
        if effective_depth_mode != "full_clip" and needs_streaming:
            for mc in streaming_behind_remaining:
                eff_intervals_src.append([float(mc.start), float(mc.end)])
        manifest.depth_matte_intervals = (
            [[0.0, round(total_dur, 3)]]
            if effective_depth_mode == "full_clip"
            else _merge_intervals(eff_intervals_src)
        )

        eff_fonts_dir = _prepare_effective_fonts_dir(manifest, clip_dir, settings)
        emoji_items = _resolve_valid_emoji_overlays(manifest, settings, clip_dur=total_dur)
        depth_ass_path = clip_dir / "depth_hero.ass"
        fg_ass_path = clip_dir / "foreground_captions.ass"
        generate_depth_hero_ass(manifest, depth_ass_path, beats=active_depth_beats)
        generate_ass_subtitles(
            manifest,
            fg_ass_path,
            remapped_words=remapped_words,
            watermark=is_wm,
            fonts_dir=eff_fonts_dir,
            include_depth_hero=False,
            promoted_beats=adjusted_beats,
        )

        if not bake_upfront:
            manifest.metadata.matting_backend = backend.backend_name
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
            return True, "preview_ready"

        if needs_streaming:
            codec_used = _render_streaming_4layer_master(
                manifest=manifest,
                clean_reframed_path=clean_reframed_path,
                matte_path=matte_path,
                output_mp4_path=output_mp4_path,
                fg_ass_path=fg_ass_path,
                eff_fonts_dir=eff_fonts_dir,
                settings=settings,
                hw=hw,
                profile=profile,
                resolved_threads=resolved_threads,
                out_w=out_w,
                out_h=out_h,
                out_fps=out_fps,
                total_dur=total_dur,
                is_wm=is_wm,
                active_depth_beats=active_depth_beats,
                emoji_items=emoji_items,
                generate_thumbnails=generate_thumbnails,
                thumbs_raw_dir=thumbs_raw_dir,
            )
            manifest.metadata.matting_backend = backend.backend_name
            proxy_path = clip_dir / "stacked_depth_proxy.mp4"
            _encode_stacked_depth_proxy(
                reframed_path=clean_reframed_path,
                matte_path=matte_path,
                proxy_path=proxy_path,
                out_fps=out_fps,
                threads=resolved_threads,
            )
            return True, codec_used

        esc_depth_ass = _escape_ffmpeg_filter_path(depth_ass_path)
        esc_fg_ass = _escape_ffmpeg_filter_path(fg_ass_path)
        esc_fonts = _escape_ffmpeg_filter_path(eff_fonts_dir)
        enable_expr = _build_overlay_enable_expr(active_depth_beats)

        clean_probe_fx = probe_media(clean_reframed_path)
        comp_lines: list[str] = [
            "[0:v]split=3[v_thumb][v_bg][v_fg_src]",
            "[v_thumb]fps=1,format=yuvj420p[v_thumb_out]" if generate_thumbnails else "[v_thumb]nullsink",
            f"[v_bg]ass={esc_depth_ass}:fontsdir={esc_fonts}:shaping=complex[v_bg_text]",
            "[v_fg_src]format=yuva420p[v_fg_fmt]",
            f"[1:v]scale={out_w}:{out_h},format=gray[v_matte]",
            "[v_fg_fmt][v_matte]alphamerge[v_fg_cutout]",
            f"[v_bg_text][v_fg_cutout]overlay=format=auto:enable='{enable_expr}'[v_depth]",
        ]
        fx_inputs, next_inp_idx, has_audio_fx = _append_wave3_fx_filters(
            lines=comp_lines,
            v_in_label="v_depth",
            v_out_label="v_depth_fx",
            a_in_label="0:a" if clean_probe_fx.has_audio else None,
            a_out_label="afinal_fx",
            manifest=manifest,
            clip_dir=clip_dir,
            settings=settings,
            first_input_idx=2,
            clip_dur=total_dur,
            out_fps=out_fps,
            out_w=out_w,
            out_h=out_h,
            has_audio=clean_probe_fx.has_audio,
            active_depth_beats=active_depth_beats,
        )
        comp_lines.append(
            f"[v_depth_fx]ass={esc_fg_ass}:fontsdir={esc_fonts}:shaping=complex[v_pre_emoji]"
        )
        emoji_inputs = _apply_emoji_overlays_fg(
            comp_lines, "v_pre_emoji", "v_pre_wm", emoji_items, first_input_idx=next_inp_idx, out_w=out_w, out_h=out_h
        )
        tl_d = getattr(manifest, "text_layout", None)
        wm_inputs = _apply_png_watermark_overlay(
            comp_lines,
            "v_pre_wm",
            "vfinal",
            is_wm=is_wm,
            first_input_idx=next_inp_idx + len(emoji_items),
            settings=settings,
            hook_bar=getattr(tl_d, "hook_bar", None) if tl_d is not None else None,
            out_w=out_w,
            out_h=out_h,
        )
        filter_script_path = clip_dir / "filter_complex.txt"
        filter_script_path.write_text(";\n".join(comp_lines), encoding="utf-8")

        if generate_thumbnails:
            if thumbs_raw_dir.exists():
                for stale in thumbs_raw_dir.glob("*.jpg"):
                    stale.unlink(missing_ok=True)
            thumbs_raw_dir.mkdir(parents=True, exist_ok=True)

        audio_map_args = (
            ["-map", "[afinal_fx]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
            if has_audio_fx
            else ["-map", "0:a?", "-c:a", "copy"]
        )
        last_err = ""
        for codec_name, codec_args in _encoder_candidates_for_hw(hw, profile):
            out_color_args = _broadcast_output_args(codec_args)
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
                *fx_inputs,
                *emoji_inputs,
                *wm_inputs,
                "-filter_complex_script",
                str(filter_script_path),
                "-map",
                "[vfinal]",
                *audio_map_args,
                "-t",
                f"{SAFE_RENDER_CEILING_SEC:.1f}",
                "-r",
                f"{out_fps:.3f}",
                "-threads",
                str(resolved_threads),
                *codec_args,
                *out_color_args,
                "-movflags",
                "+faststart+write_colr",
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
    bake_upfront: bool = True,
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

    # Optional Trim-by-Text & silence trimming
    trim_start = float(getattr(manifest.audio, "trim_start_sec", 0.0) or 0.0)
    trim_end = getattr(manifest.audio, "trim_end_sec", None)
    cut_ivs = list(getattr(manifest.audio, "cut_intervals", None) or [])
    has_text_trim = trim_start > 0.02 or (trim_end is not None and float(trim_end) < total_dur - 0.02) or bool(cut_ivs)

    keep_intervals: list[tuple[float, float]] = [(0.0, total_dur)]
    if has_text_trim:
        keep_intervals = _compute_trim_by_text_intervals(total_dur, trim_start, trim_end, cut_ivs)

    if manifest.audio.silence_trim_ms > 0:
        sil_intervals = _detect_nonsilent_intervals(
            source_clip_path,
            manifest.audio.silence_trim_ms,
            total_dur,
            fps,
        )
        keep_intervals = _intersect_interval_lists(keep_intervals, sil_intervals) or keep_intervals

    has_interval_trim = len(keep_intervals) > 1 or keep_intervals[0] != (0.0, total_dur)
    render_manifest = manifest
    remapped_words = manifest.captions.words
    if has_interval_trim:
        remapped_words = _filter_and_remap_words_for_trim(
            manifest.captions.words,
            keep_intervals,
            cut_intervals=cut_ivs,
            trim_start_sec=trim_start,
            trim_end_sec=trim_end,
        )
        render_manifest = _remap_text_layout_for_trim(
            manifest,
            keep_intervals,
            cut_intervals=cut_ivs,
            trim_start_sec=trim_start,
            trim_end_sec=trim_end,
        )

    is_wm = manifest.watermark if watermark is None else bool(watermark)
    manifest.watermark = is_wm
    render_manifest.watermark = is_wm

    # Pass 1: In-memory BS.1770 loudness gain + single-pass brickwall limiter (post-VAD / post-trim)
    try:
        gain_db = measure_gain_db_bs1770(
            source_clip_path,
            target_lufs=float(manifest.audio.target_lufs),
            keep_intervals=keep_intervals if has_interval_trim else None,
        )
        loudnorm_filter = build_single_pass_loudness_filter(gain_db)
    except ImportError:
        loud_stats = _measure_loudnorm(
            source_clip_path,
            manifest.audio.target_lufs,
            keep_intervals=keep_intervals if has_interval_trim else None,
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
    shots_all_rm = list(shots or [])
    tot_dur_rm = sum(max(0.0, float(s.end) - float(s.start)) for s in shots_all_rm)
    split_dur_rm = sum(max(0.0, float(s.end) - float(s.start)) for s in shots_all_rm if s.layout == "SPLIT")
    has_split_layout = bool(tot_dur_rm > 0.0 and (split_dur_rm / tot_dur_rm) > 0.5)
    look_cfg_rm, mograph_cues_rm, needs_streaming_rm = _extract_look_and_mograph(render_manifest)
    wants_depth_composite = bool(
        (template_spec.style.has_depth_hero or plan_has_depth or look_cfg_rm.matting_requirement in ("hero_only", "full_behind") and needs_streaming_rm)
        and manifest.has_headroom_portrait
        and not has_split_layout
        and getattr(manifest, "depth_render_mode", "hero_only") != "front_only"
    )
    if wants_depth_composite:
        depth_ok, _ = _try_depth_composited_render(
            manifest=render_manifest,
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
            bake_upfront=bake_upfront,
        )
        if render_manifest is not manifest:
            manifest.metadata = render_manifest.metadata
            manifest.depth_applied = render_manifest.depth_applied
            manifest.depth_fallback_reason = render_manifest.depth_fallback_reason
            manifest.depth_matte_intervals = render_manifest.depth_matte_intervals
            if render_manifest.depth_hero_beats:
                for orig_b in manifest.depth_hero_beats:
                    rm_match = next(
                        (
                            rb
                            for rb in render_manifest.depth_hero_beats
                            if (rb.text or "").strip().lower() == (orig_b.text or "").strip().lower()
                        ),
                        None,
                    )
                    if rm_match is not None:
                        orig_b.y_pos = rm_match.y_pos
                        orig_b.promote_to_front = bool(rm_match.promote_to_front)
                _sync_depth_beats_to_text_layout(manifest, manifest.depth_hero_beats)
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
            return (output_mp4_path.parent / "clean_reframed.mp4") if not bake_upfront else output_mp4_path
    else:
        manifest.metadata.matting_backend = "none"
        manifest.depth_applied = False
        if template_spec.style.has_depth_hero or plan_has_depth:
            manifest.depth_fallback_reason = (
                "front_only_mode"
                if getattr(manifest, "depth_render_mode", "hero_only") == "front_only"
                else "non_portrait_layout"
            )

    # Standard single-pass foreground render (or deferred clean-plate preview)
    eff_fonts_dir = _prepare_effective_fonts_dir(render_manifest, output_mp4_path.parent, settings)
    emoji_items = _resolve_valid_emoji_overlays(render_manifest, settings, clip_dur=total_dur)
    ass_path = output_mp4_path.parent / "clip.ass"
    generate_ass_subtitles(
        render_manifest,
        ass_path,
        remapped_words=remapped_words,
        watermark=is_wm,
        fonts_dir=eff_fonts_dir,
        include_depth_hero=True,
        promoted_beats=render_manifest.depth_hero_beats,
    )
    if not bake_upfront:
        clean_reframed_path = output_mp4_path.parent / "clean_reframed.mp4"
        reframed_script = output_mp4_path.parent / "reframed_filter.txt"
        preview_fc = list(fg_lines)
        if generate_thumbnails:
            if thumbs_raw_dir.exists():
                for stale in thumbs_raw_dir.glob("*.jpg"):
                    stale.unlink(missing_ok=True)
            thumbs_raw_dir.mkdir(parents=True, exist_ok=True)
            preview_fc.append(f"[{v_pre_ass}]split=2[v_clean_out][v_thumb]")
            preview_fc.append("[v_thumb]fps=1,format=yuvj420p[v_thumb_out]")
            clean_v_map = "[v_clean_out]"
        else:
            clean_v_map = f"[{v_pre_ass}]"
        preview_fc.append(f"[{a_pre_loud}]{loudnorm_filter}[aclean]")
        reframed_script.write_text(";\n".join(preview_fc), encoding="utf-8")
        preview_cmd = [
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
            clean_v_map,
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
        if generate_thumbnails:
            preview_cmd.extend(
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
        p_prev = subprocess.run(preview_cmd, capture_output=True, text=True, timeout=300)
        if p_prev.returncode != 0 or not clean_reframed_path.exists():
            raise RuntimeError(f"Preview clean-plate FFmpeg pass failed: {p_prev.stderr.strip()}")
        manifest.metadata.encoder = "preview_clean"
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
        return clean_reframed_path

    has_banner = (
        (manifest.show_hook_banner and bool((manifest.on_screen_hook or "").strip()))
        or (manifest.hook_title_enabled and bool((manifest.hook_title or "").strip()))
    )
    tl_cfg_render = getattr(render_manifest, "text_layout", None)
    has_prog_bar = bool(tl_cfg_render is not None and getattr(tl_cfg_render, "progress_bar_enabled", True))
    has_hook_bar = bool(tl_cfg_render is not None and getattr(tl_cfg_render, "hook_bar", None) and tl_cfg_render.hook_bar.enabled)
    need_ass = bool(manifest.captions.enabled or has_banner or has_hook_bar or has_prog_bar)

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

    if emit_clean_in_pass:
        fg_lines.append(f"[{a_pre_loud}]{loudnorm_filter},asplit=2[a_loud_fx][aclean]")
    else:
        fg_lines.append(f"[{a_pre_loud}]{loudnorm_filter}[a_loud_fx]")

    fx_inputs, next_inp_idx, has_audio_fx = _append_wave3_fx_filters(
        lines=fg_lines,
        v_in_label=v_burn_src,
        v_out_label="v_burn_fx",
        a_in_label="a_loud_fx" if clip_probe.has_audio else None,
        a_out_label="afinal",
        manifest=render_manifest,
        clip_dir=output_mp4_path.parent,
        settings=settings,
        first_input_idx=1,
        clip_dur=total_dur,
        out_fps=manifest.output_video.fps,
        out_w=out_w,
        out_h=out_h,
        has_audio=clip_probe.has_audio,
        active_depth_beats=render_manifest.depth_hero_beats,
    )
    if not has_audio_fx:
        fg_lines.append("[a_loud_fx]anull[afinal]")

    burst_inputs, next_inp_idx = _append_foreground_burst_overlays(
        fg_lines,
        "v_burn_fx",
        "v_burn_mograph",
        manifest=render_manifest,
        burst_dir=output_mp4_path.parent / "_fg_bursts",
        first_input_idx=next_inp_idx,
        out_w=out_w,
        out_h=out_h,
        out_fps=float(manifest.output_video.fps or 30.0),
        clean_reframed_path=clean_reframed_path if clean_reframed_path.exists() else source_clip_path,
    )

    if need_ass:
        esc_ass = _escape_ffmpeg_filter_path(ass_path)
        esc_fonts = _escape_ffmpeg_filter_path(eff_fonts_dir)
        fg_lines.append(
            f"[v_burn_mograph]ass={esc_ass}:fontsdir={esc_fonts}:shaping=complex[v_pre_emoji]"
        )
        emoji_inputs = _apply_emoji_overlays_fg(
            fg_lines, "v_pre_emoji", "v_pre_wm", emoji_items, first_input_idx=next_inp_idx, out_w=out_w, out_h=out_h
        )
    else:
        emoji_inputs = _apply_emoji_overlays_fg(
            fg_lines, "v_burn_mograph", "v_pre_wm", emoji_items, first_input_idx=next_inp_idx, out_w=out_w, out_h=out_h
        )
    wm_inputs = _apply_png_watermark_overlay(
        fg_lines,
        "v_pre_wm",
        "vfinal",
        is_wm=is_wm,
        first_input_idx=next_inp_idx + len(emoji_items),
        settings=settings,
        hook_bar=getattr(tl_cfg_render, "hook_bar", None) if tl_cfg_render is not None else None,
        out_w=out_w,
        out_h=out_h,
    )

    filter_complex = ";\n".join(fg_lines)
    filter_script_path = output_mp4_path.parent / "filter_complex.txt"
    filter_script_path.write_text(filter_complex, encoding="utf-8")

    encoder_candidates = _encoder_candidates_for_hw(hw, profile)

    last_err = ""
    for codec_name, codec_args in encoder_candidates:
        out_color_args = _broadcast_output_args(codec_args)
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(source_clip_path),
            *fx_inputs,
            *burst_inputs,
            *emoji_inputs,
            *wm_inputs,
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
            *out_color_args,
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-movflags",
            "+faststart+write_colr",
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
            return (output_mp4_path.parent / "clean_reframed.mp4") if not bake_upfront else output_mp4_path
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

    has_text_trim = bool(
        float(getattr(manifest.audio, "trim_start_sec", 0.0) or 0.0) > 0.02
        or getattr(manifest.audio, "trim_end_sec", None) is not None
        or getattr(manifest.audio, "cut_intervals", None)
    )

    if not clean_path.exists() or (has_text_trim and source_clip_path.exists()):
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
    _, mograph_cues_bake, needs_streaming_bake = _extract_look_and_mograph(manifest)
    wants_depth = bool(
        (
            active_behind
            or needs_streaming_bake
        )
        and (tpl_spec.style.has_depth_hero or plan_has_depth or bool(manifest.text_layout and manifest.text_layout.depth_beats) or needs_streaming_bake)
        and manifest.has_headroom_portrait
        and getattr(manifest, "depth_render_mode", "hero_only") != "front_only"
    )

    rematted_intervals: list[list[float]] = []
    matte_path = clip_dir / "depth_matte.mp4"
    eff_fonts_dir = _prepare_effective_fonts_dir(manifest, clip_dir, settings)
    emoji_items = _resolve_valid_emoji_overlays(manifest, settings, clip_dur=clip_dur)
    tl_bake = getattr(manifest, "text_layout", None)
    hb_bake = getattr(tl_bake, "hook_bar", None) if tl_bake is not None else None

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
                fonts_dir=eff_fonts_dir,
                include_depth_hero=False,
                promoted_beats=manifest.depth_hero_beats,
            )
            if needs_streaming_bake:
                _render_streaming_4layer_master(
                    manifest=manifest,
                    clean_reframed_path=clean_path,
                    matte_path=matte_path,
                    output_mp4_path=output_mp4_path,
                    fg_ass_path=fg_ass_path,
                    eff_fonts_dir=eff_fonts_dir,
                    settings=settings,
                    hw=hw,
                    profile=profile,
                    resolved_threads=resolved_threads,
                    out_w=out_w,
                    out_h=out_h,
                    out_fps=out_fps,
                    total_dur=clip_dur,
                    is_wm=is_wm,
                    active_depth_beats=active_behind,
                    emoji_items=emoji_items,
                )
                manifest.depth_applied = True
                manifest.depth_fallback_reason = ""
                return output_mp4_path, True, []
            esc_depth_ass = _escape_ffmpeg_filter_path(depth_ass_path)
            esc_fg_ass = _escape_ffmpeg_filter_path(fg_ass_path)
            esc_fonts = _escape_ffmpeg_filter_path(eff_fonts_dir)
            enable_expr = _build_overlay_enable_expr(active_behind)
            comp_lines = [
                "[0:v]split=2[v_bg][v_fg_src]",
                f"[v_bg]ass={esc_depth_ass}:fontsdir={esc_fonts}:shaping=complex[v_bg_text]",
                "[v_fg_src]format=yuva420p[v_fg_fmt]",
                f"[1:v]scale={out_w}:{out_h},format=gray[v_matte]",
                "[v_fg_fmt][v_matte]alphamerge[v_fg_cutout]",
                f"[v_bg_text][v_fg_cutout]overlay=format=auto:enable='{enable_expr}'[v_depth]",
            ]
            fx_inputs, next_inp_idx, has_audio_fx = _append_wave3_fx_filters(
                lines=comp_lines,
                v_in_label="v_depth",
                v_out_label="v_depth_fx",
                a_in_label="0:a" if clean_probe.has_audio else None,
                a_out_label="afinal_fx",
                manifest=manifest,
                clip_dir=clip_dir,
                settings=settings,
                first_input_idx=2,
                clip_dur=clip_dur,
                out_fps=out_fps,
                out_w=out_w,
                out_h=out_h,
                has_audio=clean_probe.has_audio,
                active_depth_beats=active_behind,
            )
            comp_lines.append(
                f"[v_depth_fx]ass={esc_fg_ass}:fontsdir={esc_fonts}:shaping=complex[v_pre_emoji]"
            )
            emoji_inputs = _apply_emoji_overlays_fg(
                comp_lines, "v_pre_emoji", "v_pre_wm", emoji_items, first_input_idx=next_inp_idx, out_w=out_w, out_h=out_h
            )
            wm_inputs = _apply_png_watermark_overlay(
                comp_lines,
                "v_pre_wm",
                "vfinal",
                is_wm=is_wm,
                first_input_idx=next_inp_idx + len(emoji_items),
                settings=settings,
                hook_bar=hb_bake,
                out_w=out_w,
                out_h=out_h,
            )
            fscript = clip_dir / "filter_complex_bake.txt"
            fscript.write_text(";\n".join(comp_lines), encoding="utf-8")
            audio_map_args = (
                ["-map", "[afinal_fx]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
                if has_audio_fx
                else ["-map", "0:a?", "-c:a", "copy"]
            )
            for codec_name, codec_args in _encoder_candidates_for_hw(hw, profile):
                out_color_args = _broadcast_output_args(codec_args)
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
                    *fx_inputs,
                    *emoji_inputs,
                    *wm_inputs,
                    "-filter_complex_script",
                    str(fscript),
                    "-map",
                    "[vfinal]",
                    *audio_map_args,
                    "-t",
                    f"{SAFE_RENDER_CEILING_SEC:.1f}",
                    "-r",
                    f"{out_fps:.3f}",
                    "-threads",
                    str(resolved_threads),
                    *codec_args,
                    *out_color_args,
                    "-movflags",
                    "+faststart+write_colr",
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
                eff_choke = settings.matte_choke_px if manifest.matte_choke_px is None else int(manifest.matte_choke_px)
                eff_feather = settings.matte_feather_px if manifest.matte_feather_px is None else float(manifest.matte_feather_px)
                shots = manifest.shots or [
                    ShotSpec(shot_id="s1", start=0.0, end=round(clip_dur, 3), layout="TRACK")
                ]
                beats_for_mat = active_behind if not matte_path.exists() else missing_beats
                merge_existing = matte_path if (matte_path.exists() and missing_beats and len(missing_beats) < len(active_behind)) else None
                ok_stream, adjusted_beats, stream_err = _stream_depth_matte_to_mp4(
                    clean_video_path=clean_path,
                    matte_out_path=matte_path,
                    fps=out_fps,
                    out_w=out_w,
                    out_h=out_h,
                    beats=beats_for_mat,
                    shots=shots,
                    backend=backend,
                    depth_mode=effective_depth_mode,
                    hw=hw,
                    choke_px=eff_choke,
                    feather_px=eff_feather,
                    threads=resolved_threads,
                    existing_matte_path=merge_existing,
                    merge_beats=missing_beats,
                )
                if not ok_stream:
                    raise RuntimeError(stream_err or "Incremental matting failed")
                rematted_intervals = uncovered_ivs if merge_existing is not None else _merge_intervals(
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
                    fonts_dir=eff_fonts_dir,
                    include_depth_hero=False,
                    promoted_beats=manifest.depth_hero_beats,
                )
                if needs_streaming_bake:
                    _render_streaming_4layer_master(
                        manifest=manifest,
                        clean_reframed_path=clean_path,
                        matte_path=matte_path,
                        output_mp4_path=output_mp4_path,
                        fg_ass_path=fg_ass_path,
                        eff_fonts_dir=eff_fonts_dir,
                        settings=settings,
                        hw=hw,
                        profile=profile,
                        resolved_threads=resolved_threads,
                        out_w=out_w,
                        out_h=out_h,
                        out_fps=out_fps,
                        total_dur=clip_dur,
                        is_wm=is_wm,
                        active_depth_beats=active_behind,
                        emoji_items=emoji_items,
                    )
                    manifest.metadata.matting_backend = backend.backend_name
                    manifest.depth_applied = True
                    manifest.depth_fallback_reason = ""
                    return output_mp4_path, True, rematted_intervals
                esc_depth_ass = _escape_ffmpeg_filter_path(depth_ass_path)
                esc_fg_ass = _escape_ffmpeg_filter_path(fg_ass_path)
                esc_fonts = _escape_ffmpeg_filter_path(eff_fonts_dir)
                enable_expr = _build_overlay_enable_expr(active_behind)
                comp_lines = [
                    "[0:v]split=2[v_bg][v_fg_src]",
                    f"[v_bg]ass={esc_depth_ass}:fontsdir={esc_fonts}:shaping=complex[v_bg_text]",
                    "[v_fg_src]format=yuva420p[v_fg_fmt]",
                    f"[1:v]scale={out_w}:{out_h},format=gray[v_matte]",
                    "[v_fg_fmt][v_matte]alphamerge[v_fg_cutout]",
                    f"[v_bg_text][v_fg_cutout]overlay=format=auto:enable='{enable_expr}'[v_depth]",
                ]
                fx_inputs, next_inp_idx, has_audio_fx = _append_wave3_fx_filters(
                    lines=comp_lines,
                    v_in_label="v_depth",
                    v_out_label="v_depth_fx",
                    a_in_label="0:a" if clean_probe.has_audio else None,
                    a_out_label="afinal_fx",
                    manifest=manifest,
                    clip_dir=clip_dir,
                    settings=settings,
                    first_input_idx=2,
                    clip_dur=clip_dur,
                    out_fps=out_fps,
                    out_w=out_w,
                    out_h=out_h,
                    has_audio=clean_probe.has_audio,
                    active_depth_beats=active_behind,
                )
                comp_lines.append(
                    f"[v_depth_fx]ass={esc_fg_ass}:fontsdir={esc_fonts}:shaping=complex[v_pre_emoji]"
                )
                emoji_inputs = _apply_emoji_overlays_fg(
                    comp_lines, "v_pre_emoji", "v_pre_wm", emoji_items, first_input_idx=next_inp_idx, out_w=out_w, out_h=out_h
                )
                wm_inputs = _apply_png_watermark_overlay(
                    comp_lines,
                    "v_pre_wm",
                    "vfinal",
                    is_wm=is_wm,
                    first_input_idx=next_inp_idx + len(emoji_items),
                    settings=settings,
                    hook_bar=hb_bake,
                    out_w=out_w,
                    out_h=out_h,
                )
                fscript = clip_dir / "filter_complex_bake.txt"
                fscript.write_text(";\n".join(comp_lines), encoding="utf-8")
                audio_map_args = (
                    ["-map", "[afinal_fx]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
                    if has_audio_fx
                    else ["-map", "0:a?", "-c:a", "copy"]
                )
                for codec_name, codec_args in _encoder_candidates_for_hw(hw, profile):
                    out_color_args = _broadcast_output_args(codec_args)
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
                        *fx_inputs,
                        *emoji_inputs,
                        *wm_inputs,
                        "-filter_complex_script",
                        str(fscript),
                        "-map",
                        "[vfinal]",
                        *audio_map_args,
                        "-t",
                        f"{SAFE_RENDER_CEILING_SEC:.1f}",
                        "-r",
                        f"{out_fps:.3f}",
                        "-threads",
                        str(resolved_threads),
                        *codec_args,
                        *out_color_args,
                        "-movflags",
                        "+faststart+write_colr",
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
        fonts_dir=eff_fonts_dir,
        include_depth_hero=True,
        promoted_beats=manifest.depth_hero_beats,
    )
    esc_ass = _escape_ffmpeg_filter_path(ass_path)
    esc_fonts = _escape_ffmpeg_filter_path(eff_fonts_dir)

    last_err = ""
    fg_bake_lines: list[str] = []
    fx_inputs, next_inp_idx, has_audio_fx = _append_wave3_fx_filters(
        lines=fg_bake_lines,
        v_in_label="0:v",
        v_out_label="v_bake_fx",
        a_in_label="0:a" if clean_probe.has_audio else None,
        a_out_label="afinal_fx",
        manifest=manifest,
        clip_dir=clip_dir,
        settings=settings,
        first_input_idx=1,
        clip_dur=clip_dur,
        out_fps=out_fps,
        out_w=out_w,
        out_h=out_h,
        has_audio=clean_probe.has_audio,
        active_depth_beats=manifest.depth_hero_beats,
    )
    burst_bake_inputs, next_inp_idx = _append_foreground_burst_overlays(
        fg_bake_lines,
        "v_bake_fx",
        "v_bake_mograph",
        manifest=manifest,
        burst_dir=clip_dir / "_fg_bursts_bake",
        first_input_idx=next_inp_idx,
        out_w=out_w,
        out_h=out_h,
        out_fps=out_fps,
        clean_reframed_path=clean_path,
    )
    use_complex_fg_bake = bool(emoji_items or fx_inputs or burst_bake_inputs or has_audio_fx or is_wm)
    if use_complex_fg_bake:
        fg_bake_lines.append(f"[v_bake_mograph]ass={esc_ass}:fontsdir={esc_fonts}:shaping=complex[v_pre_emoji]")
        emoji_inputs = _apply_emoji_overlays_fg(
            fg_bake_lines, "v_pre_emoji", "v_pre_wm", emoji_items, first_input_idx=next_inp_idx, out_w=out_w, out_h=out_h
        )
        wm_inputs = _apply_png_watermark_overlay(
            fg_bake_lines,
            "v_pre_wm",
            "vfinal",
            is_wm=is_wm,
            first_input_idx=next_inp_idx + len(emoji_items),
            settings=settings,
            hook_bar=hb_bake,
            out_w=out_w,
            out_h=out_h,
        )
        fg_bake_script = clip_dir / "filter_complex_fg_bake.txt"
        fg_bake_script.write_text(";\n".join(fg_bake_lines), encoding="utf-8")
        audio_map_args = (
            ["-map", "[afinal_fx]", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
            if has_audio_fx
            else ["-map", "0:a?", "-c:a", "copy"]
        )
        for codec_name, codec_args in _encoder_candidates_for_hw(hw, profile):
            out_color_args = _broadcast_output_args(codec_args)
            cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(clean_path),
                *fx_inputs,
                *burst_bake_inputs,
                *emoji_inputs,
                *wm_inputs,
                "-filter_complex_script",
                str(fg_bake_script),
                "-map",
                "[vfinal]",
                *audio_map_args,
                "-t",
                f"{SAFE_RENDER_CEILING_SEC:.1f}",
                "-r",
                f"{out_fps:.3f}",
                "-threads",
                str(resolved_threads),
                *codec_args,
                *out_color_args,
                "-movflags",
                "+faststart+write_colr",
                str(output_mp4_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if proc.returncode == 0 and output_mp4_path.exists():
                manifest.metadata.encoder = codec_name
                if not wants_depth:
                    manifest.depth_applied = False
                return output_mp4_path, True, rematted_intervals
            last_err = proc.stderr.strip()
    else:
        vf_arg = f"ass={esc_ass}:fontsdir={esc_fonts}:shaping=complex,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
        for codec_name, codec_args in _encoder_candidates_for_hw(hw, profile):
            out_color_args = _broadcast_output_args(codec_args)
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
                *out_color_args,
                "-c:a",
                "copy",
                "-movflags",
                "+faststart+write_colr",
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
