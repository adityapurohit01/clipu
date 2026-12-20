"""Sprint 3: Pro Editor NLE Round-Trip Kit Exporter (_clean.mp4 + _luma_matte.mp4 + .srt + .ass + NLE_GUIDE.txt)."""

from __future__ import annotations

import copy
import json
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np
import pysubs2

from backend.config import Settings, get_settings
from worker.captions import (
    _apply_case_transform,
    generate_ass_subtitles,
    generate_depth_hero_ass,
    group_words_into_lines,
    normalize_nfc,
)
from worker.hardware import HardwareProfile, detect_hardware_profile
from worker.ingest import probe_media
from worker.manifest import ClipManifest
from worker.matte_stabilizer import (
    _apply_choke_feather_fullrange,
    _warp_alpha_by_flow,
    fast_guided_filter,
    is_hard_shot_cut,
    resolve_dis_flow_size,
)
from worker.matting import MattingBackend, get_matting_backend, select_matting_backend

_ORIG_SELECT_MATTING_BACKEND = select_matting_backend
from worker.nle_timeline import write_nle_timeline_files
from worker.renderer import (
    _resolve_effective_depth_beats,
    render_clip_from_manifest,
)
from worker.templates import resolve_template_for_clip

logger = logging.getLogger(__name__)

_ASS_TAG_RE = re.compile(r"\{[^}]*\}")
_DRAWING_RE = re.compile(r"\\p[1-9]\d*")


@dataclass
class NleKitArtifacts:
    clean_mp4: Path
    luma_matte_mp4: Path
    captions_srt: Path
    captions_ass: Path
    depth_hero_ass: Path
    guide_txt: Path
    matting_backend: str
    otio_path: Path | None = None
    premiere_xml_path: Path | None = None
    fcpxml_path: Path | None = None


def strip_ass_tags_and_drawings(text: str) -> str:
    """Remove all ASS override tags {...} and \\p1 vector drawing blocks cleanly."""
    if not text or _DRAWING_RE.search(text):
        return ""
    cleaned = _ASS_TAG_RE.sub("", text)
    cleaned = cleaned.replace(r"\N", " ").replace(r"\n", " ").replace(r"\h", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def build_clean_srt_from_manifest(manifest: ClipManifest, output_path: Path) -> Path:
    """Generate clean UTF-8 SubRip (.srt) via pysubs2 with all \\p1 vector drawings & ASS tags stripped."""
    template = resolve_template_for_clip(
        manifest.captions.template_id,
        manifest.captions.preset,
        manifest.captions.template_overrides or {},
    )
    subs = pysubs2.SSAFile()
    words = manifest.captions.words or []
    lines = group_words_into_lines(words, max_words_per_line=max(2, min(5, template.max_words_per_line)))
    for line in lines:
        if not line:
            continue
        raw_text = " ".join(_apply_case_transform(normalize_nfc(w.word), template.case_transform) for w in line)
        clean_text = strip_ass_tags_and_drawings(raw_text)
        if not clean_text:
            continue
        start_ms = int(round(max(0.0, line[0].start) * 1000))
        end_ms = int(round(max(line[0].start + 0.1, line[-1].end) * 1000))
        subs.events.append(pysubs2.SSAEvent(start=start_ms, end=end_ms, text=clean_text))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(subs.to_string("srt"), encoding="utf-8")
    return output_path


def build_nle_guide_txt(slug: str, fps: float) -> str:
    """Return concise 3-step NLE luma matte & subtitle compositing setup instructions."""
    return (
        f"Clipu Pro NLE Round-Trip Kit — {slug} ({fps:.2f} fps, 1080x1920)\n"
        "=====================================================================\n\n"
        "Files included:\n"
        f"- {slug}_clean.mp4       : Clean 1080x1920 reframed plate (-14 LUFS audio, no text/watermark)\n"
        f"- {slug}_luma_matte.mp4  : Full-range 8-bit grayscale matte (exact frame match)\n"
        f"- {slug}_captions.srt    : Clean UTF-8 subtitles (import directly on V4+)\n"
        f"- {slug}_captions.ass    : Styled ASS subtitle script\n"
        f"- {slug}_depth_hero.ass  : Hero depth word timing & scale script\n"
        f"- {slug}.otio            : OpenTimelineIO native JSON timeline\n"
        f"- {slug}_premiere.xml    : Adobe Premiere Pro / FCP7 XML sequence\n"
        f"- {slug}.fcpxml          : Apple Final Cut Pro / DaVinci Resolve FCPXML\n\n"
        "1. Adobe Premiere Pro (Track Matte Key)\n"
        "   Step 1: Place clean.mp4 on V1, your Text/Graphic on V2, clean.mp4 copy on V3, luma_matte.mp4 on V4.\n"
        "   Step 2: Apply Video Effects -> Keying -> Track Matte Key to V3 (clean.mp4 top copy).\n"
        "   Step 3: Set Matte = Video 4 and Composite Using = Matte Luma.\n\n"
        "2. DaVinci Resolve (Full Data Levels + Alpha Matte)\n"
        "   Step 1: Right-click luma_matte.mp4 -> Clip Attributes -> Video -> Data Levels = Full.\n"
        "   Step 2: Stack clean.mp4 (V1), Title/Text (V2), clean.mp4 copy (V3), luma_matte.mp4 (V4).\n"
        "   Step 3: In Color/Fusion on V3, wire luma_matte.mp4 luminance into the node Alpha Input (or Set Matte).\n\n"
        "3. Adobe After Effects (Luma Matte)\n"
        "   Step 1: Layer order top-to-bottom: luma_matte.mp4 -> clean.mp4 (foreground) -> Text -> clean.mp4 (BG).\n"
        "   Step 2: On the foreground clean.mp4 layer, set Track Matte = Luma Matte referencing luma_matte.mp4.\n"
        "   Step 3: Keep Interpret Footage -> Color Management -> Preserve RGB / Full Range checked on matte.\n"
    )


def _count_video_frames_ffprobe(mp4_path: Path) -> int:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "json",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        try:
            data = json.loads(proc.stdout)
            streams = data.get("streams") or []
            if streams and streams[0].get("nb_read_frames"):
                return int(streams[0]["nb_read_frames"])
        except Exception:
            pass
    return 0


def _normalize_intervals(intervals: Sequence[Sequence[float]], total_dur: float) -> list[tuple[float, float]]:
    cleaned: list[tuple[float, float]] = []
    for iv in intervals or ():
        if len(iv) < 2:
            continue
        s = max(0.0, min(total_dur, float(iv[0])))
        e = max(0.0, min(total_dur, float(iv[1])))
        if e > s + 0.02:
            cleaned.append((s, e))
    if not cleaned:
        return []
    cleaned.sort(key=lambda x: x[0])
    merged: list[tuple[float, float]] = [cleaned[0]]
    for s, e in cleaned[1:]:
        if s <= merged[-1][1] + 0.08:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _is_full_coverage(covered: Sequence[tuple[float, float]], total_dur: float) -> bool:
    if not covered or total_dur <= 0.2:
        return False
    return (
        covered[0][0] <= 0.15
        and covered[-1][1] >= (total_dur - 0.15)
        and sum(e - s for s, e in covered) >= (total_dur - 0.25)
    )


def _stream_nle_luma_matte_mp4(
    *,
    clean_mp4: Path,
    luma_matte_mp4: Path,
    backend: MattingBackend,
    manifest: ClipManifest,
    fps: float,
    out_w: int,
    out_h: int,
    threads: int,
    choke_px: int,
    feather_px: float,
    batch_size: int = 16,
    progress_cb: Callable[[int, str], None] | None = None,
    existing_matte_path: Path | None = None,
    covered_intervals: Sequence[tuple[float, float]] = (),
) -> int:
    """Stream clean_mp4 in bounded batches (16-24 frames), stabilize matte, and pipe raw gray frames to FFmpeg."""
    cap = cv2.VideoCapture(str(clean_mp4))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open clean plate for streaming matte: {clean_mp4}")

    total_est = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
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
        "pipe:0",
        "-threads",
        str(max(1, threads)),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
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
        "-movflags",
        "+faststart",
        str(luma_matte_mp4),
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    dis_flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    flow_w, flow_h = resolve_dis_flow_size(out_w, out_h)
    shot_cut_frames: set[int] = set()
    if manifest.shots:
        for s in manifest.shots[1:]:
            shot_cut_frames.add(max(0, int(round(s.start * max(1.0, fps)))))

    prev_small_bgr: np.ndarray | None = None
    prev_flow_gray: np.ndarray | None = None
    prev_alpha_model: np.ndarray | None = None
    frames_written = 0
    safe_batch = max(8, min(32, int(batch_size)))
    safe_fps = max(1.0, float(fps or 30.0))
    use_existing = bool(existing_matte_path and existing_matte_path.exists() and covered_intervals)
    existing_cap = cv2.VideoCapture(str(existing_matte_path)) if use_existing else None

    def _is_frame_covered(frame_idx: int) -> bool:
        if not covered_intervals:
            return False
        t_sec = frame_idx / safe_fps
        return any((s - 0.04) <= t_sec <= (e + 0.04) for s, e in covered_intervals)

    def _write_matte_u8(u8: np.ndarray) -> None:
        nonlocal frames_written
        if proc.stdin is None:
            raise RuntimeError("FFmpeg matte pipe closed unexpectedly")
        proc.stdin.write(np.ascontiguousarray(u8, dtype=np.uint8).tobytes())
        frames_written += 1

    def _process_batch(batch_bgr: list[np.ndarray]) -> None:
        nonlocal prev_small_bgr, prev_flow_gray, prev_alpha_model
        if not batch_bgr:
            return
        alphas = (
            [backend.predict_alpha(batch_bgr[0])]
            if len(batch_bgr) == 1
            else backend.predict_burst(batch_bgr)
        )
        if len(alphas) != len(batch_bgr):
            raise RuntimeError(f"Matting batch mismatch: {len(alphas)} alphas vs {len(batch_bgr)} frames")

        for frame, raw_alpha in zip(batch_bgr, alphas):
            if frame.shape[1] != out_w or frame.shape[0] != out_h:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

            small_bgr = cv2.resize(frame, (192, 340), interpolation=cv2.INTER_AREA)
            flow_gray = cv2.cvtColor(
                cv2.resize(frame, (flow_w, flow_h), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            )

            hard_reset = frames_written in shot_cut_frames
            if not hard_reset and prev_small_bgr is not None:
                hard_reset = is_hard_shot_cut(prev_small_bgr, small_bgr)

            if hard_reset:
                prev_alpha_model = None
                prev_flow_gray = None

            alpha_raw = np.clip(raw_alpha.astype(np.float32), 0.0, 1.0)
            if prev_alpha_model is not None and prev_flow_gray is not None:
                if prev_alpha_model.shape[:2] != alpha_raw.shape[:2]:
                    prev_alpha_model = cv2.resize(
                        prev_alpha_model,
                        (alpha_raw.shape[1], alpha_raw.shape[0]),
                        interpolation=cv2.INTER_LINEAR,
                    )
                warped_prev, blend_w = _warp_alpha_by_flow(
                    prev_alpha_model,
                    prev_flow_gray,
                    flow_gray,
                    dis_flow,
                    flow_size=(flow_w, flow_h),
                )
                if blend_w.shape[:2] != alpha_raw.shape[:2]:
                    blend_w = cv2.resize(
                        blend_w,
                        (alpha_raw.shape[1], alpha_raw.shape[0]),
                        interpolation=cv2.INTER_LINEAR,
                    )
                alpha_ema = np.clip(blend_w * alpha_raw + (1.0 - blend_w) * warped_prev, 0.0, 1.0)
            else:
                alpha_ema = alpha_raw

            prev_alpha_model = alpha_ema
            prev_small_bgr = small_bgr
            prev_flow_gray = flow_gray

            alpha_refined = fast_guided_filter(frame, alpha_ema, radius=4, eps=1e-4, subsample=2)
            matte_u8 = _apply_choke_feather_fullrange(
                alpha_refined,
                choke_px=choke_px,
                feather_px=feather_px,
            )
            _write_matte_u8(matte_u8)

        if progress_cb is not None:
            pct = min(88, 12 + int(round((frames_written / max(1, total_est)) * 74)))
            progress_cb(pct, "matting")

    try:
        batch: list[np.ndarray] = []
        src_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            reused_frame = False
            if existing_cap is not None and existing_cap.isOpened():
                ok_ex, ex_f = existing_cap.read()
                if ok_ex and ex_f is not None and _is_frame_covered(src_idx):
                    if batch:
                        _process_batch(batch)
                        batch = []
                    gray_ex = cv2.cvtColor(ex_f, cv2.COLOR_BGR2GRAY)
                    if gray_ex.shape[:2] != (out_h, out_w):
                        gray_ex = cv2.resize(gray_ex, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
                    _write_matte_u8(gray_ex)
                    prev_alpha_model = None
                    prev_small_bgr = None
                    prev_flow_gray = None
                    reused_frame = True
                    if progress_cb is not None and (frames_written % max(1, safe_batch) == 0):
                        pct = min(88, 12 + int(round((frames_written / max(1, total_est)) * 74)))
                        progress_cb(pct, "matting")
            if not reused_frame:
                batch.append(frame)
                if len(batch) >= safe_batch:
                    _process_batch(batch)
                    batch = []
            src_idx += 1
        if batch:
            _process_batch(batch)
            batch = []

        if frames_written == 0:
            raise RuntimeError("Clean plate yielded 0 frames for luma matte generation")

        if proc.stdin is not None:
            proc.stdin.close()
            proc.stdin = None
        _, stderr_bytes = proc.communicate(timeout=300)
        if proc.returncode != 0 or not luma_matte_mp4.exists():
            err_msg = stderr_bytes.decode("utf-8", errors="replace").strip() if stderr_bytes else "unknown error"
            raise RuntimeError(f"NLE luma matte encode failed: {err_msg}")
    except Exception:
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)
        luma_matte_mp4.unlink(missing_ok=True)
        raise
    finally:
        cap.release()
        if existing_cap is not None:
            existing_cap.release()

    return frames_written


def generate_nle_kit_for_clip(
    *,
    manifest: ClipManifest,
    source_clip_path: Path,
    clip_dir: Path,
    slug: str,
    settings: Settings | None = None,
    matting_backend: MattingBackend | None = None,
    hw: HardwareProfile | None = None,
    progress_cb: Callable[[int, str], None] | None = None,
) -> NleKitArtifacts:
    """Generate clean plate MP4, streaming full-range luma matte MP4, clean .srt, .ass, timelines, and guide."""
    cfg = settings or get_settings()
    hw_prof = hw or detect_hardware_profile(cfg)
    clip_dir.mkdir(parents=True, exist_ok=True)

    clean_reframed_path = clip_dir / "clean_reframed.mp4"
    clean_mp4 = clip_dir / f"{slug}_clean.mp4"
    luma_matte_mp4 = clip_dir / f"{slug}_luma_matte.mp4"
    captions_srt = clip_dir / f"{slug}_captions.srt"
    captions_ass = clip_dir / f"{slug}_captions.ass"
    depth_hero_ass = clip_dir / f"{slug}_depth_hero.ass"
    guide_txt = clip_dir / "NLE_GUIDE.txt"

    if progress_cb is not None:
        progress_cb(5, "preparing_clean_plate")

    # 1. Reuse clean_reframed.mp4 if already present; else render clean 1080x1920 plate
    reused_clean = False
    if clean_reframed_path.exists() and clean_reframed_path.stat().st_size > 1024:
        try:
            cp = probe_media(clean_reframed_path)
            if cp.duration > 0.2:
                if clean_reframed_path.resolve() != clean_mp4.resolve():
                    shutil.copy2(clean_reframed_path, clean_mp4)
                reused_clean = True
        except Exception:
            reused_clean = False

    if not reused_clean:
        if not source_clip_path.exists():
            raise FileNotFoundError(f"Source clip missing for NLE kit export: {source_clip_path}")
        clean_manifest = copy.deepcopy(manifest)
        clean_manifest.captions.enabled = False
        clean_manifest.show_hook_banner = False
        clean_manifest.hook_title_enabled = False
        clean_manifest.watermark = False
        clean_manifest.depth_render_mode = "front_only"
        render_clip_from_manifest(
            manifest=clean_manifest,
            source_clip_path=source_clip_path,
            output_mp4_path=clean_mp4,
            settings=cfg,
            generate_thumbnails=False,
            watermark=False,
            ffmpeg_threads=hw_prof.ffmpeg_threads_per_worker,
        )

    clean_probe = probe_media(clean_mp4)
    total_dur = max(0.5, float(clean_probe.duration or max((s.end for s in manifest.shots), default=1.0)))
    out_w = manifest.output_video.width
    out_h = manifest.output_video.height
    out_fps = manifest.output_video.fps or clean_probe.fps or 30.0

    # 2. Zero-Re-Matting Matte Reuse when depth_matte.mp4 already covers 100% (or partial intervals)
    clean_frames = _count_video_frames_ffprobe(clean_mp4)
    existing_matte_path = clip_dir / "depth_matte.mp4"
    covered_intervals = _normalize_intervals(manifest.depth_matte_intervals or [], total_dur)
    if manifest.depth_mode == "full_clip" and existing_matte_path.exists() and not covered_intervals:
        covered_intervals = [(0.0, total_dur)]

    existing_matte_frames = (
        _count_video_frames_ffprobe(existing_matte_path)
        if existing_matte_path.exists() and existing_matte_path.stat().st_size > 1024
        else 0
    )
    frame_parity_ok = (
        existing_matte_frames > 0
        and (clean_frames == 0 or existing_matte_frames == clean_frames)
    )

    if matting_backend is not None:
        backend = matting_backend
    elif select_matting_backend is not _ORIG_SELECT_MATTING_BACKEND:
        backend = select_matting_backend(
            hw=hw_prof,
            settings=cfg,
            depth_mode="full_clip",
        )
    else:
        backend = get_matting_backend(
            hw=hw_prof,
            settings=cfg,
            depth_mode="full_clip",
        )

    if frame_parity_ok and _is_full_coverage(covered_intervals, total_dur):
        if progress_cb is not None:
            progress_cb(65, "reusing_existing_matte")
        if existing_matte_path.resolve() != luma_matte_mp4.resolve():
            shutil.copy2(existing_matte_path, luma_matte_mp4)
        frames_written = existing_matte_frames
        logger.info("NLE Kit reused full depth_matte.mp4 (%d frames) with 0s re-matting", frames_written)
    else:
        if matting_backend is None and not backend.is_available():
            raise RuntimeError(
                f"Portrait matting weights unavailable for {backend.backend_name}; cannot generate NLE luma matte."
            )

        eff_choke = cfg.matte_choke_px if manifest.matte_choke_px is None else int(manifest.matte_choke_px)
        eff_feather = cfg.matte_feather_px if manifest.matte_feather_px is None else float(manifest.matte_feather_px)
        stream_batch = min(24, max(16, int(getattr(hw_prof, "vision_batch_size", 16) or 16)))

        partial_reuse_intervals = covered_intervals if (frame_parity_ok and covered_intervals) else ()
        frames_written = _stream_nle_luma_matte_mp4(
            clean_mp4=clean_mp4,
            luma_matte_mp4=luma_matte_mp4,
            backend=backend,
            manifest=manifest,
            fps=out_fps,
            out_w=out_w,
            out_h=out_h,
            threads=hw_prof.ffmpeg_threads_per_worker,
            choke_px=eff_choke,
            feather_px=eff_feather,
            batch_size=stream_batch,
            progress_cb=progress_cb,
            existing_matte_path=existing_matte_path if partial_reuse_intervals else None,
            covered_intervals=partial_reuse_intervals,
        )

    matte_frames = _count_video_frames_ffprobe(luma_matte_mp4)
    if clean_frames > 0 and matte_frames > 0 and clean_frames != matte_frames:
        raise RuntimeError(f"Matte frame count mismatch: {matte_frames} vs clean plate {clean_frames}")
    if matte_frames > 0 and matte_frames != frames_written:
        raise RuntimeError(f"Encoded matte frame mismatch: {matte_frames} vs written {frames_written}")

    if progress_cb is not None:
        progress_cb(92, "packaging_timelines")

    # 3. Clean .srt + .ass files + NLE setup guide + native timelines
    build_clean_srt_from_manifest(manifest, captions_srt)
    generate_ass_subtitles(
        manifest,
        captions_ass,
        watermark=False,
        fonts_dir=cfg.assets_fonts_dir,
        include_depth_hero=False,
        promoted_beats=[],
    )
    beats = _resolve_effective_depth_beats(manifest, total_dur)
    generate_depth_hero_ass(manifest, depth_hero_ass, beats=beats)
    guide_txt.write_text(build_nle_guide_txt(slug, out_fps), encoding="utf-8")
    otio_path, premiere_xml_path, fcpxml_path = write_nle_timeline_files(
        manifest=manifest,
        clip_dir=clip_dir,
        slug=slug,
        duration_sec=total_dur,
        fps=out_fps,
        clean_mp4_name=clean_mp4.name,
        luma_matte_mp4_name=luma_matte_mp4.name,
    )

    if progress_cb is not None:
        progress_cb(100, "ready")

    return NleKitArtifacts(
        clean_mp4=clean_mp4,
        luma_matte_mp4=luma_matte_mp4,
        captions_srt=captions_srt,
        captions_ass=captions_ass,
        depth_hero_ass=depth_hero_ass,
        guide_txt=guide_txt,
        matting_backend=backend.backend_name,
        otio_path=otio_path,
        premiere_xml_path=premiere_xml_path,
        fcpxml_path=fcpxml_path,
    )
