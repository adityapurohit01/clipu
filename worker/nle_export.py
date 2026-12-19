"""Sprint 3: Pro Editor NLE Round-Trip Kit Exporter (_clean.mp4 + _luma_matte.mp4 + .srt + .ass + NLE_GUIDE.txt)."""

from __future__ import annotations

import copy
import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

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
from worker.matte_stabilizer import stabilize_matte_sequence
from worker.matting import MattingBackend, get_matting_backend, run_selective_matting, select_matting_backend

_ORIG_SELECT_MATTING_BACKEND = select_matting_backend
from worker.nle_timeline import write_nle_timeline_files
from worker.renderer import (
    _read_video_frames_bgr,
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


def _encode_nle_luma_matte_mp4(
    mattes_uint8: Sequence[np.ndarray],
    output_path: Path,
    fps: float,
    out_w: int,
    out_h: int,
    threads: int,
) -> Path:
    if not mattes_uint8:
        raise ValueError("Cannot encode empty luma matte sequence")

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
        str(output_path),
    ]
    payload = b"".join(np.ascontiguousarray(m, dtype=np.uint8).tobytes() for m in mattes_uint8)
    proc = subprocess.run(cmd, input=payload, capture_output=True, timeout=300)
    if proc.returncode != 0 or not output_path.exists():
        err = proc.stderr.decode("utf-8", errors="replace").strip() if proc.stderr else "unknown error"
        raise RuntimeError(f"NLE luma matte encode failed: {err}")
    return output_path


def generate_nle_kit_for_clip(
    *,
    manifest: ClipManifest,
    source_clip_path: Path,
    clip_dir: Path,
    slug: str,
    settings: Settings | None = None,
    matting_backend: MattingBackend | None = None,
    hw: HardwareProfile | None = None,
) -> NleKitArtifacts:
    """Generate clean plate MP4, full-clip full-range luma matte MP4, clean .srt, .ass files, and NLE_GUIDE.txt."""
    cfg = settings or get_settings()
    hw_prof = hw or detect_hardware_profile(cfg)
    clip_dir.mkdir(parents=True, exist_ok=True)
    if not source_clip_path.exists():
        raise FileNotFoundError(f"Source clip missing for NLE kit export: {source_clip_path}")

    clean_mp4 = clip_dir / f"{slug}_clean.mp4"
    luma_matte_mp4 = clip_dir / f"{slug}_luma_matte.mp4"
    captions_srt = clip_dir / f"{slug}_captions.srt"
    captions_ass = clip_dir / f"{slug}_captions.ass"
    depth_hero_ass = clip_dir / f"{slug}_depth_hero.ass"
    guide_txt = clip_dir / "NLE_GUIDE.txt"

    # 1. Clean 1080x1920 reframed plate with zero text, zero depth words, zero watermark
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
    out_fps = manifest.output_video.fps

    # 2. Full-clip full-range 8-bit luma matte matching _clean.mp4 frame-for-frame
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
    if matting_backend is None and not backend.is_available():
        raise RuntimeError(
            f"Portrait matting weights unavailable for {backend.backend_name}; cannot generate NLE luma matte."
        )

    frames_bgr = _read_video_frames_bgr(clean_mp4)
    if not frames_bgr:
        raise RuntimeError("Clean plate yielded 0 frames for luma matte generation")

    mat_res = run_selective_matting(
        frames_bgr=frames_bgr,
        fps=out_fps,
        depth_hero_beats=manifest.depth_hero_beats,
        backend=backend,
        depth_mode="full_clip",
        hw=hw_prof,
    )
    if not mat_res.succeeded:
        raise RuntimeError(f"Full-clip matting failed: {mat_res.reason}")

    eff_choke = cfg.matte_choke_px if manifest.matte_choke_px is None else int(manifest.matte_choke_px)
    eff_feather = cfg.matte_feather_px if manifest.matte_feather_px is None else float(manifest.matte_feather_px)
    stab = stabilize_matte_sequence(
        frames_bgr=frames_bgr,
        raw_alphas=mat_res.alphas,
        fps=out_fps,
        beats=manifest.depth_hero_beats,
        shots=manifest.shots,
        matte_choke_px=eff_choke,
        matte_feather_px=eff_feather,
    )
    if len(stab.mattes_uint8) != len(frames_bgr):
        raise RuntimeError(
            f"Matte frame count mismatch: {len(stab.mattes_uint8)} vs clean plate {len(frames_bgr)}"
        )

    _encode_nle_luma_matte_mp4(
        stab.mattes_uint8,
        output_path=luma_matte_mp4,
        fps=out_fps,
        out_w=out_w,
        out_h=out_h,
        threads=hw_prof.ffmpeg_threads_per_worker,
    )

    # 3. Clean .srt + .ass files + NLE setup guide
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
