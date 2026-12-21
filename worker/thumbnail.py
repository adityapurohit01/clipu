"""Stage 7c: Zero-Overhead Local Vertical Thumbnail Scorer & libass JPG Renderer (1080x1920)."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from backend.config import get_settings
from worker.captions import contains_devanagari
from worker.manifest import ClipManifest, ShotSpec, ThumbnailCandidate, ThumbnailConfig

logger = logging.getLogger(__name__)

TARGET_W = 1080
TARGET_H = 1920
_FRAME_INDEX_RE = re.compile(r"(\d+)")


def _escape_ffmpeg_filter_path(path: Path) -> str:
    resolved = path.resolve().as_posix()
    escaped = resolved.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    return f"'{escaped}'"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def _extract_timestamp_from_filename(path: Path, sample_fps: float = 1.0) -> float:
    """Derive frame timestamp in seconds from FFmpeg `frame_%04d.jpg` (1-indexed)."""
    m = _FRAME_INDEX_RE.search(path.stem)
    if not m:
        return 0.0
    idx = max(1, int(m.group(1)))
    return round((idx - 1) / max(0.1, sample_fps), 3)


def _face_score_from_tracks(
    timestamp_sec: float,
    fps: float,
    shots: Sequence[ShotSpec] | None,
    tracks_by_shot: dict[str, list[Any]] | None,
    src_w: int,
    src_h: int,
) -> float:
    """Score face presence/size near timestamp_sec using Stage 6 tracker data (0..1)."""
    if not shots or not tracks_by_shot:
        return 0.0
    active_shot = None
    for s in shots:
        if s.start <= timestamp_sec <= s.end:
            active_shot = s
            break
    if active_shot is None:
        return 0.0

    tracks = tracks_by_shot.get(active_shot.shot_id) or []
    if not tracks:
        return 0.0

    rel_frame = max(0, int(round((timestamp_sec - active_shot.start) * max(1.0, fps))))
    frame_area = max(1.0, float(src_w * src_h))
    best = 0.0
    for tr in tracks:
        boxes = getattr(tr, "boxes_by_frame", None) or {}
        if not boxes:
            continue
        nearest_f = min(boxes.keys(), key=lambda f: abs(f - rel_frame))
        if abs(nearest_f - rel_frame) > max(5, int(fps * 0.6)):
            continue
        x1, y1, x2, y2 = boxes[nearest_f]
        area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / frame_area
        # Ideal face bbox covers ~3%-22% of frame
        size_score = min(1.0, area_ratio / 0.08)
        asd = 0.5
        scores_map = getattr(tr, "asd_scores_by_frame", None) or {}
        if nearest_f in scores_map:
            asd = min(1.0, max(0.0, float(scores_map[nearest_f])))
        best = max(best, 0.65 * size_score + 0.35 * asd)
    return min(1.0, best)


def _fallback_haar_face_score(img_bgr: np.ndarray) -> float:
    """Lightweight face presence check on a downscaled candidate frame if tracker data isn't provided."""
    try:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        if cascade.empty():
            return 0.0
        small = cv2.resize(img_bgr, (270, 480))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=4, minSize=(28, 28))
        if len(faces) == 0:
            return 0.0
        frame_area = 270.0 * 480.0
        largest = max(float(w * h) / frame_area for (_x, _y, w, h) in faces)
        return min(1.0, largest / 0.06)
    except Exception:
        return 0.0


def _energy_score(timestamp_sec: float, energy_100ms: Sequence[float] | None) -> float:
    """Score nearby 100 ms RMS audio energy within ±0.5s of timestamp_sec (0..1)."""
    if not energy_100ms:
        return 0.0
    max_e = max(max(energy_100ms), 1e-6)
    lo = max(0, int(round((timestamp_sec - 0.5) * 10)))
    hi = min(len(energy_100ms), int(round((timestamp_sec + 0.5) * 10)) + 1)
    if hi <= lo:
        return 0.0
    local_peak = max(energy_100ms[lo:hi])
    return min(1.0, max(0.0, float(local_peak / max_e)))


def score_thumbnail_frame(
    frame_path: Path,
    timestamp_sec: float,
    fps: float = 30.0,
    shots: Sequence[ShotSpec] | None = None,
    tracks_by_shot: dict[str, list[Any]] | None = None,
    energy_100ms: Sequence[float] | None = None,
    src_w: int = 1920,
    src_h: int = 1080,
) -> float:
    """Compute composite CTR-friendly thumbnail score: face-first + sharpness + 100ms RMS energy."""
    img = cv2.imread(str(frame_path))
    if img is None or img.size == 0:
        return -1.0

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Ignore near-black fade frames
    mean_luma = float(np.mean(gray))
    if mean_luma < 12.0:
        return 0.01

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness = min(1.0, lap_var / 350.0)

    face = _face_score_from_tracks(timestamp_sec, fps, shots, tracks_by_shot, src_w, src_h)
    if face == 0.0:
        face = _fallback_haar_face_score(img)

    energy = _energy_score(timestamp_sec, energy_100ms)
    base_score = face * 0.52 + sharpness * 0.26 + energy * 0.22

    # Strongly penalize non-face outro posters / WIDE_BLUR graphics when the clip has real speaker frames
    active_shot = next((s for s in (shots or []) if s.start <= timestamp_sec <= s.end), None)
    has_clip_faces = bool(tracks_by_shot and any(tracks_by_shot.values()))
    if face <= 0.01 and (
        has_clip_faces or (active_shot is not None and active_shot.layout in ("WIDE_BLUR", "SCREENCAST"))
    ):
        base_score *= 0.20

    return round(base_score, 4)


def _save_vertical_jpg(src_path: Path, dest_path: Path, quality: int = 92) -> Path:
    img = cv2.imread(str(src_path))
    if img is None:
        raise RuntimeError(f"Unable to read thumbnail image: {src_path}")
    if img.shape[1] != TARGET_W or img.shape[0] != TARGET_H:
        img = cv2.resize(img, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LANCZOS4)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(dest_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError(f"Failed writing JPEG thumbnail: {dest_path}")
    return dest_path


def render_thumbnail_overlay(
    clean_jpg_path: Path,
    output_clean_jpg: Path,
    output_text_jpg: Path,
    thumbnail_text: str,
    show_text_overlay: bool = True,
    fonts_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Generate thumbnail_clean.jpg (1080x1920) and thumbnail_text.jpg via FFmpeg + libass.

    Text stays strictly inside the universal center 3:4 safe box (x: 80..1000, y: 240..1680).
    Uses Noto Sans Devanagari automatically whenever Devanagari Unicode is present.
    """
    fonts_dir = fonts_dir or get_settings().assets_fonts_dir
    if clean_jpg_path.resolve() != output_clean_jpg.resolve():
        _save_vertical_jpg(clean_jpg_path, output_clean_jpg, quality=92)
    elif not output_clean_jpg.exists():
        raise FileNotFoundError(f"Clean thumbnail missing: {clean_jpg_path}")

    text = " ".join((thumbnail_text or "").split()).strip()
    if not show_text_overlay or not text:
        shutil.copy2(output_clean_jpg, output_text_jpg)
        return output_clean_jpg, output_text_jpg

    use_devanagari = contains_devanagari(text)
    font_name = "Noto Sans Devanagari" if use_devanagari else "Anton"
    rendered_text = text if use_devanagari else text.upper()

    # Universal 3:4 IG Grid safe box: x in [80, 1000], y in [240, 1680].
    # Alignment=2 (bottom-center), MarginL=95, MarginR=95 -> x in [95, 985];
    # MarginV=300 -> baseline sits at y=1620 (<= 1680, well above 240).
    ass_content = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {TARGET_W}\n"
        f"PlayResY: {TARGET_H}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: ThumbText,{font_name},84,&H0000D7FF,&H00FFFFFF,&H00000000,&HC8000000,"
        "-1,0,0,0,100,100,0,0,1,8,3,2,95,95,300,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        f"Dialogue: 0,0:00:00.00,0:00:05.00,ThumbText,,0,0,0,,{_escape_ass_text(rendered_text)}\n"
    )

    thumb_ass = output_text_jpg.parent / "_thumb.ass"
    thumb_ass.write_text(ass_content, encoding="utf-8")
    try:
        esc_ass = _escape_ffmpeg_filter_path(thumb_ass)
        esc_fonts = _escape_ffmpeg_filter_path(fonts_dir)
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(output_clean_jpg),
            "-vf",
            f"ass={esc_ass}:fontsdir={esc_fonts}:shaping=complex",
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(output_text_jpg),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if proc.returncode != 0 or not output_text_jpg.exists():
            raise RuntimeError(f"FFmpeg libass thumbnail overlay failed: {proc.stderr.strip()}")
    finally:
        thumb_ass.unlink(missing_ok=True)

    return output_clean_jpg, output_text_jpg


def generate_thumbnails_from_raw(
    clip_dir: Path,
    thumbs_raw_dir: Path,
    thumbnail_text: str,
    show_text_overlay: bool = True,
    fps: float = 30.0,
    shots: Sequence[ShotSpec] | None = None,
    tracks_by_shot: dict[str, list[Any]] | None = None,
    energy_100ms: Sequence[float] | None = None,
    src_w: int = 1920,
    src_h: int = 1080,
    fonts_dir: Path | None = None,
    sample_fps: float = 1.0,
) -> ThumbnailConfig:
    """Score clean pre-caption frames, keep top 3 (>=1.5s apart), clean thumbs_raw, render JPGs."""
    raw_frames = sorted(thumbs_raw_dir.glob("frame_*.jpg"))
    scored: list[tuple[float, float, Path]] = []
    for fpath in raw_frames:
        ts = _extract_timestamp_from_filename(fpath, sample_fps=sample_fps)
        sc = score_thumbnail_frame(
            frame_path=fpath,
            timestamp_sec=ts,
            fps=fps,
            shots=shots,
            tracks_by_shot=tracks_by_shot,
            energy_100ms=energy_100ms,
            src_w=src_w,
            src_h=src_h,
        )
        if sc >= 0.0:
            scored.append((sc, ts, fpath))

    scored.sort(key=lambda item: item[0], reverse=True)
    chosen: list[tuple[float, float, Path]] = []
    for sc, ts, fpath in scored:
        if all(abs(ts - c_ts) >= 1.5 for _sc, c_ts, _p in chosen):
            chosen.append((sc, ts, fpath))
        if len(chosen) >= 3:
            break

    if not chosen and raw_frames:
        chosen = [(0.5, _extract_timestamp_from_filename(raw_frames[0], sample_fps), raw_frames[0])]

    candidates: list[ThumbnailCandidate] = []
    for rank, (sc, ts, fpath) in enumerate(chosen, start=1):
        cand_path = clip_dir / f"thumb_candidate_{rank}.jpg"
        _save_vertical_jpg(fpath, cand_path, quality=92)
        candidates.append(
            ThumbnailCandidate(
                index=rank,
                path=str(cand_path),
                timestamp_sec=ts,
                score=sc,
            )
        )

    # Delete temporary raw frames directory
    shutil.rmtree(thumbs_raw_dir, ignore_errors=True)

    clean_jpg = clip_dir / "thumbnail_clean.jpg"
    text_jpg = clip_dir / "thumbnail_text.jpg"
    if candidates:
        render_thumbnail_overlay(
            clean_jpg_path=Path(candidates[0].path),
            output_clean_jpg=clean_jpg,
            output_text_jpg=text_jpg,
            thumbnail_text=thumbnail_text,
            show_text_overlay=show_text_overlay,
            fonts_dir=fonts_dir,
        )

    return ThumbnailConfig(
        active_candidate_index=1,
        show_text_overlay=show_text_overlay,
        thumbnail_text=thumbnail_text,
        clean_path=str(clean_jpg) if clean_jpg.exists() else "",
        rendered_path=str(text_jpg) if text_jpg.exists() else "",
        candidates=candidates,
    )


def regenerate_thumbnail_from_manifest(
    manifest: ClipManifest,
    clip_dir: Path,
    fonts_dir: Path | None = None,
) -> ThumbnailConfig:
    """Fast (<300 ms) local thumbnail regeneration using existing candidate frames."""
    thumb_cfg = manifest.thumbnail
    clean_jpg = clip_dir / "thumbnail_clean.jpg"
    text_jpg = clip_dir / "thumbnail_text.jpg"

    source_candidate: Path | None = None
    for cand in thumb_cfg.candidates:
        if cand.index == thumb_cfg.active_candidate_index and Path(cand.path).exists():
            source_candidate = Path(cand.path)
            break
    if source_candidate is None and thumb_cfg.candidates:
        for cand in thumb_cfg.candidates:
            if Path(cand.path).exists():
                source_candidate = Path(cand.path)
                thumb_cfg.active_candidate_index = cand.index
                break
    if source_candidate is None and clean_jpg.exists():
        source_candidate = clean_jpg

    if source_candidate is None:
        raise FileNotFoundError(f"No thumbnail candidate frame found in {clip_dir}")

    render_thumbnail_overlay(
        clean_jpg_path=source_candidate,
        output_clean_jpg=clean_jpg,
        output_text_jpg=text_jpg,
        thumbnail_text=thumb_cfg.thumbnail_text,
        show_text_overlay=thumb_cfg.show_text_overlay,
        fonts_dir=fonts_dir,
    )
    thumb_cfg.clean_path = str(clean_jpg)
    thumb_cfg.rendered_path = str(text_jpg)
    return thumb_cfg
