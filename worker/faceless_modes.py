"""Checkpoint 5: Faceless & Voiceover Signature Looks (Explainer, Retro, Vox Collage)."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import subprocess
import tempfile
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import cv2
import httpx
import numpy as np
from PIL import Image, ImageDraw

from backend.config import HARD_MAX_CLIP_DURATION_SEC, SAFE_RENDER_CEILING_SEC, Settings, get_settings
from worker.ai_thumbnail import OPENROUTER_IMAGES_TIMEOUT_SEC, _extract_image_bytes
from worker.edl_schema import ApprovalRow, CaptionBurst, ClipEDL, HookPlan, MographCue
from worker.font_registry import (
    canvas_safe_rect,
    contains_devanagari,
    escape_ffmpeg_filter_path,
    load_pil_font,
    resolve_font_path,
)
from worker.highlights import _extract_json_payload
from worker.ingest import probe_media
from worker.look_presets import resolve_look_preset
from worker.manifest import (
    AudioConfig,
    CaptionWord,
    CaptionsConfig,
    ClipManifest,
    EngineMetadata,
    VideoDimensions,
)
from worker.mograph_engine import MographSceneRenderer, render_text_plate_rgba
from worker.watermark import compute_watermark_rect, ensure_clipu_watermark_png


def _draw_text_rgba(
    text: str,
    *,
    w: int,
    h: int,
    font_family: str = "Inter",
    font_size: int = 44,
    color_rgba: tuple[int, int, int, int] = (26, 26, 26, 255),
    stroke_rgba: tuple[int, int, int, int] = (0, 0, 0, 255),
    stroke_width: int = 0,
    y_center: int | None = None,
) -> np.ndarray:
    """Render centered RGBA text plate placed on full (w, h) canvas via render_text_plate_rgba."""
    role = "serif_italic" if "italic" in font_family.lower() else ("serif_bold" if "playfair" in font_family.lower() else "sans_bold")
    c_hex = f"#{color_rgba[0]:02X}{color_rgba[1]:02X}{color_rgba[2]:02X}"
    o_hex = f"#{stroke_rgba[0]:02X}{stroke_rgba[1]:02X}{stroke_rgba[2]:02X}"
    plate = render_text_plate_rgba(
        text,
        font_size=font_size,
        color_hex=c_hex,
        role=role,
        outline_hex=o_hex,
        outline_px=stroke_width,
        max_width=max(200, w - 120),
    )
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    pw, ph = plate.size
    px = max(0, (w - pw) // 2)
    yc = (h // 2) if y_center is None else int(y_center)
    py = max(0, min(h - ph, yc - ph // 2))
    canvas.paste(plate, (px, py), plate)
    return np.array(canvas, dtype=np.uint8)

logger = logging.getLogger(__name__)


@dataclass
class FacelessRenderResult:
    look_preset: str
    rendered_path: Path
    rendered_16x9_path: Path | None
    manifest: ClipManifest
    edl: ClipEDL
    approval_table: list[ApprovalRow] = field(default_factory=list)
    generated_assets_used: int = 0
    asset_cost_usd: float = 0.0
    duration_sec: float = 0.0


def _broadcast_args() -> list[str]:
    return [
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-color_range",
        "tv",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-movflags",
        "+faststart+write_colr",
    ]


def _write_guaranteed_48k_audio_wav(
    wav_out: Path,
    *,
    duration_sec: float,
    voiceover_path: Path | None = None,
    sfx_times: Sequence[float] = (),
    mood: str = "paper_calm",
) -> Path:
    """Create a guaranteed 48 kHz stereo float-normalized WAV bed (+ mixed voiceover & gentle tactile SFX)."""
    sr = 48000
    dur = max(1.0, min(SAFE_RENDER_CEILING_SEC, float(duration_sec)))
    n_samples = int(round(dur * sr))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)

    # Subtle ambient chord pad (-26 dBFS) so even script-only clips have clean 48 kHz audio
    if mood == "retro_synth":
        pad = 0.035 * np.sin(2.0 * np.pi * 110.0 * t) + 0.025 * np.sin(2.0 * np.pi * 165.0 * t)
    else:
        pad = 0.028 * np.sin(2.0 * np.pi * 146.83 * t) + 0.020 * np.sin(2.0 * np.pi * 220.0 * t)
    env = np.minimum(1.0, np.minimum(t / 0.25, (dur - t) / 0.35)).clip(0.0, 1.0)
    pad = pad * env

    # Crisp procedural SFX bursts (paper glide / subtle pop)
    sfx = np.zeros(n_samples, dtype=np.float32)
    rng = np.random.default_rng(42)
    for st in sfx_times:
        i0 = int(round(float(st) * sr))
        slen = int(0.11 * sr)
        if 0 <= i0 and i0 + slen < n_samples:
            st_t = np.arange(slen, dtype=np.float32) / float(sr)
            pop = 0.14 * np.sin(2.0 * np.pi * (520.0 - 240.0 * st_t / 0.11) * st_t) * np.exp(-26.0 * st_t)
            rustle = 0.04 * rng.standard_normal(slen).astype(np.float32) * np.exp(-22.0 * st_t)
            sfx[i0 : i0 + slen] += pop + rustle

    mix_l = pad + sfx
    mix_r = pad + 0.92 * sfx

    if voiceover_path is not None and voiceover_path.exists():
        raw_cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(voiceover_path),
            "-vn",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "2",
            "-ar",
            str(sr),
            "pipe:1",
        ]
        proc = subprocess.run(raw_cmd, capture_output=True, timeout=60)
        if proc.returncode == 0 and proc.stdout:
            usable = (len(proc.stdout) // 8) * 8
            vo = np.frombuffer(proc.stdout[:usable], dtype=np.float32).reshape(-1, 2)
            copy_n = min(n_samples, vo.shape[0])
            mix_l[:copy_n] = mix_l[:copy_n] * 0.45 + vo[:copy_n, 0] * 0.85
            mix_r[:copy_n] = mix_r[:copy_n] * 0.45 + vo[:copy_n, 1] * 0.85

    stereo = np.stack([mix_l, mix_r], axis=1)
    peak = float(np.max(np.abs(stereo))) if stereo.size else 1.0
    if peak > 0.89:
        stereo = stereo * (0.88 / peak)
    pcm16 = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype(np.int16)
    wav_out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_out), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return wav_out


def _split_script_into_beats(
    *,
    script_topic: str,
    script_text: str | None,
    min_beats: int = 4,
    max_beats: int = 10,
    sec_per_beat: float = 3.2,
) -> list[dict[str, Any]]:
    """Deterministically segment script_text or expand topic into timed beat cards."""
    raw = (script_text or "").strip()
    sentences: list[str] = []
    if raw:
        chunks = re.split(r"(?<=[.!?।])\s+|\n+", raw)
        sentences = [re.sub(r"\s+", " ", c).strip() for c in chunks if len(c.strip()) >= 4]
    if not sentences:
        topic_clean = re.sub(r"\s+", " ", (script_topic or "How It Actually Works").strip())
        sentences = [
            f"{topic_clean}: the hidden truth",
            "First, the early signal nobody noticed",
            "Then numbers doubled fast across cities",
            "Meanwhile the street layout transformed",
            "Now compare the real turning point",
            "And that changed every rule after",
        ]
    while len(sentences) < min_beats:
        sentences.append(sentences[len(sentences) % max(1, len(sentences))])
    sentences = sentences[:max_beats]

    beats: list[dict[str, Any]] = []
    cur = 0.0
    for idx, text in enumerate(sentences):
        dur = min(4.2, max(2.0, round(sec_per_beat, 2)))
        if cur + dur > SAFE_RENDER_CEILING_SEC:
            break
        words = text.split()
        headline = " ".join(words[:5])
        accent = words[-1].strip(".,!?।") if words else ""
        beats.append(
            {
                "id": f"beat_{idx+1:02d}",
                "start": round(cur, 3),
                "end": round(cur + dur, 3),
                "text": text,
                "headline": headline,
                "accent": accent,
                "object_prompt": f"single isolated vintage 1960s {headline} object",
                "world_idx": idx % 6,
            }
        )
        cur += dur
    return beats


def _cutout_white_bg_rgba(img_bytes: bytes, border_px: int = 8) -> np.ndarray:
    """NON-HUMAN CUTOUT FIX: Flood-fill #FFFFFF borders + draw torn-paper white border stroke (never calls MODNet!)."""
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError("Failed to decode generated white-bg image")
    h, w = bgr.shape[:2]

    # Mask near-white pixels reachable from image boundary via OpenCV floodFill
    pad = cv2.copyMakeBorder(bgr, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    ff_mask = np.zeros((h + 6, w + 6), dtype=np.uint8)
    cv2.floodFill(pad, ff_mask, (0, 0), (0, 0, 0), loDiff=(22, 22, 22), upDiff=(22, 22, 22))
    bg_flood = (ff_mask[3 : h + 3, 3 : w + 3] > 0).astype(np.uint8)

    # Also drop stray enclosed near-white patches only if border-connected didn't miss bright edges
    fg_mask = ((1 - bg_flood) * 255).astype(np.uint8)
    # Morph clean tiny holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

    # Torn-paper white border around silhouette
    dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (border_px * 2 + 1, border_px * 2 + 1))
    paper_halo = cv2.dilate(fg_mask, dil_kernel)
    halo_only = np.clip(paper_halo.astype(np.int16) - fg_mask.astype(np.int16), 0, 255).astype(np.uint8)

    out_rgba = np.zeros((h, w, 4), dtype=np.uint8)
    out_rgba[:, :, :3] = bgr[:, :, ::-1]  # BGR -> RGB
    # Paint cream-white paper ring where halo_only > 0
    paper_mask = halo_only > 127
    out_rgba[paper_mask, 0] = 247
    out_rgba[paper_mask, 1] = 243
    out_rgba[paper_mask, 2] = 234
    out_rgba[:, :, 3] = cv2.GaussianBlur(paper_halo, (3, 3), 0)
    return out_rgba


def _procedural_paper_object_rgba(label: str, size: int = 360) -> np.ndarray:
    """Offline/cap fallback: clean vector cutout with torn-paper cream-white halo stroke."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    cx, cy = size // 2, size // 2
    # Paper outer backing (slightly jagged polygon)
    pts = []
    for k in range(18):
        ang = (2.0 * math.pi * k) / 18.0
        r = size * 0.40 + (10 if k % 2 == 0 else -4)
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    draw.polygon(pts, fill=(247, 243, 234, 248))
    # Colored retro illustration silhouette inside
    draw.rounded_rectangle(
        [size * 0.22, size * 0.24, size * 0.78, size * 0.76],
        radius=26,
        fill=(31, 95, 168, 245),
        outline=(26, 26, 26, 255),
        width=4,
    )
    draw.ellipse([size * 0.34, size * 0.33, size * 0.66, size * 0.65], fill=(232, 93, 74, 245))
    arr = np.array(img, dtype=np.uint8)
    txt = _draw_text_rgba(
        " ".join((label or "FACT").split()[:2]).upper(),
        w=size,
        h=size,
        font_family="Oswald",
        font_size=34,
        color_rgba=(255, 251, 235, 255),
        y_center=int(size * 0.84),
    )
    # Alpha composite label
    ta = txt[:, :, 3:4].astype(np.float32) / 255.0
    arr[:, :, :3] = np.clip(txt[:, :, :3] * ta + arr[:, :, :3] * (1.0 - ta), 0, 255).astype(np.uint8)
    arr[:, :, 3] = np.clip(np.maximum(arr[:, :, 3], txt[:, :, 3]), 0, 255).astype(np.uint8)
    return arr


async def generate_white_bg_object_cutout(
    *,
    prompt_subject: str,
    out_png_path: Path,
    settings: Settings,
    assets_used_so_far: int,
    images_transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
) -> tuple[np.ndarray, bool, float]:
    """Generate an isolated object on pure #FFFFFF studio bg (separate MAX_VOX_GENERATED_ASSETS=5 budget, NO MODNet)."""
    max_assets = int(getattr(settings, "max_vox_generated_assets", 5) or 5)
    if assets_used_so_far >= max_assets or (
        not (settings.openrouter_api_key or "").strip() and images_transport is None
    ):
        rgba = _procedural_paper_object_rgba(prompt_subject)
        Image.fromarray(rgba).save(str(out_png_path))
        return rgba, False, 0.0

    url = f"{settings.openrouter_base_url.rstrip('/')}/images/generations"
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key or 'test-key'}",
        "Content-Type": "application/json",
    }
    full_prompt = (
        f"1960s archival halftone magazine print illustration of {prompt_subject}, "
        "centered isolated object completely surrounded by flat pure #FFFFFF white studio background, "
        "sharp silhouette edges, zero shadows, no human portrait, no text."
    )
    models = [settings.openrouter_thumb_primary_model]
    if settings.openrouter_thumb_fallback_model:
        models.append(settings.openrouter_thumb_fallback_model)

    async with httpx.AsyncClient(timeout=OPENROUTER_IMAGES_TIMEOUT_SEC, transport=images_transport) as client:
        for model_slug in models:
            try:
                resp = await client.post(
                    url,
                    headers=headers,
                    json={
                        "model": model_slug,
                        "prompt": full_prompt,
                        "aspect_ratio": "1:1",
                        "resolution": "1K",
                        "output_format": "png",
                        "n": 1,
                    },
                )
                if resp.status_code >= 400:
                    continue
                data = resp.json()
                raw_bytes = _extract_image_bytes(data, headers=headers, transport=images_transport)
                usage = data.get("usage") or {}
                cost = float(usage.get("cost") or 0.01)
                if cost_accumulator is not None:
                    cost_accumulator.append(cost)
                rgba = _cutout_white_bg_rgba(raw_bytes)
                out_png_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rgba).save(str(out_png_path))
                logger.info("Vox cutout generated model=%s cost_usd=%.5f subject=%r", model_slug, cost, prompt_subject[:40])
                return rgba, True, cost
            except Exception as exc:
                logger.warning("Vox white-bg asset attempt model=%s failed (%s)", model_slug, exc)

    rgba = _procedural_paper_object_rgba(prompt_subject)
    Image.fromarray(rgba).save(str(out_png_path))
    return rgba, False, 0.0


def _render_paper_backdrop_world(world_id: str, w: int, h: int) -> np.ndarray:
    """Render one of 6 bundled procedural vintage paper-collage worlds (no external downloads needed)."""
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    # Powder blue upper sky (#A9CCE3) -> cream paper lower horizon (#F4EFE6)
    sky_h = int(h * 0.44)
    canvas[:sky_h, :] = (169, 204, 227)  # RGB
    canvas[sky_h:, :] = (244, 239, 230)

    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    ink = (31, 95, 168)
    warm = (214, 158, 92)
    charcoal = (44, 42, 41)

    if world_id == "1930s_ny":
        xs = np.linspace(int(w * 0.08), int(w * 0.85), 7, dtype=int)
        hs = [0.22, 0.34, 0.28, 0.40, 0.25, 0.31, 0.20]
        for x, bh in zip(xs, hs):
            top = sky_h - int(h * bh * 0.65)
            draw.rectangle([int(x), top, int(x + w * 0.085), sky_h + 12], fill=(210, 200, 185), outline=charcoal, width=2)
    elif world_id == "paris_boulevard":
        draw.arc([int(w * 0.25), int(sky_h - h * 0.22), int(w * 0.75), sky_h + int(h * 0.14)], 180, 360, fill=ink, width=6)
        draw.rectangle([int(w * 0.32), sky_h - int(h * 0.14), int(w * 0.68), sky_h], outline=charcoal, width=3)
    elif world_id == "market_street":
        for i in range(5):
            ax = int(w * (0.1 + i * 0.17))
            col = warm if i % 2 == 0 else ink
            draw.polygon([(ax, sky_h - 30), (ax + int(w * 0.14), sky_h - 30), (ax + int(w * 0.16), sky_h + 15), (ax - 10, sky_h + 15)], fill=col)
    elif world_id == "hospital_town":
        draw.rectangle([int(w * 0.28), sky_h - 110, int(w * 0.72), sky_h], fill=(235, 228, 215), outline=charcoal, width=3)
        draw.rectangle([w // 2 - 8, sky_h - 85, w // 2 + 8, sky_h - 35], fill=(220, 60, 50))
        draw.rectangle([w // 2 - 25, sky_h - 68, w // 2 + 25, sky_h - 52], fill=(220, 60, 50))
    elif world_id == "palace_courtyard":
        for i in range(4):
            cx = int(w * (0.2 + i * 0.2))
            draw.ellipse([cx - 45, sky_h - 130, cx + 45, sky_h - 40], fill=(238, 225, 198), outline=charcoal, width=2)
    else:  # office_district
        for i in range(4):
            bx = int(w * (0.15 + i * 0.19))
            draw.rectangle([bx, sky_h - 150 - (i % 2) * 45, bx + int(w * 0.14), sky_h], fill=(195, 206, 216), outline=charcoal, width=2)

    # Torn-paper edge horizon line
    pts = [(0, sky_h)]
    for x in range(0, w + 24, 24):
        pts.append((x, sky_h + int(6 * math.sin(x * 0.08))))
    pts.extend([(w, h), (0, h)])
    draw.polygon(pts, fill=(244, 239, 230))
    draw.line(pts[:-2], fill=(215, 207, 192), width=3)

    # Subtle paper grain
    out = np.array(img, dtype=np.uint8)
    rng = np.random.default_rng(sum(ord(c) for c in world_id))
    noise = rng.integers(-6, 7, size=(h, w, 1), dtype=np.int16)
    return np.clip(out.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _encode_frames_with_audio(
    *,
    frame_iter,
    audio_wav: Path,
    out_mp4: Path,
    w: int,
    h: int,
    fps: float,
    vf_extra: str = "",
    watermark: bool = False,
    settings: Settings | None = None,
) -> Path:
    """Stream RGB24 frames -> FFmpeg BT.709 broadcast + guaranteed 48 kHz AAC audio (safe Windows pipe)."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    vf_parts = []
    if vf_extra:
        vf_parts.append(vf_extra)
    vf_parts.append("scale=out_color_matrix=bt709:out_range=tv,format=yuv420p")

    with tempfile.TemporaryDirectory(prefix="clipu_faceless_") as td:
        stderr_log = Path(td) / "ffmpeg_faceless.log"
        wm_inputs: list[str] = []
        filter_args: list[str] = []
        if watermark and settings is not None:
            wm_path = ensure_clipu_watermark_png()
            if wm_path.exists():
                wr = compute_watermark_rect(None, width=w, height=h)
                wm_inputs = ["-i", str(wm_path)]
                chain = ",".join(vf_parts)
                filter_args = [
                    "-filter_complex",
                    f"[1:v]scale={wr['w']}:{wr['h']}[wm];[0:v][wm]overlay=x={wr['x']}:y={wr['y']},{chain}[vout]",
                    "-map",
                    "[vout]",
                    "-map",
                    "2:a",
                ]
        if not filter_args:
            filter_args = ["-vf", ",".join(vf_parts), "-map", "0:v", "-map", "1:a"]

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            f"{fps:.3f}",
            "-i",
            "-",
            *wm_inputs,
            "-i",
            str(audio_wav),
            *filter_args,
            "-t",
            f"{SAFE_RENDER_CEILING_SEC:.1f}",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "48000",
            "-ac",
            "2",
            *_broadcast_args(),
            str(out_mp4),
        ]
        log_fh = open(stderr_log, "wb")
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log_fh)
        rc = -1
        try:
            assert proc.stdin is not None
            for rgb in frame_iter:
                try:
                    proc.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
                except BrokenPipeError:
                    break
            try:
                proc.stdin.close()
            except OSError:
                pass
            rc = proc.wait(timeout=300)
        except BaseException:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=10)
            except Exception:
                pass
            raise
        finally:
            log_fh.close()
        if rc != 0 or not out_mp4.exists() or out_mp4.stat().st_size == 0:
            err_txt = stderr_log.read_text(encoding="utf-8", errors="ignore")[-800:]
            raise RuntimeError(f"Faceless FFmpeg encode failed (rc={rc}): {err_txt}")
    return out_mp4


def _build_manifest_and_edl(
    *,
    job_id: str,
    clip_id: str,
    look_id: str,
    out_w: int,
    out_h: int,
    aspect: Literal["9:16", "1:1", "16:9"],
    duration_sec: float,
    beats: Sequence[dict[str, Any]],
    accent_hex: str,
    script_topic: str,
    watermark: bool,
) -> tuple[ClipManifest, ClipEDL, list[ApprovalRow]]:
    words: list[CaptionWord] = []
    bursts: list[CaptionBurst] = []
    rows: list[ApprovalRow] = []
    wid = 1
    for b in beats:
        toks = str(b["text"]).split()
        bs, be = float(b["start"]), float(b["end"])
        step = max(0.08, (be - bs) / max(1, len(toks)))
        for k, tok in enumerate(toks):
            ws = round(bs + k * step, 3)
            we = round(min(be, ws + step * 0.92), 3)
            words.append(CaptionWord(id=f"w{wid}", word=tok, start=ws, end=max(ws + 0.04, we)))
            wid += 1
        bursts.append(
            CaptionBurst(
                id=f"cb_{b['id']}",
                start=bs,
                end=be,
                text=str(b["text"]),
                power_words=[str(b.get("accent") or "")] if b.get("accent") else [],
                role="body",
            )
        )
        rows.append(
            ApprovalRow(
                id=b["id"],
                time_range=f"{bs:.1f}s - {be:.1f}s",
                start=bs,
                end=be,
                kind="scene",
                text=str(b["headline"]),
                primitive=look_id,
                enabled=True,
            )
        )

    man = ClipManifest(
        clip_id=clip_id,
        job_id=job_id,
        language="en",
        arc_type="insight",
        on_screen_hook=script_topic[:42],
        show_hook_banner=False,
        watermark=watermark,
        has_headroom_portrait=False,
        depth_mode="selective_burst",
        depth_render_mode="front_only",
        source_video=VideoDimensions(width=out_w, height=out_h, fps=30.0),
        output_video=VideoDimensions(width=out_w, height=out_h, fps=30.0),
        segments=[],
        shots=[],
        captions=CaptionsConfig(
            preset="clean_minimal",
            template_overrides={"look_preset": look_id, "look_accent_color": accent_hex, "faceless": True},
            enabled=True,
            words=words,
        ),
        audio=AudioConfig(target_lufs=-14.0),
        metadata=EngineMetadata(matting_backend="none"),
    )
    edl = ClipEDL(
        clip_id=clip_id,
        job_id=job_id,
        genre="explainer",
        duration_sec=round(duration_sec, 3),
        look_preset=look_id,
        look_accent_color=accent_hex,
        output_aspect=aspect,
        hook_plan=HookPlan(hook_mode="straight_cold_open", hook_bar_text=script_topic[:42], frame_zero_ts=0.0),
        caption_bursts=bursts,
        approval_table=rows,
    )
    return man, edl, rows


async def build_explainer_video(
    *,
    job_id: str,
    clip_id: str,
    out_dir: Path,
    script_topic: str = "Why Simple Systems Scale",
    script_text: str | None = None,
    voiceover_path: Path | None = None,
    aspect: Literal["1:1", "9:16"] = "1:1",
    accent_hex: str = "#E85D4A",
    watermark: bool = False,
    settings: Settings | None = None,
) -> FacelessRenderResult:
    """Render Explainer look: tall cream-paper gliding board + tilted cards + diagrams + hand-drawn marks."""
    settings = settings or get_settings()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_w, out_h = (1080, 1080) if aspect == "1:1" else (1080, 1920)
    fps = 30.0
    beats = _split_script_into_beats(script_topic=script_topic, script_text=script_text, min_beats=4, max_beats=8, sec_per_beat=2.6)
    total_dur = max(2.0, float(beats[-1]["end"]))

    # Construct tall virtual cream whiteboard (#F7F3EA)
    section_h = int(out_h * 0.72)
    board_h = max(out_h, 160 + len(beats) * section_h)
    board = Image.new("RGB", (out_w, board_h), (247, 243, 234))
    draw = ImageDraw.Draw(board)
    # Subtle paper dot grid
    for gx in range(60, out_w - 40, 60):
        for gy in range(60, board_h - 40, 60):
            draw.ellipse([gx - 1, gy - 1, gx + 1, gy + 1], fill=(224, 217, 204))

    board_arr = np.array(board, dtype=np.uint8)
    for idx, b in enumerate(beats):
        y_center = int(out_h * 0.48 + idx * section_h)
        # Alternating tilted cream card + vector bar/roadmap diagram
        card_img = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
        cd = ImageDraw.Draw(card_img)
        card_x1, card_x2 = int(out_w * 0.14), int(out_w * 0.86)
        card_y1, card_y2 = int(out_h * 0.44), int(out_h * 0.76)
        cd.rounded_rectangle([card_x1, card_y1, card_x2, card_y2], radius=24, fill=(255, 253, 248, 250), outline=(26, 26, 26, 235), width=3)
        # Side-by-side or mini bar chart diagram inside card
        for bi in range(4):
            bx = card_x1 + 70 + bi * 140
            bh = 45 + ((idx + bi) % 4) * 36
            col = (232, 93, 74, 245) if bi == 2 else (26, 26, 26, 215)
            cd.rounded_rectangle([bx, card_y2 - 36 - bh, bx + 78, card_y2 - 36], radius=8, fill=col)
        angle = 2.4 if idx % 2 == 0 else -2.4
        rot_card = np.array(card_img.rotate(angle, resample=Image.Resampling.BILINEAR), dtype=np.uint8)

        # Sliding ink + coral italic headline
        head_rgba = _draw_text_rgba(
            b["headline"],
            w=out_w,
            h=out_h,
            font_family="Playfair Display Italic" if idx % 2 else "Inter",
            font_size=54,
            color_rgba=(26, 26, 26, 255) if idx % 2 == 0 else (232, 93, 74, 255),
            y_center=int(out_h * 0.28),
        )
        y0 = max(0, min(board_h - out_h, y_center - out_h // 2))
        patch = board_arr[y0 : y0 + out_h, :, :]
        for overlay in (rot_card, head_rgba):
            a = overlay[:, :, 3:4].astype(np.float32) / 255.0
            patch[:] = np.clip(overlay[:, :, :3] * a + patch * (1.0 - a), 0, 255).astype(np.uint8)

    renderer = MographSceneRenderer()
    safe = canvas_safe_rect(out_w, out_h)
    audio_wav = out_dir / "explainer_audio.wav"
    _write_guaranteed_48k_audio_wav(
        audio_wav,
        duration_sec=total_dur,
        voiceover_path=voiceover_path,
        sfx_times=[b["start"] for b in beats[1:]],
        mood="paper_calm",
    )

    n_frames = max(2, int(round(total_dur * fps)))
    max_scroll = max(0, board_h - out_h)

    def _iter_frames():
        marks = ["circle", "underline", "arrow", "highlighter"]
        for f_idx in range(n_frames):
            t_sec = f_idx / fps
            p = min(1.0, max(0.0, t_sec / max(0.1, total_dur)))
            # Smooth ease pan down tall board (no hard cuts)
            eased = p * p * (3.0 - 2.0 * p)
            sy = int(round(eased * max_scroll))
            frame = board_arr[sy : sy + out_h, :, :].copy()

            # Composite 1 animated hand-drawn mark per active beat
            active_idx = 0
            for bi, b in enumerate(beats):
                if b["start"] <= t_sec <= b["end"]:
                    active_idx = bi
                    break
            ab = beats[active_idx]
            dur_b = max(0.25, ab["end"] - ab["start"])
            beat_frames = max(2, int(round(dur_b * fps)))
            local_f = max(0, min(beat_frames - 1, int(round((t_sec - ab["start"]) * fps))))
            mark_cue = MographCue(
                id=f"mk_{active_idx}",
                primitive="hand_drawn_marks",
                layer="foreground",
                start=float(ab["start"]),
                end=float(ab["end"]),
                params={
                    "mark": marks[active_idx % len(marks)],
                    "accent_hex": accent_hex,
                },
            )
            mark_rgba = renderer.render_cue_frame(mark_cue, local_f, beat_frames, out_w, out_h, fps)
            ma = mark_rgba[:, :, 3:4].astype(np.float32) / 255.0
            frame = np.clip(mark_rgba[:, :, :3] * ma + frame * (1.0 - ma), 0, 255).astype(np.uint8)
            yield frame

    rendered_mp4 = out_dir / "rendered.mp4"
    _encode_frames_with_audio(
        frame_iter=_iter_frames(),
        audio_wav=audio_wav,
        out_mp4=rendered_mp4,
        w=out_w,
        h=out_h,
        fps=fps,
        watermark=watermark,
        settings=settings,
    )
    audio_wav.unlink(missing_ok=True)

    man, edl, rows = _build_manifest_and_edl(
        job_id=job_id,
        clip_id=clip_id,
        look_id="explainer",
        out_w=out_w,
        out_h=out_h,
        aspect=aspect,
        duration_sec=total_dur,
        beats=beats,
        accent_hex=accent_hex,
        script_topic=script_topic,
        watermark=watermark,
    )
    man.save(out_dir / "manifest.json")
    (out_dir / "edl.json").write_text(edl.model_dump_json(indent=2), encoding="utf-8")
    return FacelessRenderResult(
        look_preset="explainer",
        rendered_path=rendered_mp4,
        rendered_16x9_path=None,
        manifest=man,
        edl=edl,
        approval_table=rows,
        duration_sec=round(total_dur, 3),
    )


async def build_retro_video(
    *,
    job_id: str,
    clip_id: str,
    out_dir: Path,
    script_topic: str = "1980s Poster Broadcast",
    script_text: str | None = None,
    voiceover_path: Path | None = None,
    aspect: Literal["1:1", "9:16"] = "1:1",
    accent_hex: str = "#FACC15",
    watermark: bool = False,
    settings: Settings | None = None,
) -> FacelessRenderResult:
    """Render Retro look: 1-3s 1980s poster cards + fps=16,fps=30 stepped cadence + cream subtitles."""
    settings = settings or get_settings()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_w, out_h = (1080, 1080) if aspect == "1:1" else (1080, 1920)
    gen_fps = 16.0  # Stream 16fps stepped film frames -> FFmpeg `fps=16,fps=30` guarantees exact 30fps social container!
    beats = _split_script_into_beats(script_topic=script_topic, script_text=script_text, min_beats=4, max_beats=8, sec_per_beat=2.0)
    total_dur = max(2.0, float(beats[-1]["end"]))

    audio_wav = out_dir / "retro_audio.wav"
    _write_guaranteed_48k_audio_wav(
        audio_wav,
        duration_sec=total_dur,
        voiceover_path=voiceover_path,
        sfx_times=[b["start"] for b in beats],
        mood="retro_synth",
    )

    renderer = MographSceneRenderer()
    patterns = ["sunburst", "stripe", "check", "felt"]
    bgs = ["#5B1422", "#172554", "#1F2937", "#14532D"]
    accents = ["#DC2626", "#2563EB", "#EAB308", "#16A34A"]
    n_frames = max(2, int(round(total_dur * gen_fps)))
    rng = np.random.default_rng(1984)
    grain_tile = rng.integers(-10, 11, size=(out_h, out_w, 1), dtype=np.int16)

    def _iter_frames():
        for f_idx in range(n_frames):
            t_sec = f_idx / gen_fps
            b_idx = 0
            for i, b in enumerate(beats):
                if b["start"] <= t_sec <= b["end"]:
                    b_idx = i
                    break
            b = beats[b_idx]
            dur_b = max(0.25, b["end"] - b["start"])
            beat_frames = max(2, int(round(dur_b * gen_fps)))
            local_f = max(0, min(beat_frames - 1, int(round((t_sec - b["start"]) * gen_fps))))
            poster_cue = MographCue(
                id=f"rp_{b_idx}",
                primitive="retro_poster_elements",
                layer="foreground",
                start=float(b["start"]),
                end=float(b["end"]),
                params={
                    "pattern": patterns[b_idx % len(patterns)],
                    "bg_hex": bgs[b_idx % len(bgs)],
                    "text": b["headline"].upper(),
                    "stamp": f"PART {b_idx + 1}",
                    "accent_hex": accents[b_idx % len(accents)],
                },
            )
            rgba = renderer.render_cue_frame(poster_cue, local_f, beat_frames, out_w, out_h, gen_fps)
            rgb = rgba[:, :, :3].copy()
            # Cream outline lower subtitle bar
            sub = _draw_text_rgba(
                b["text"],
                w=out_w,
                h=out_h,
                font_family="Oswald",
                font_size=40,
                color_rgba=(255, 251, 235, 255),
                stroke_rgba=(20, 16, 16, 255),
                stroke_width=4,
                y_center=int(out_h * 0.84),
            )
            sa = sub[:, :, 3:4].astype(np.float32) / 255.0
            rgb = np.clip(sub[:, :, :3] * sa + rgb * (1.0 - sa), 0, 255).astype(np.uint8)
            shift = (f_idx * 37) % out_w
            g = np.roll(grain_tile, shift, axis=1)
            yield np.clip(rgb.astype(np.int16) + g, 0, 255).astype(np.uint8)

    rendered_mp4 = out_dir / "rendered.mp4"
    _encode_frames_with_audio(
        frame_iter=_iter_frames(),
        audio_wav=audio_wav,
        out_mp4=rendered_mp4,
        w=out_w,
        h=out_h,
        fps=gen_fps,
        vf_extra="fps=16,fps=30",
        watermark=watermark,
        settings=settings,
    )
    audio_wav.unlink(missing_ok=True)

    man, edl, rows = _build_manifest_and_edl(
        job_id=job_id,
        clip_id=clip_id,
        look_id="retro",
        out_w=out_w,
        out_h=out_h,
        aspect=aspect,
        duration_sec=total_dur,
        beats=beats,
        accent_hex=accent_hex,
        script_topic=script_topic,
        watermark=watermark,
    )
    man.save(out_dir / "manifest.json")
    (out_dir / "edl.json").write_text(edl.model_dump_json(indent=2), encoding="utf-8")
    return FacelessRenderResult(
        look_preset="retro",
        rendered_path=rendered_mp4,
        rendered_16x9_path=None,
        manifest=man,
        edl=edl,
        approval_table=rows,
        duration_sec=round(total_dur, 3),
    )


async def build_vox_collage_film(
    *,
    job_id: str,
    clip_id: str,
    out_dir: Path,
    script_topic: str = "How Cities Transformed Overnight",
    script_text: str | None = None,
    voiceover_path: Path | None = None,
    accent_hex: str = "#1F5FA8",
    watermark: bool = False,
    settings: Settings | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    images_transport: httpx.AsyncBaseTransport | None = None,
) -> FacelessRenderResult:
    """Render Vox Collage: torn-paper worlds + #FFFFFF object cutout + infographics -> dual 9:16 AND 16:9 exports."""
    settings = settings or get_settings()
    out_dir.mkdir(parents=True, exist_ok=True)
    worlds = ["1930s_ny", "paris_boulevard", "market_street", "hospital_town", "palace_courtyard", "office_district"]
    beats = _split_script_into_beats(script_topic=script_topic, script_text=script_text, min_beats=8, max_beats=12, sec_per_beat=2.6)
    total_dur = max(4.0, float(beats[-1]["end"]))

    # Optional LLM storyboard enrichment (short 8-12 beat factual copy)
    if (settings.openrouter_api_key or "").strip() or llm_transport is not None:
        try:
            url = f"{settings.openrouter_base_url.rstrip('/')}/chat/completions"
            client_kwargs: dict[str, Any] = {}
            if llm_transport is not None:
                client_kwargs["transport"] = llm_transport
            async with httpx.AsyncClient(**client_kwargs) as client:
                resp = await client.post(
                    url,
                    headers={"Authorization": f"Bearer {settings.openrouter_api_key or 'test-key'}", "Content-Type": "application/json"},
                    json={
                        "model": settings.openrouter_llm_model,
                        "messages": [
                            {"role": "system", "content": "Plan 8 concise archival documentary facts as JSON."},
                            {
                                "role": "user",
                                "content": f"Topic: {script_topic}. JSON: {{\"facts\": [{{\"headline\": str, \"text\": str, \"object_prompt\": str}}]}}",
                            },
                        ],
                        "max_tokens": 600,
                        "response_format": {"type": "json_object"},
                        "reasoning": {"effort": "none"},
                    },
                    timeout=10.0,
                )
                if resp.status_code < 400:
                    raw = _extract_json_payload(resp.json()["choices"][0]["message"]["content"])
                    facts = raw.get("facts") or []
                    if isinstance(facts, list) and len(facts) >= 4:
                        cur = 0.0
                        new_beats: list[dict[str, Any]] = []
                        for idx, f in enumerate(facts[:10]):
                            if not isinstance(f, dict) or not str(f.get("text") or "").strip():
                                continue
                            dur_b = 2.6
                            new_beats.append(
                                {
                                    "id": f"beat_{idx+1:02d}",
                                    "start": round(cur, 3),
                                    "end": round(cur + dur_b, 3),
                                    "text": str(f["text"]).strip(),
                                    "headline": str(f.get("headline") or f["text"]).strip()[:48],
                                    "accent": "",
                                    "object_prompt": str(f.get("object_prompt") or f"vintage {script_topic}"),
                                    "world_idx": idx % 6,
                                }
                            )
                            cur += dur_b
                        if len(new_beats) >= 4:
                            beats = new_beats
                            total_dur = max(4.0, float(beats[-1]["end"]))
        except Exception as exc:
            logger.debug("Vox Collage LLM storyboard skipped (%s); using deterministic facts", exc)

    # Generate isolated #FFFFFF cutouts up to dedicated MAX_VOX_GENERATED_ASSETS=5 cap (NEVER calling MODNet!)
    cutouts_dir = out_dir / "vox_cutouts"
    cutouts_dir.mkdir(parents=True, exist_ok=True)
    generated_count = 0
    total_asset_cost = 0.0
    beat_cutouts: list[np.ndarray] = []
    for idx, b in enumerate(beats):
        out_png = cutouts_dir / f"cutout_{idx:02d}.png"
        cost_acc: list[float] = []
        rgba, used_ai, cost_val = await generate_white_bg_object_cutout(
            prompt_subject=b["object_prompt"],
            out_png_path=out_png,
            settings=settings,
            assets_used_so_far=generated_count,
            images_transport=images_transport,
            cost_accumulator=cost_acc,
        )
        if used_ai:
            generated_count += 1
            total_asset_cost += cost_val
        beat_cutouts.append(rgba)

    audio_wav = out_dir / "vox_audio.wav"
    _write_guaranteed_48k_audio_wav(
        audio_wav,
        duration_sec=total_dur,
        voiceover_path=voiceover_path,
        sfx_times=[b["start"] for b in beats],
        mood="paper_calm",
    )

    fps = 30.0
    n_frames = max(2, int(round(total_dur * fps)))

    def _render_variant(aspect: Literal["9:16", "16:9"], out_mp4: Path) -> Path:
        vw, vh = (1080, 1920) if aspect == "9:16" else (1920, 1080)
        world_cache = {wid: _render_paper_backdrop_world(wid, vw, vh) for wid in worlds}

        def _iter_frames():
            for f_idx in range(n_frames):
                t_sec = f_idx / fps
                bi = 0
                for idx_b, b in enumerate(beats):
                    if b["start"] <= t_sec <= b["end"]:
                        bi = idx_b
                        break
                b = beats[bi]
                lp = min(1.0, max(0.0, (t_sec - b["start"]) / max(0.25, b["end"] - b["start"])))
                ease = 1.0 - (1.0 - lp) ** 3

                frame = world_cache[worlds[b["world_idx"] % 6]].copy()
                # Dashed-arc travel route / calendar / infographic overlay
                pil_ov = Image.new("RGBA", (vw, vh), (0, 0, 0, 0))
                od = ImageDraw.Draw(pil_ov)
                # Travel dashed arc across sky
                n_dots = int(round(12 * ease))
                for dk in range(n_dots):
                    dp = dk / 11.0
                    dx = int(vw * (0.16 + 0.68 * dp))
                    dy = int(vh * (0.30 - 0.10 * math.sin(math.pi * dp)))
                    od.ellipse([dx - 5, dy - 5, dx + 5, dy + 5], fill=(31, 95, 168, 220))
                # Progress timeline bar (dusk-to-dawn twist indicator)
                od.rectangle([int(vw * 0.15), int(vh * 0.88), int(vw * (0.15 + 0.70 * (t_sec / total_dur))), int(vh * 0.895)], fill=(31, 95, 168, 230))
                ov_arr = np.array(pil_ov, dtype=np.uint8)
                oa = ov_arr[:, :, 3:4].astype(np.float32) / 255.0
                frame = np.clip(ov_arr[:, :, :3] * oa + frame * (1.0 - oa), 0, 255).astype(np.uint8)

                # Composite torn-paper object cutout rising smoothly onto horizon
                cut = beat_cutouts[bi]
                target_sz = int(min(vw, vh) * (0.38 if aspect == "9:16" else 0.44))
                cut_rs = cv2.resize(cut, (target_sz, target_sz), interpolation=cv2.INTER_AREA)
                cx = vw // 2 - target_sz // 2
                cy = int(vh * (0.50 if aspect == "9:16" else 0.44) - target_sz // 2 + (1.0 - ease) * 70)
                cy = max(0, min(vh - target_sz, cy))
                roi = frame[cy : cy + target_sz, cx : cx + target_sz]
                ca = cut_rs[:, :, 3:4].astype(np.float32) / 255.0
                roi[:] = np.clip(cut_rs[:, :, :3] * ca + roi * (1.0 - ca), 0, 255).astype(np.uint8)

                # Archival blue headline banner
                head_rgba = _draw_text_rgba(
                    b["headline"],
                    w=vw,
                    h=vh,
                    font_family="Playfair Display",
                    font_size=50 if aspect == "9:16" else 56,
                    color_rgba=(24, 34, 48, 255),
                    y_center=int(vh * 0.74 if aspect == "9:16" else vh * 0.76),
                )
                ha = head_rgba[:, :, 3:4].astype(np.float32) / 255.0
                frame = np.clip(head_rgba[:, :, :3] * ha + frame * (1.0 - ha), 0, 255).astype(np.uint8)
                yield frame

        return _encode_frames_with_audio(
            frame_iter=_iter_frames(),
            audio_wav=audio_wav,
            out_mp4=out_mp4,
            w=vw,
            h=vh,
            fps=fps,
            watermark=watermark,
            settings=settings,
        )

    out_916 = _render_variant("9:16", out_dir / "rendered.mp4")
    out_169 = _render_variant("16:9", out_dir / "rendered_16x9.mp4")
    audio_wav.unlink(missing_ok=True)

    man, edl, rows = _build_manifest_and_edl(
        job_id=job_id,
        clip_id=clip_id,
        look_id="vox_collage",
        out_w=1080,
        out_h=1920,
        aspect="9:16",
        duration_sec=total_dur,
        beats=beats,
        accent_hex=accent_hex,
        script_topic=script_topic,
        watermark=watermark,
    )
    man.save(out_dir / "manifest.json")
    (out_dir / "edl.json").write_text(edl.model_dump_json(indent=2), encoding="utf-8")
    return FacelessRenderResult(
        look_preset="vox_collage",
        rendered_path=out_916,
        rendered_16x9_path=out_169,
        manifest=man,
        edl=edl,
        approval_table=rows,
        generated_assets_used=generated_count,
        asset_cost_usd=round(total_asset_cost, 6),
        duration_sec=round(total_dur, 3),
    )
