"""On-Demand AI Vertical Thumbnail Generator via OpenRouter (meta/muse-image-2 -> bytedance-seed/seedream-5-0-flash)."""

from __future__ import annotations

import base64
import hashlib
import logging
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import httpx
import numpy as np

from backend.config import Settings, get_settings
from worker.manifest import AiThumbnailVariant, ClipManifest
from worker.thumbnail import TARGET_H, TARGET_W

logger = logging.getLogger(__name__)

OPENROUTER_IMAGES_TIMEOUT_SEC = 45.0
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

STYLE_PRESET_PROMPTS: dict[str, str] = {
    "podcast_contrast": "Warm studio rim lighting, dramatic contrast backdrop, editorial creator podcast aesthetic",
    "bold_creator": "Punchy neon edge light, sharp subject separation, high-energy YouTube creator cover aesthetic",
    "minimal_editorial": "Clean warm paper editorial aesthetic, soft diffused key light, calm modern typography framing",
    "dramatic_spotlight": "Moody dark cinema spotlight, crisp facial highlights, shallow depth-of-field bokeh",
}


class AiThumbnailLimitError(RuntimeError):
    """Raised when clip exceeds MAX_AI_THUMBS_PER_CLIP."""


class AiThumbnailError(RuntimeError):
    """Raised when both primary and fallback OpenRouter image models fail."""


@dataclass
class AiThumbnailResult:
    output_path: Path
    model_used: str
    cost_usd: float
    prompt_used: str
    ai_generation_count: int
    remaining_for_clip: int
    aspect_ratio: str = "9:16"
    cached: bool = False
    canonical_path: Path | None = None


def _resolve_headline_text(
    manifest: ClipManifest,
    *,
    headline_text: str | None = None,
    headline_override: str | None = None,
) -> str:
    raw = (
        (headline_text or "").strip()
        or (headline_override or "").strip()
        or (manifest.thumbnail.thumbnail_text or "").strip()
        or (manifest.on_screen_hook or "").strip()
        or (manifest.hook_title or "").strip()
        or "WATCH THIS"
    )
    return " ".join(raw.split())[:80]


def build_ai_thumbnail_prompt(
    manifest: ClipManifest,
    *,
    style_hint: str | None = None,
    style_preset: str | None = None,
    headline_text: str | None = None,
    headline_override: str | None = None,
    custom_prompt: str | None = None,
    aspect_ratio: Literal["9:16", "16:9"] = "9:16",
    suppress_ai_text: bool | None = None,
) -> str:
    """Build a crisp 9:16 or 16:9 creator cover prompt grounded on thumbnail_clean.jpg."""
    headline = _resolve_headline_text(
        manifest,
        headline_text=headline_text,
        headline_override=headline_override,
    )
    has_devanagari = bool(_DEVANAGARI_RE.search(headline))
    no_text = has_devanagari if suppress_ai_text is None else bool(suppress_ai_text)
    ratio_desc = "16:9 horizontal YouTube widescreen thumbnail" if aspect_ratio == "16:9" else "9:16 vertical creator thumbnail for YouTube Shorts and Instagram Reels"

    if custom_prompt and custom_prompt.strip():
        base = custom_prompt.strip()
        if no_text:
            base = f"{base} Do NOT render any text, letters, words, or typography anywhere on the image."
    else:
        if no_text:
            text_clause = (
                "Do NOT render any text, letters, words, watermarks, or typography anywhere in the image. "
                "Leave clean negative space in the lower/upper third for clean post-composited title text."
            )
        else:
            text_clause = (
                f'Integrate bold, high-contrast, ultra-legible editorial title typography reading "{headline}" '
                + (
                    "cleanly balanced to one side away from the speaker face."
                    if aspect_ratio == "16:9"
                    else "strictly within the center-safe vertical framing (away from top 15% and bottom 25% UI overlays)."
                )
            )
        base = (
            f"Transform the reference frame into an eye-catching {ratio_desc}. Preserve the exact speaker likeness, pose, and "
            "facial expression from the reference image while enhancing cinematic studio lighting, "
            "subject-to-background separation, crisp skin detail, and subtle depth bokeh. "
            + text_clause
        )
    preset_desc = STYLE_PRESET_PROMPTS.get((style_preset or "").strip().lower(), "")
    if preset_desc:
        base = f"{base} Visual preset: {preset_desc}."
    if style_hint and style_hint.strip():
        base = f"{base} Aesthetic style direction: {style_hint.strip()}."
    return base


def _encode_reference_jpeg_base64(clean_thumb_path: Path) -> str:
    """Read thumbnail_clean.jpg and return base64-encoded JPEG string."""
    if not clean_thumb_path.exists():
        raise FileNotFoundError(f"Reference frame not found: {clean_thumb_path}")
    raw = clean_thumb_path.read_bytes()
    if not raw:
        raise AiThumbnailError("Reference thumbnail_clean.jpg is empty.")
    return base64.b64encode(raw).decode("ascii")


def _extract_image_bytes(
    data: dict[str, Any],
    *,
    headers: dict[str, str],
    transport: httpx.AsyncBaseTransport | None = None,
) -> bytes:
    """Extract JPEG bytes from OpenRouter `/images` response (`b64_json`, `data:` URL, or HTTP URL)."""
    items = data.get("data") or []
    if not isinstance(items, list) or not items:
        raise AiThumbnailError("Empty image list in OpenRouter /images payload")

    first = items[0] if isinstance(items[0], dict) else {}
    b64 = first.get("b64_json")
    if isinstance(b64, str) and b64.strip():
        payload_b64 = b64.split(",", 1)[1] if b64.startswith("data:") and "," in b64 else b64
        decoded = base64.b64decode(payload_b64)
        if decoded:
            return decoded

    url_val: str = ""
    if isinstance(first.get("url"), str):
        url_val = first["url"].strip()
    elif isinstance(first.get("image_url"), dict):
        url_val = str(first["image_url"].get("url") or "").strip()

    if url_val.startswith("data:") and "," in url_val:
        decoded = base64.b64decode(url_val.split(",", 1)[1])
        if decoded:
            return decoded

    if url_val.startswith("http://") or url_val.startswith("https://"):
        with httpx.Client(timeout=30.0, follow_redirects=True, transport=transport) as dl_client:
            dl_resp = dl_client.get(url_val, headers={"User-Agent": "Clipu/1.0"})
            dl_resp.raise_for_status()
            if dl_resp.content:
                return dl_resp.content

    raise AiThumbnailError("OpenRouter /images payload contained neither b64_json nor valid image URL")


def _normalize_thumbnail_jpeg(
    img_bytes: bytes,
    dest_path: Path,
    *,
    target_w: int = TARGET_W,
    target_h: int = TARGET_H,
    quality: int = 92,
) -> Path:
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise AiThumbnailError("Returned image bytes could not be decoded as an image")
    if img.shape[1] != target_w or img.shape[0] != target_h:
        img = cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(dest_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise AiThumbnailError(f"Failed writing normalized {target_w}x{target_h} JPEG to {dest_path}")
    return dest_path


def _composite_devanagari_headline(
    image_path: Path,
    headline: str,
    *,
    fonts_dir: Path,
    target_w: int,
    target_h: int,
) -> Path:
    """Composite crisp Devanagari headline onto a clean AI background using Pillow RAQM or FFmpeg libass shaping."""
    clean_text = " ".join(headline.split()).strip()
    if not clean_text:
        return image_path

    # Attempt 1: Pillow with HarfBuzz/Raqm complex shaping + NotoSansDevanagari-Bold.ttf
    try:
        from PIL import Image, ImageDraw, ImageFont, features  # type: ignore

        font_path = fonts_dir / "NotoSansDevanagari-Bold.ttf"
        if font_path.exists() and features.check("raqm"):
            img = Image.open(image_path).convert("RGBA")
            font_size = max(44, int(target_h * (0.048 if target_h > target_w else 0.088)))
            font = ImageFont.truetype(str(font_path), size=font_size, layout_engine=ImageFont.Layout.RAQM)
            words = clean_text.split()
            mid = max(1, (len(words) + 1) // 2) if len(words) > 2 else len(words)
            lines = [" ".join(words[:mid])]
            if mid < len(words):
                lines.append(" ".join(words[mid:]))
            draw = ImageDraw.Draw(img, "RGBA")
            max_line_w = 0
            line_h = int(font_size * 1.38)
            for ln in lines:
                bbox = draw.textbbox((0, 0), ln, font=font)
                max_line_w = max(max_line_w, bbox[2] - bbox[0])
            pad_x, pad_y = 32, 22
            box_w = min(target_w - 80, max_line_w + pad_x * 2)
            box_h = line_h * len(lines) + pad_y * 2
            bx0 = (target_w - box_w) // 2
            by0 = int(target_h * (0.72 if target_h > target_w else 0.74)) - box_h // 2
            draw.rounded_rectangle(
                [bx0, by0, bx0 + box_w, by0 + box_h],
                radius=20,
                fill=(18, 17, 15, 215),
                outline=(250, 204, 21, 235),
                width=4,
            )
            cur_y = by0 + pad_y
            for ln in lines:
                bbox = draw.textbbox((0, 0), ln, font=font)
                tw = bbox[2] - bbox[0]
                tx = (target_w - tw) // 2
                draw.text((tx + 2, cur_y + 2), ln, font=font, fill=(0, 0, 0, 220))
                draw.text((tx, cur_y), ln, font=font, fill=(254, 240, 138, 255))
                cur_y += line_h
            img.convert("RGB").save(image_path, format="JPEG", quality=92)
            return image_path
    except Exception as exc:
        logger.debug("Pillow RAQM Devanagari overlay skipped (%s); trying libass shaping", exc)

    # Attempt 2: FFmpeg single-frame libass HarfBuzz shaping (works reliably on Windows & Linux)
    try:
        from worker.renderer import _escape_ass_filter_path

        words = clean_text.split()
        if len(words) > 2:
            mid = (len(words) + 1) // 2
            ass_text = f"{' '.join(words[:mid])}\\N{' '.join(words[mid:])}"
        else:
            ass_text = clean_text
        font_size = max(56, int(target_h * (0.048 if target_h > target_w else 0.088)))
        pos_y = int(target_h * 0.78)
        ass_content = (
            "[Script Info]\n"
            "ScriptType: v4.00+\n"
            f"PlayResX: {target_w}\n"
            f"PlayResY: {target_h}\n\n"
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: DevCover,Noto Sans Devanagari,{font_size},&H008AF0FE,&H00FFFFFF,&H0012110F,&HC812110F,"
            "1,0,0,0,100,100,0,0,3,14,0,5,60,60,40,1\n\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            f"Dialogue: 0,0:00:00.00,0:00:05.00,DevCover,,0,0,0,,{{\\an5\\pos({target_w // 2},{pos_y})\\fsp0}}{ass_text}\n"
        )
        with tempfile.TemporaryDirectory(prefix="clipu_devcover_") as td:
            ass_p = Path(td) / "cover.ass"
            out_p = Path(td) / "out.jpg"
            ass_p.write_text(ass_content, encoding="utf-8")
            esc_ass = _escape_ass_filter_path(ass_p)
            esc_fonts = _escape_ass_filter_path(fonts_dir)
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(image_path),
                    "-vf",
                    f"ass='{esc_ass}':fontsdir='{esc_fonts}':shaping=complex",
                    "-frames:v",
                    "1",
                    "-q:v",
                    "2",
                    str(out_p),
                ],
                capture_output=True,
                timeout=20,
            )
            if proc.returncode == 0 and out_p.exists() and out_p.stat().st_size > 0:
                image_path.write_bytes(out_p.read_bytes())
                return image_path
    except Exception as exc:
        logger.warning("Devanagari libass cover overlay fallback failed (%s)", exc)

    return image_path


def _is_retryable_status(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code < 600


async def generate_ai_thumbnail_for_clip(
    *,
    manifest: ClipManifest,
    clip_dir: Path,
    style_hint: str | None = None,
    style_preset: str | None = None,
    headline_text: str | None = None,
    headline_override: str | None = None,
    custom_prompt: str | None = None,
    aspect_ratio: Literal["9:16", "16:9"] = "9:16",
    regenerate: bool = False,
    settings: Settings | None = None,
    images_transport: httpx.AsyncBaseTransport | None = None,
) -> AiThumbnailResult:
    """Strictly on-demand AI 9:16 or 16:9 thumbnail generation from thumbnail_clean.jpg with caching."""
    settings = settings or get_settings()
    ratio: Literal["9:16", "16:9"] = "16:9" if aspect_ratio == "16:9" else "9:16"
    target_w, target_h = (1280, 720) if ratio == "16:9" else (TARGET_W, TARGET_H)
    canonical_name = "thumbnail_ai_16x9.jpg" if ratio == "16:9" else "thumbnail_ai_9x16.jpg"
    canonical_path = clip_dir / canonical_name

    resolved_headline = _resolve_headline_text(
        manifest,
        headline_text=headline_text,
        headline_override=headline_override,
    )
    cache_raw = "|".join(
        [
            ratio,
            resolved_headline,
            (style_preset or "").strip().lower(),
            (style_hint or "").strip(),
            (custom_prompt or "").strip(),
        ]
    )
    cache_key = hashlib.sha256(cache_raw.encode("utf-8")).hexdigest()[:16]

    max_thumbs = max(1, int(settings.max_ai_thumbs_per_clip))
    current_count = int(getattr(manifest.thumbnail, "ai_generation_count", 0) or 0)

    if not regenerate:
        for var in reversed(manifest.thumbnail.ai_variants or []):
            if getattr(var, "cache_key", "") == cache_key and getattr(var, "aspect_ratio", "9:16") == ratio:
                var_path = Path(var.path)
                hit_path = canonical_path if canonical_path.exists() else (var_path if var_path.exists() else None)
                if hit_path is not None:
                    return AiThumbnailResult(
                        output_path=hit_path,
                        model_used=var.model_used or settings.openrouter_thumb_primary_model,
                        cost_usd=0.0,
                        prompt_used=var.prompt or "",
                        ai_generation_count=current_count,
                        remaining_for_clip=max(0, max_thumbs - current_count),
                        aspect_ratio=ratio,
                        cached=True,
                        canonical_path=canonical_path if canonical_path.exists() else hit_path,
                    )

    if current_count >= max_thumbs:
        raise AiThumbnailLimitError(
            f"AI thumbnail limit reached ({current_count}/{max_thumbs} generated for this clip)."
        )

    if not (settings.openrouter_api_key or "").strip() and images_transport is None:
        raise AiThumbnailError(
            "OPENROUTER_API_KEY is not configured in .env; cannot generate AI thumbnails."
        )

    clean_ref_path = clip_dir / "thumbnail_clean.jpg"
    if not clean_ref_path.exists():
        cand_path = Path(manifest.thumbnail.clean_path) if manifest.thumbnail.clean_path else None
        if cand_path and cand_path.exists():
            clean_ref_path = cand_path
        else:
            raise FileNotFoundError(
                f"Reference thumbnail_clean.jpg missing in {clip_dir}; re-render clip first."
            )

    ref_b64 = _encode_reference_jpeg_base64(clean_ref_path)
    prompt = build_ai_thumbnail_prompt(
        manifest,
        style_hint=style_hint,
        style_preset=style_preset,
        headline_text=headline_text,
        headline_override=headline_override,
        custom_prompt=custom_prompt,
        aspect_ratio=ratio,
    )

    endpoint = f"{settings.openrouter_base_url.rstrip('/')}/images"
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key or 'test-openrouter-key'}",
        "Content-Type": "application/json",
        "HTTP-Referer": settings.frontend_base_url or "https://clipu.app",
        "X-Title": "Clipu",
    }

    models_to_try = [settings.openrouter_thumb_primary_model]
    if (
        settings.openrouter_thumb_fallback_model
        and settings.openrouter_thumb_fallback_model != settings.openrouter_thumb_primary_model
    ):
        models_to_try.append(settings.openrouter_thumb_fallback_model)

    last_err: Exception | None = None
    succeeded_model = ""
    raw_image_bytes = b""
    cost_usd = 0.0

    async with httpx.AsyncClient(
        timeout=OPENROUTER_IMAGES_TIMEOUT_SEC,
        transport=images_transport,
    ) as client:
        for attempt_idx, model_slug in enumerate(models_to_try):
            payload: dict[str, Any] = {
                "model": model_slug,
                "prompt": prompt,
                "input_references": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{ref_b64}"},
                    }
                ],
                "aspect_ratio": ratio,
                "resolution": "1K",
                "output_format": "jpeg",
                "n": 1,
            }
            try:
                resp = await client.post(endpoint, headers=headers, json=payload)
                if resp.status_code >= 400:
                    err_txt = resp.text[:400]
                    logger.warning(
                        "OpenRouter AI thumbnail model=%s failed status=%s attempt=%d body=%s",
                        model_slug,
                        resp.status_code,
                        attempt_idx + 1,
                        err_txt,
                    )
                    if attempt_idx == 0 and len(models_to_try) > 1 and _is_retryable_status(resp.status_code):
                        last_err = AiThumbnailError(f"{model_slug} HTTP {resp.status_code}: {err_txt}")
                        continue
                    # Even on non-5xx/429 (e.g. 404/400 model error), still try fallback once if available
                    if attempt_idx == 0 and len(models_to_try) > 1:
                        last_err = AiThumbnailError(f"{model_slug} HTTP {resp.status_code}: {err_txt}")
                        continue
                    raise AiThumbnailError(f"OpenRouter thumbnail generation failed ({resp.status_code}): {err_txt}")

                resp_json = resp.json()
                raw_image_bytes = _extract_image_bytes(
                    resp_json,
                    headers=headers,
                    transport=images_transport,
                )
                usage = resp_json.get("usage") or {}
                cost_usd = float(usage.get("cost") or (0.01 if "muse-image" in model_slug else 0.018))
                succeeded_model = model_slug
                logger.info(
                    "OpenRouter AI thumbnail succeeded clip=%s model=%s cost_usd=%.5f",
                    manifest.clip_id,
                    succeeded_model,
                    cost_usd,
                )
                break
            except (httpx.TimeoutException, httpx.TransportError, AiThumbnailError, ValueError) as exc:
                last_err = exc
                logger.warning(
                    "OpenRouter AI thumbnail attempt=%d model=%s error=%s",
                    attempt_idx + 1,
                    model_slug,
                    exc,
                )
                if attempt_idx < len(models_to_try) - 1:
                    continue
                raise AiThumbnailError(
                    f"AI thumbnail generation failed across primary and fallback models: {exc}"
                ) from exc

    if not raw_image_bytes or not succeeded_model:
        raise AiThumbnailError(f"AI thumbnail generation failed: {last_err}")

    next_index = current_count + 1
    variant_path = clip_dir / f"thumb_ai_{next_index}.jpg"
    _normalize_thumbnail_jpeg(raw_image_bytes, variant_path, target_w=target_w, target_h=target_h, quality=92)
    if _DEVANAGARI_RE.search(resolved_headline) and not (custom_prompt and custom_prompt.strip()):
        _composite_devanagari_headline(
            variant_path,
            resolved_headline,
            fonts_dir=settings.assets_fonts_dir,
            target_w=target_w,
            target_h=target_h,
        )

    canonical_path.parent.mkdir(parents=True, exist_ok=True)
    canonical_path.write_bytes(variant_path.read_bytes())

    # Set active display thumbnail_text.jpg for 9:16 covers while keeping thumbnail_clean.jpg untouched
    active_text_jpg = clip_dir / "thumbnail_text.jpg"
    if ratio == "9:16":
        active_text_jpg.write_bytes(variant_path.read_bytes())
        manifest.thumbnail.rendered_path = str(active_text_jpg)

    manifest.thumbnail.ai_generation_count = next_index
    manifest.thumbnail.ai_variants.append(
        AiThumbnailVariant(
            index=next_index,
            path=str(variant_path),
            prompt=prompt[:400],
            model_used=succeeded_model,
            cost_usd=round(cost_usd, 6),
            aspect_ratio=ratio,
            style_preset=(style_preset or "").strip(),
            headline_text=resolved_headline,
            cache_key=cache_key,
        )
    )
    manifest.thumbnail.clean_path = str(clean_ref_path)

    return AiThumbnailResult(
        output_path=variant_path,
        model_used=succeeded_model,
        cost_usd=round(cost_usd, 6),
        prompt_used=prompt,
        ai_generation_count=next_index,
        remaining_for_clip=max(0, max_thumbs - next_index),
        aspect_ratio=ratio,
        cached=False,
        canonical_path=canonical_path,
    )
