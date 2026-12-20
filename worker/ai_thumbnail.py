"""On-Demand AI Vertical Thumbnail Generator via OpenRouter (meta/muse-image-2 -> bytedance-seed/seedream-5-0-flash)."""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np

from backend.config import Settings, get_settings
from worker.manifest import AiThumbnailVariant, ClipManifest
from worker.thumbnail import TARGET_H, TARGET_W

logger = logging.getLogger(__name__)

OPENROUTER_IMAGES_TIMEOUT_SEC = 45.0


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


def build_ai_thumbnail_prompt(
    manifest: ClipManifest,
    *,
    style_hint: str | None = None,
    headline_override: str | None = None,
    custom_prompt: str | None = None,
) -> str:
    """Build a crisp 9:16 editorial YouTube Shorts / Reels cover prompt grounded on thumbnail_clean.jpg."""
    if custom_prompt and custom_prompt.strip():
        base = custom_prompt.strip()
    else:
        headline = (
            (headline_override or "").strip()
            or (manifest.thumbnail.thumbnail_text or "").strip()
            or (manifest.on_screen_hook or "").strip()
            or (manifest.hook_title or "").strip()
            or "WATCH THIS"
        )
        headline = " ".join(headline.split())[:60]
        base = (
            "Transform the reference frame into an eye-catching 9:16 vertical creator thumbnail "
            "for YouTube Shorts and Instagram Reels. Preserve the exact speaker likeness, pose, and "
            "facial expression from the reference image while enhancing cinematic studio lighting, "
            "subject-to-background separation, crisp skin detail, and subtle depth bokeh. "
            f'Integrate bold, high-contrast, ultra-legible editorial title typography reading "{headline}" '
            "strictly within the center-safe vertical framing (away from top 15% and bottom 25% UI overlays)."
        )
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


def _normalize_to_vertical_jpeg(img_bytes: bytes, dest_path: Path, quality: int = 92) -> Path:
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise AiThumbnailError("Returned image bytes could not be decoded as an image")
    if img.shape[1] != TARGET_W or img.shape[0] != TARGET_H:
        img = cv2.resize(img, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LANCZOS4)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(dest_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise AiThumbnailError(f"Failed writing normalized 9:16 JPEG to {dest_path}")
    return dest_path


def _is_retryable_status(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code < 600


async def generate_ai_thumbnail_for_clip(
    *,
    manifest: ClipManifest,
    clip_dir: Path,
    style_hint: str | None = None,
    headline_override: str | None = None,
    custom_prompt: str | None = None,
    settings: Settings | None = None,
    images_transport: httpx.AsyncBaseTransport | None = None,
) -> AiThumbnailResult:
    """Strictly on-demand AI 9:16 thumbnail generation from thumbnail_clean.jpg."""
    settings = settings or get_settings()
    max_thumbs = max(1, int(settings.max_ai_thumbs_per_clip))
    current_count = int(getattr(manifest.thumbnail, "ai_generation_count", 0) or 0)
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
        headline_override=headline_override,
        custom_prompt=custom_prompt,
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
                "aspect_ratio": "9:16",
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
    _normalize_to_vertical_jpeg(raw_image_bytes, variant_path, quality=92)

    # Set active display thumbnail_text.jpg while keeping thumbnail_clean.jpg completely untouched
    active_text_jpg = clip_dir / "thumbnail_text.jpg"
    active_text_jpg.write_bytes(variant_path.read_bytes())

    manifest.thumbnail.ai_generation_count = next_index
    manifest.thumbnail.ai_variants.append(
        AiThumbnailVariant(
            index=next_index,
            path=str(variant_path),
            prompt=prompt[:400],
            model_used=succeeded_model,
            cost_usd=round(cost_usd, 6),
        )
    )
    manifest.thumbnail.clean_path = str(clean_ref_path)
    manifest.thumbnail.rendered_path = str(active_text_jpg)

    return AiThumbnailResult(
        output_path=variant_path,
        model_used=succeeded_model,
        cost_usd=round(cost_usd, 6),
        prompt_used=prompt,
        ai_generation_count=next_index,
        remaining_for_clip=max(0, max_thumbs - next_index),
    )
