"""Official Clipu Branded RGBA PNG Watermark Asset Generator (Windows/Linux safe, zero drawtext)."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

# Supersample 3x for razor-sharp antialiased rounded edges, mascot mark, and typography
_SCALE = 3
_W = 172
_H = 54


def compute_watermark_rect(
    hook_bar: Any = None,
    width: int = 1080,
    height: int = 1920,
) -> dict[str, Any]:
    """Compute safe watermark PNG coordinates dynamically via canvas_safe_rect, avoiding hook_bar."""
    from worker.font_registry import canvas_safe_rect

    safe = canvas_safe_rect(width, height)
    wm_def = safe["watermark_default"]
    default_x = int(wm_def["x"])
    default_y = int(wm_def["y"])
    alt_y = int(wm_def["alt_y"])
    wm_w = int(wm_def["w"])
    wm_h = int(wm_def["h"])

    hb_enabled = False
    hb_y = float(safe["hook_y_default"])
    hb_scale = 1.0
    if hook_bar is not None:
        if isinstance(hook_bar, dict):
            hb_enabled = bool(hook_bar.get("enabled", False))
            hb_y = float(hook_bar.get("y_px", hb_y) or hb_y)
            hb_scale = float(hook_bar.get("scale", 1.0) or 1.0)
        else:
            hb_enabled = bool(getattr(hook_bar, "enabled", False))
            hb_y = float(getattr(hook_bar, "y_px", hb_y) or hb_y)
            hb_scale = float(getattr(hook_bar, "scale", 1.0) or 1.0)

    # Require >=24px breathing room above hook_bar top edge
    hook_top_est = hb_y - (65.0 * max(0.5, min(2.0, hb_scale)))
    if hb_enabled and (hb_y < default_y + wm_h + 96.0 or hook_top_est < (default_y + wm_h + 24.0)):
        return {
            "x": default_x,
            "y": alt_y,
            "w": wm_w,
            "h": wm_h,
            "anchor": "bottom_left",
        }
    return {
        "x": default_x,
        "y": default_y,
        "w": wm_w,
        "h": wm_h,
        "anchor": "top_left",
    }


def sync_clipu_watermark_assets(src_png: Path | None = None) -> list[Path]:
    """Copy canonical clipu_watermark.png to assets/watermark/ and frontend/public/."""
    root = Path(__file__).resolve().parent.parent
    canonical = src_png or (root / "assets" / "branding" / "clipu_watermark.png")
    if not canonical.exists():
        return []
    targets = [
        root / "assets" / "branding" / "clipu_watermark.png",
        root / "assets" / "watermark" / "clipu_watermark.png",
        root / "frontend" / "public" / "clipu-watermark.png",
    ]
    synced: list[Path] = []
    for dst in targets:
        try:
            if dst.resolve() != canonical.resolve():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(canonical, dst)
            synced.append(dst)
        except OSError as exc:
            logger.warning("Could not sync watermark PNG to %s (%s)", dst, exc)
    return synced


def _find_mascot_logo_path() -> Path | None:
    root = Path(__file__).resolve().parent.parent
    for cand in (
        root / "assets" / "branding" / "clipu_mascot.png",
        root / "frontend" / "public" / "mascots" / "hero.webp",
    ):
        if cand.exists() and cand.stat().st_size > 256:
            return cand
    return None


def _load_wordmark_font(size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    root = Path(__file__).resolve().parent.parent
    fonts_dir = root / "assets" / "fonts"
    for fname in ("Poppins-Bold.ttf", "Montserrat-Bold.ttf", "Inter-Bold.ttf", "arialbd.ttf"):
        fp = fonts_dir / fname
        if fp.exists():
            try:
                return ImageFont.truetype(str(fp), size_px)
            except Exception:
                continue
    try:
        from worker.font_registry import load_pil_font

        return load_pil_font("sans_bold", size_px, text="Clipu")
    except Exception:
        return ImageFont.load_default()


def _fill_rounded_rect(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    r: int,
    bgra: tuple[int, int, int, int],
) -> None:
    cv2.rectangle(canvas, (x0 + r, y0), (x1 - r, y1), bgra, -1, lineType=cv2.LINE_AA)
    cv2.rectangle(canvas, (x0, y0 + r), (x1, y1 - r), bgra, -1, lineType=cv2.LINE_AA)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(canvas, (cx, cy), r, bgra, -1, lineType=cv2.LINE_AA)


def _stroke_rounded_rect(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    r: int,
    bgra: tuple[int, int, int, int],
    thickness: int,
) -> None:
    cv2.line(canvas, (x0 + r, y0), (x1 - r, y0), bgra, thickness, lineType=cv2.LINE_AA)
    cv2.line(canvas, (x0 + r, y1), (x1 - r, y1), bgra, thickness, lineType=cv2.LINE_AA)
    cv2.line(canvas, (x0, y0 + r), (x0, y1 - r), bgra, thickness, lineType=cv2.LINE_AA)
    cv2.line(canvas, (x1, y0 + r), (x1, y1 - r), bgra, thickness, lineType=cv2.LINE_AA)
    cv2.ellipse(canvas, (x0 + r, y0 + r), (r, r), 180, 0, 90, bgra, thickness, lineType=cv2.LINE_AA)
    cv2.ellipse(canvas, (x1 - r, y0 + r), (r, r), 270, 0, 90, bgra, thickness, lineType=cv2.LINE_AA)
    cv2.ellipse(canvas, (x0 + r, y1 - r), (r, r), 90, 0, 90, bgra, thickness, lineType=cv2.LINE_AA)
    cv2.ellipse(canvas, (x1 - r, y1 - r), (r, r), 0, 0, 90, bgra, thickness, lineType=cv2.LINE_AA)


def ensure_clipu_watermark_png(output_path: Path | None = None, force: bool = False) -> Path:
    """Idempotently generate the official semi-transparent Clipu mascot+wordmark badge PNG (`172x54` BGRA)."""
    target = output_path or (Path(__file__).resolve().parent.parent / "assets" / "branding" / "clipu_watermark.png")
    if not force and target.exists() and target.stat().st_size > 512:
        if output_path is None:
            sync_clipu_watermark_assets(target)
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    sw, sh = _W * _SCALE, _H * _SCALE
    pil_canvas = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    draw = ImageDraw.Draw(pil_canvas)

    # Frosted dark pill (#171614 @ ~78% opacity) with crisp warm-white hairline border
    pad = 2 * _SCALE
    radius = 15 * _SCALE
    draw.rounded_rectangle(
        [pad, pad, sw - pad - 1, sh - pad - 1],
        radius=radius,
        fill=(23, 22, 20, 198),
        outline=(252, 251, 248, 86),
        width=max(2, int(1.2 * _SCALE)),
    )

    mascot_path = _find_mascot_logo_path()
    icon_box = 42 * _SCALE
    icon_x0 = 10 * _SCALE
    icon_y0 = (sh - icon_box) // 2

    if mascot_path is not None:
        try:
            with Image.open(mascot_path) as raw_m:
                m_rgba = raw_m.convert("RGBA")
                bbox = m_rgba.getbbox()
                if bbox:
                    m_rgba = m_rgba.crop(bbox)
                mw, mh = m_rgba.size
                scale_fit = min(icon_box / max(1, mw), icon_box / max(1, mh))
                nw = max(1, int(round(mw * scale_fit)))
                nh = max(1, int(round(mh * scale_fit)))
                m_resized = m_rgba.resize((nw, nh), Image.Resampling.LANCZOS)
                px = icon_x0 + (icon_box - nw) // 2
                py = (sh - nh) // 2
                pil_canvas.alpha_composite(m_resized, (px, py))
                right_of_icon = icon_x0 + icon_box + 5 * _SCALE
        except Exception as exc:
            logger.debug("Mascot logo composite failed (%s); falling back to vector mark", exc)
            mascot_path = None

    if mascot_path is None:
        # Geometric fallback mark if mascot file is absent
        np_fb = cv2.cvtColor(np.array(pil_canvas), cv2.COLOR_RGBA2BGRA)
        fb_sz = 36 * _SCALE
        fb_y0 = (sh - fb_sz) // 2
        _fill_rounded_rect(np_fb, icon_x0, fb_y0, icon_x0 + fb_sz, fb_y0 + fb_sz, 9 * _SCALE, (38, 72, 229, 245))
        _stroke_rounded_rect(
            np_fb,
            icon_x0 + 10 * _SCALE,
            fb_y0 + 6 * _SCALE,
            icon_x0 + fb_sz - 10 * _SCALE,
            fb_y0 + fb_sz - 6 * _SCALE,
            3 * _SCALE,
            (248, 251, 252, 255),
            max(2, int(2.2 * _SCALE)),
        )
        tri = np.array(
            [
                [icon_x0 + 15 * _SCALE, fb_y0 + 13 * _SCALE],
                [icon_x0 + 15 * _SCALE, fb_y0 + 23 * _SCALE],
                [icon_x0 + 23 * _SCALE, fb_y0 + 18 * _SCALE],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(np_fb, [tri], (248, 251, 252, 255), lineType=cv2.LINE_AA)
        pil_canvas = Image.fromarray(cv2.cvtColor(np_fb, cv2.COLOR_BGRA2RGBA), mode="RGBA")
        draw = ImageDraw.Draw(pil_canvas)
        right_of_icon = icon_x0 + fb_sz + 10 * _SCALE

    # Render bold "Clipu" wordmark matching the app header typography
    word_font = _load_wordmark_font(int(round(29.0 * _SCALE)))
    word_text = "Clipu"
    tb = draw.textbbox((0, 0), word_text, font=word_font)
    tw = tb[2] - tb[0]
    th = tb[3] - tb[1]
    avail_right = sw - 11 * _SCALE
    tx = right_of_icon + max(0, (avail_right - right_of_icon - tw) // 2) - tb[0]
    ty = (sh - th) // 2 - tb[1] - int(0.5 * _SCALE)
    # Subtle soft drop shadow for legibility + warm white wordmark (#FCFBF8)
    draw.text((tx, ty + _SCALE), word_text, font=word_font, fill=(0, 0, 0, 120))
    draw.text((tx, ty), word_text, font=word_font, fill=(252, 251, 248, 250))

    resized = pil_canvas.resize((_W, _H), Image.Resampling.LANCZOS)
    resized.save(target, format="PNG")
    if not target.exists() or target.stat().st_size == 0:
        raise RuntimeError(f"Failed writing watermark PNG at {target}")
    logger.info("Generated official Clipu mascot watermark PNG at %s", target)
    if output_path is None:
        sync_clipu_watermark_assets(target)
    return target
