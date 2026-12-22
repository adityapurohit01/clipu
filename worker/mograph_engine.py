"""Pure-Python Procedural 2D/2.5D Motion-Graphics Engine (14 Primitives + Sparse RGBA Burst Overlays).

Zero Remotion / Zero Chromium. Runs strictly in Pillow + NumPy + OpenCV + FFmpeg (< 500 MB RAM).
"""

from __future__ import annotations

import hashlib
import logging
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, features as pil_features

from worker.edl_schema import MographCue
from worker.font_registry import (
    DEFAULT_FONTS_DIR,
    canvas_safe_rect,
    contains_devanagari,
    escape_ffmpeg_filter_path,
    load_pil_font,
    resolve_ass_font_name,
)

logger = logging.getLogger(__name__)


# --- Easing Math ---


def clamp01(t: float) -> float:
    return 0.0 if t <= 0.0 else (1.0 if t >= 1.0 else float(t))


def ease_out_cubic(u: float) -> float:
    x = clamp01(u)
    return 1.0 - (1.0 - x) ** 3


def overshoot_back(u: float, s: float = 1.70158) -> float:
    x = clamp01(u) - 1.0
    return 1.0 + (s + 1.0) * (x ** 3) + s * (x ** 2)


def spring_pop(u: float) -> float:
    x = clamp01(u)
    if x == 0.0 or x == 1.0:
        return x
    return 1.0 - math.exp(-6.5 * x) * math.cos(10.0 * x)


def hex_to_rgba(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    raw = (hex_color or "#FFFFFF").strip().lstrip("#")
    if len(raw) == 3:
        raw = "".join(ch * 2 for ch in raw)
    if len(raw) != 6:
        return (255, 255, 255, alpha)
    try:
        return (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16), max(0, min(255, int(alpha))))
    except ValueError:
        return (255, 255, 255, alpha)


def _hex_to_ass_bgr(hex_color: str) -> str:
    r, g, b, _ = hex_to_rgba(hex_color, 255)
    return f"&H00{b:02X}{g:02X}{r:02X}"


# --- Devanagari-Safe Text Plate Rendering ---

_DEV_TEXT_CACHE: dict[str, Image.Image] = {}


def render_text_plate_rgba(
    text: str,
    font_size: int,
    color_hex: str = "#FFFFFF",
    *,
    role: str = "sans_bold",
    outline_hex: str = "#000000",
    outline_px: int = 0,
    max_width: int = 800,
    fonts_dir: Path | None = None,
    custom_font_path: Path | None = None,
) -> Image.Image:
    """Render crisp RGBA text plate, using FFmpeg libass HarfBuzz for Devanagari when RAQM is False."""
    clean = " ".join((text or "").split()).strip()
    if not clean:
        return Image.new("RGBA", (8, 8), (0, 0, 0, 0))

    has_dev = contains_devanagari(clean)
    raqm_ok = False
    try:
        raqm_ok = bool(pil_features.check("raqm"))
    except Exception:
        raqm_ok = False

    if has_dev and not raqm_ok:
        # Scale ASS Fontsize by ~1.72x so libass HarfBuzz pixel height matches Pillow's exact TTF em-height 1:1
        ass_fs = max(18, int(round(font_size * 1.72)))
        cache_key = hashlib.sha256(
            f"v4|{clean}|{ass_fs}|{color_hex}|{outline_hex}|{outline_px}|{max_width}".encode("utf-8")
        ).hexdigest()[:20]
        cached = _DEV_TEXT_CACHE.get(cache_key)
        if cached is not None:
            return cached.copy()

        f_dir = fonts_dir or DEFAULT_FONTS_DIR
        plate_w = max(260, min(1920, max_width + 160))
        plate_h = max(160, int(round(ass_fs * 2.4)) + outline_px * 4)
        ass_font = resolve_ass_font_name(role, text=clean)
        prim = _hex_to_ass_bgr(color_hex)
        outl = _hex_to_ass_bgr(outline_hex)
        esc_txt = clean.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")
        ass_content = (
            "[Script Info]\n"
            "ScriptType: v4.00+\n"
            f"PlayResX: {plate_w}\n"
            f"PlayResY: {plate_h}\n"
            "WrapStyle: 2\n\n"
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: DevPlate,{ass_font},{ass_fs},{prim},{prim},{outl},&H00000000,"
            f"1,0,0,0,100,100,0,0,1,{max(0, int(outline_px))},0,5,20,20,10,1\n\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
            f"Dialogue: 0,0:00:00.00,0:00:01.00,DevPlate,,0,0,0,,{{\\an5\\pos({plate_w // 2},{plate_h // 2})\\fsp0}}{esc_txt}\n"
        )
        try:
            with tempfile.TemporaryDirectory(prefix="clipu_devplate_") as td:
                ass_p = Path(td) / "plate.ass"
                png_p = Path(td) / "plate.png"
                ass_p.write_text(ass_content, encoding="utf-8")
                esc_ass = escape_ffmpeg_filter_path(ass_p)
                esc_fonts = escape_ffmpeg_filter_path(f_dir)
                vf_expr = (
                    f"ass='{esc_ass}':fontsdir='{esc_fonts}':shaping=complex:alpha=1"
                )
                proc = subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        f"color=c=black@0.0:s={plate_w}x{plate_h}:r=30:d=0.1,format=rgba",
                        "-vf",
                        vf_expr,
                        "-frames:v",
                        "1",
                        str(png_p),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                if proc.returncode == 0 and png_p.exists():
                    img = Image.open(png_p).convert("RGBA")
                    bbox = img.getbbox()
                    if bbox:
                        pad = 6
                        crop_box = (
                            max(0, bbox[0] - pad),
                            max(0, bbox[1] - pad),
                            min(img.width, bbox[2] + pad),
                            min(img.height, bbox[3] + pad),
                        )
                        img = img.crop(crop_box)
                    if len(_DEV_TEXT_CACHE) > 64:
                        _DEV_TEXT_CACHE.clear()
                    _DEV_TEXT_CACHE[cache_key] = img.copy()
                    return img
        except Exception as exc:
            logger.debug("FFmpeg Devanagari plate fallback triggered (%s)", exc)

    font = load_pil_font(role, font_size, text=clean, fonts_dir=fonts_dir, custom_font_path=custom_font_path)
    dummy = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    d0 = ImageDraw.Draw(dummy)
    try:
        bbox = d0.textbbox((0, 0), clean, font=font, stroke_width=max(0, int(outline_px)))
        tw = max(8, bbox[2] - bbox[0])
        th = max(8, bbox[3] - bbox[1])
        ox, oy = -bbox[0], -bbox[1]
    except Exception:
        tw = max(8, int(len(clean) * font_size * 0.6))
        th = int(font_size * 1.3)
        ox, oy = 0, 0

    pad = max(6, int(outline_px) + 4)
    img = Image.new("RGBA", (tw + pad * 2, th + pad * 2), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    fg = hex_to_rgba(color_hex, 255)
    sw = max(0, int(outline_px))
    stroke_fill = hex_to_rgba(outline_hex, 255) if sw > 0 else None
    draw.text(
        (pad + ox, pad + oy),
        clean,
        font=font,
        fill=fg,
        stroke_width=sw,
        stroke_fill=stroke_fill,
    )
    return img


def render_mixed_accent_plate_rgba(
    text: str,
    font_size: int,
    *,
    base_hex: str = "#FFF8E7",
    accent_hex: str = "#F5C451",
    base_role: str = "sans_bold",
    accent_role: str = "serif_italic",
    outline_hex: str = "#14110B",
    outline_px: int = 2,
    max_width: int = 760,
    accent_words: Sequence[str] | None = None,
    fonts_dir: Path | None = None,
) -> Image.Image:
    """Render mixed Sans Bold + Gold Italic Serif inline emphasis (OrionEdits Aurora signature), Devanagari-safe."""
    clean = " ".join(str(text or "").split()).strip()
    if not clean:
        clean = "INSIGHT"

    # Devanagari / complex scripts delegate straight to HarfBuzz/FFmpeg plate for 100% matra fidelity
    if contains_devanagari(clean):
        stripped = clean.replace("*", "")
        return render_text_plate_rgba(
            stripped,
            font_size,
            base_hex,
            role="sans_bold",
            outline_hex=outline_hex,
            outline_px=outline_px,
            max_width=max_width,
            fonts_dir=fonts_dir,
        )

    # Parse inline *starred* tokens OR explicit accent_words; fallback highlights strongest non-stopword
    explicit_acc = {w.strip().lower() for w in (accent_words or []) if str(w).strip()}
    raw_tokens = clean.split(" ")
    tokens: list[tuple[str, bool]] = []
    any_marked = any("*" in tok for tok in raw_tokens)
    for tok in raw_tokens:
        is_acc = False
        disp = tok
        if "*" in tok:
            is_acc = True
            disp = tok.replace("*", "")
        elif explicit_acc:
            norm = "".join(ch for ch in tok.lower() if ch.isalnum())
            if norm and norm in explicit_acc:
                is_acc = True
        if disp:
            tokens.append((disp, is_acc))

    if not any_marked and not explicit_acc and tokens:
        stop = {"the", "a", "an", "is", "are", "was", "to", "of", "and", "in", "it", "for", "that", "this", "your", "you"}
        cands = [i for i, (w, _) in enumerate(tokens) if w.lower().strip(".,!?\"'") not in stop and len(w) >= 3]
        if cands:
            pick = cands[len(cands) // 2]
            tokens[pick] = (tokens[pick][0], True)

    f_base = load_pil_font(base_role, font_size, text=clean, fonts_dir=fonts_dir)
    f_acc = load_pil_font(accent_role, int(round(font_size * 1.06)), text=clean, fonts_dir=fonts_dir)
    dummy = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    d0 = ImageDraw.Draw(dummy)
    space_w = max(8, int(round(font_size * 0.28)))

    measured: list[tuple[str, bool, int, int, int]] = []
    for w_txt, is_acc in tokens:
        fn = f_acc if is_acc else f_base
        try:
            bb = d0.textbbox((0, 0), w_txt, font=fn, stroke_width=max(0, int(outline_px)))
            tw = max(4, bb[2] - bb[0])
            th = max(8, bb[3] - bb[1])
            oy = -bb[1]
        except Exception:
            tw, th, oy = max(8, int(len(w_txt) * font_size * 0.56)), int(font_size * 1.2), 0
        measured.append((w_txt, is_acc, tw, th, oy))

    lines: list[list[tuple[str, bool, int, int, int]]] = []
    cur_ln: list[tuple[str, bool, int, int, int]] = []
    cur_w = 0
    for item in measured:
        add_w = item[2] + (space_w if cur_ln else 0)
        if cur_ln and cur_w + add_w > max_width:
            lines.append(cur_ln)
            cur_ln = [item]
            cur_w = item[2]
        else:
            cur_ln.append(item)
            cur_w += add_w
    if cur_ln:
        lines.append(cur_ln)

    pad = max(8, int(outline_px) + 6)
    line_gap = max(8, int(round(font_size * 0.24)))
    line_widths = [sum(it[2] for it in ln) + space_w * max(0, len(ln) - 1) for ln in lines]
    line_heights = [max((it[3] for it in ln), default=font_size) for ln in lines]
    img_w = max(32, max(line_widths, default=font_size) + pad * 2)
    img_h = max(32, sum(line_heights) + line_gap * max(0, len(lines) - 1) + pad * 2)

    img = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    col_base = hex_to_rgba(base_hex, 255)
    col_acc = hex_to_rgba(accent_hex, 255)
    sw = max(0, int(outline_px))
    stroke_col = hex_to_rgba(outline_hex, 255) if sw > 0 else None

    y_cur = pad
    for ln, lw, lh in zip(lines, line_widths, line_heights):
        x_cur = (img_w - lw) // 2
        for idx_t, (w_txt, is_acc, tw, th, oy) in enumerate(ln):
            fn = f_acc if is_acc else f_base
            col = col_acc if is_acc else col_base
            dy_align = (lh - th) // 2
            draw.text(
                (x_cur, y_cur + dy_align + oy),
                w_txt,
                font=fn,
                fill=col,
                stroke_width=sw,
                stroke_fill=stroke_col,
            )
            x_cur += tw + space_w
        y_cur += lh + line_gap
    return img


def _paste_center(
    canvas: Image.Image,
    plate: Image.Image,
    cx: int,
    cy: int,
    scale: float = 1.0,
    opacity: float = 1.0,
) -> None:
    if plate.width <= 1 or plate.height <= 1 or opacity <= 0.01:
        return
    p = plate
    if abs(scale - 1.0) > 0.01:
        nw = max(2, int(round(plate.width * scale)))
        nh = max(2, int(round(plate.height * scale)))
        p = plate.resize((nw, nh), Image.Resampling.LANCZOS)
    if opacity < 0.995:
        r, g, b, a = p.split()
        a = a.point(lambda v: int(v * clamp01(opacity)))
        p = Image.merge("RGBA", (r, g, b, a))
    x0 = int(round(cx - p.width / 2.0))
    y0 = int(round(cy - p.height / 2.0))
    canvas.alpha_composite(p, dest=(max(-p.width + 2, x0), max(-p.height + 2, y0)))


def _resolve_cue_override(cue: MographCue, context: dict[str, Any], default_x: int, default_y: int) -> tuple[int, int, float, bool]:
    """Honor user-dragged (x, y, scale) from text_layout_json if present; also report explicit override."""
    has_override = ("x_px" in cue.params) or ("y_px" in cue.params)
    x = int(cue.params.get("x_px", default_x))
    y = int(cue.params.get("y_px", default_y))
    sc = float(cue.params.get("scale", 1.0) or 1.0)
    tl = context.get("text_layout")
    if tl is not None:
        beats = getattr(tl, "depth_beats", None) if not isinstance(tl, dict) else tl.get("depth_beats", [])
        for tb in beats or []:
            tb_id = tb.get("id") if isinstance(tb, dict) else getattr(tb, "id", "")
            tb_s = tb.get("start_sec", -1) if isinstance(tb, dict) else getattr(tb, "start_sec", -1)
            if tb_id == cue.id or abs(float(tb_s) - cue.start) <= 0.25:
                x = int(tb.get("x_px", x) if isinstance(tb, dict) else getattr(tb, "x_px", x))
                y = int(tb.get("y_px", y) if isinstance(tb, dict) else getattr(tb, "y_px", y))
                sc = float(tb.get("scale", sc) if isinstance(tb, dict) else getattr(tb, "scale", sc))
                is_uo = tb.get("is_user_overridden", False) if isinstance(tb, dict) else getattr(tb, "is_user_overridden", False)
                if is_uo:
                    has_override = True
                break
    return x, y, max(0.4, min(2.2, sc)), has_override


def _active_face_box(context: dict[str, Any], t_sec: float, w: int, h: int) -> tuple[int, int, int, int] | None:
    """Return primary (fx1, fy1, fx2, fy2) scaled to (w, h) from SceneLayoutMap at t_sec, if present."""
    s_map = context.get("scene_layout_map")
    if s_map is None:
        return None
    segs = getattr(s_map, "segments", None) if not isinstance(s_map, dict) else s_map.get("segments", [])
    if not segs:
        return None
    canvas_info = getattr(s_map, "canvas", None) if not isinstance(s_map, dict) else s_map.get("canvas", {})
    ref_w = max(1, int((canvas_info or {}).get("width", 1080) if isinstance(canvas_info, dict) else 1080))
    ref_h = max(1, int((canvas_info or {}).get("height", 1920) if isinstance(canvas_info, dict) else 1920))

    match_seg = None
    for seg in segs:
        s0 = float(seg.get("start_sec", 0.0) if isinstance(seg, dict) else getattr(seg, "start_sec", 0.0))
        s1 = float(seg.get("end_sec", 0.0) if isinstance(seg, dict) else getattr(seg, "end_sec", 0.0))
        if s0 <= t_sec <= s1:
            match_seg = seg
            break
    if match_seg is None:
        return None
    zones = match_seg.get("zones", []) if isinstance(match_seg, dict) else getattr(match_seg, "zones", [])
    if not zones:
        return None
    fb = zones[0].get("face_box", None) if isinstance(zones[0], dict) else getattr(zones[0], "face_box", None)
    if not fb or len(fb) < 4:
        return None
    sx = w / float(ref_w)
    sy = h / float(ref_h)
    fx1, fy1, fx2, fy2 = int(round(fb[0] * sx)), int(round(fb[1] * sy)), int(round(fb[2] * sx)), int(round(fb[3] * sy))
    if fx2 <= fx1 or fy2 <= fy1:
        return None
    return (fx1, fy1, fx2, fy2)


def _face_safe_card_y(
    w: int,
    h: int,
    default_cy: int,
    box_h: int,
    context: dict[str, Any],
    t_sec: float,
    has_override: bool,
) -> int:
    """Shift foreground card out of active face band when no user override exists."""
    if has_override:
        return default_cy
    fb = _active_face_box(context, t_sec, w, h)
    if fb is None:
        return default_cy
    _, fy1, _, fy2 = fb
    top_edge = default_cy - box_h // 2
    bot_edge = default_cy + box_h // 2
    # Check intersection with protected face band [fy1 - 0.20*fh, fy2 + 24]
    face_h = max(60, fy2 - fy1)
    prot_top = max(0, int(fy1 - 0.20 * face_h))
    prot_bot = fy2 + 24
    if bot_edge < prot_top or top_edge > prot_bot:
        return default_cy
    safe = canvas_safe_rect(w, h)
    # Try docking below chin while staying clear above lower captions
    below_y = prot_bot + box_h // 2 + 18
    if below_y + box_h // 2 <= int(h * 0.62):
        return below_y
    # Otherwise try clear top band above hair
    above_y = prot_top - box_h // 2 - 14
    if above_y - box_h // 2 >= int(safe["critical_top"]) + 10:
        return above_y
    return default_cy


# --- 14 Procedural Primitive Renderers ---


def _draw_behind_head_word(
    canvas: Image.Image,
    cue: MographCue,
    u: float,
    t_local: float,
    w: int,
    h: int,
    context: dict[str, Any],
) -> None:
    safe = canvas_safe_rect(w, h)
    text = str(cue.params.get("text") or "IMPACT").strip()
    style = str(cue.params.get("style") or "cream_gold_rise")
    accent = str(cue.params.get("accent_hex") or "#F5C451")
    def_cx = safe["center_x"]
    def_cy = max(int(safe["progress_y_default"]) + int(h * 0.085), int(round(h * 0.21)))
    fb = _active_face_box(context, cue.start + t_local, w, h)
    if fb is not None:
        fx1, fy1, fx2, fy2 = fb
        face_h = max(80, fy2 - fy1)
        crown_y = fy1 - 0.24 * face_h
        def_cx = max(safe["left"] + 160, min(safe["right"] - 160, (fx1 + fx2) // 2))
        def_cy = max(
            int(safe["progress_y_default"]) + int(h * 0.085),
            min(int(h * 0.34), int(round(crown_y - 0.02 * h))),
        )
    cx, cy, sc, _ = _resolve_cue_override(cue, context, def_cx, def_cy)

    # Optional 3-photo opening zoom-out (Billboard)
    photos = list(cue.params.get("opening_photo_paths") or context.get("opening_photo_paths") or [])
    if photos and u < 0.45:
        p_prog = ease_out_cubic(u / 0.45)
        card_w = max(140, int(w * (0.28 - 0.08 * p_prog)))
        card_h = int(card_w * 1.25)
        for idx_p, p_path in enumerate(photos[:3]):
            px_off = int((idx_p - 1) * (card_w * (1.05 - 0.65 * p_prog)))
            py = int(cy + (idx_p - 1) * 18)
            try:
                if Path(str(p_path)).is_file():
                    pim = Image.open(str(p_path)).convert("RGBA").resize((card_w, card_h), Image.Resampling.LANCZOS)
                else:
                    raise FileNotFoundError
            except Exception:
                pim = Image.new("RGBA", (card_w, card_h), hex_to_rgba(accent, 190))
            _paste_center(canvas, pim, cx + px_off, py, opacity=max(0.0, 1.0 - p_prog * 0.9))

    base_fs = int(round(min(w, h) * 0.145 * sc))
    if style == "cobalt_slam_marquee_drift":
        pop = overshoot_back(min(1.0, u / 0.22))
        dx = int(round(-w * 0.14 * u))
        plate = render_text_plate_rgba(
            text.upper(),
            base_fs,
            accent if accent != "#FFFFFF" else "#2563EB",
            role="impact",
            outline_hex="#050814",
            outline_px=6,
            max_width=int(w * 0.9),
        )
        _paste_center(canvas, plate, cx + dx, cy, scale=0.8 + 0.2 * pop, opacity=0.95)
    elif style == "neon_translucent_blink":
        slide = ease_out_cubic(min(1.0, u / 0.25))
        blink = 0.85 if (int(t_local * 8) % 2 == 0 or u > 0.35) else 0.45
        plate = render_text_plate_rgba(
            text.upper(),
            base_fs,
            accent,
            role="display",
            outline_hex="#000000",
            outline_px=4,
            max_width=int(w * 0.9),
        )
        _paste_center(canvas, plate, int(cx + (1.0 - slide) * w * 0.25), cy, opacity=0.72 * blink)
    elif style == "heavy_close_impact":
        pop = spring_pop(min(1.0, u / 0.28))
        plate = render_text_plate_rgba(
            text.upper(),
            int(base_fs * 1.08),
            "#FFF8E7",
            role="impact",
            outline_hex=accent,
            outline_px=5,
            max_width=int(w * 0.9),
        )
        _paste_center(canvas, plate, cx, cy, scale=0.85 + 0.15 * pop, opacity=0.96)
    else:
        # cream_gold_rise: luminous warm gold/cream so text reads crisply behind dark hair/walls
        rise = ease_out_cubic(min(1.0, u / 0.30))
        dy = int(round((1.0 - rise) * 42))
        fill_hex = "#F5C451" if accent.upper() in ("#D97706", "#B45309") else accent
        plate = render_text_plate_rgba(
            text.upper(),
            base_fs,
            fill_hex,
            role="display",
            outline_hex="#14110B",
            outline_px=6,
            max_width=int(w * 0.88),
        )
        _paste_center(canvas, plate, cx, cy + dy, scale=0.94 + 0.06 * rise, opacity=min(1.0, rise * 1.15))


def _draw_frosted_glass_card(
    canvas: Image.Image,
    cue: MographCue,
    u: float,
    t_local: float,
    w: int,
    h: int,
    context: dict[str, Any],
) -> None:
    safe = canvas_safe_rect(w, h)
    variant = str(cue.params.get("variant") or "glass_plate")
    accent = str(cue.params.get("accent_hex") or "#7C3AED")
    title = str(cue.params.get("title") or cue.params.get("text") or "KEY SIGNAL")
    rows = list(cue.params.get("rows") or [title, "Verified insight", "High retention beat"])
    pop = ease_out_cubic(min(1.0, u / 0.3))
    cx, cy, sc, has_ov = _resolve_cue_override(cue, context, safe["center_x"], int(round(h * 0.36)))

    if variant == "spiral_cutaway":
        # Full abstract cutaway scene: violet gradient + glowing orbs + cream cards joined by light beam
        bg = Image.new("RGBA", (w, h), hex_to_rgba("#1E093E", 235))
        draw = ImageDraw.Draw(bg)
        acc_rgba = hex_to_rgba(accent, 140)
        draw.ellipse([int(w * 0.1), int(h * 0.15), int(w * 0.75), int(h * 0.55)], fill=acc_rgba)
        bg = bg.filter(ImageFilter.GaussianBlur(radius=36))
        d2 = ImageDraw.Draw(bg)
        beam_x = cx
        d2.line([(beam_x, int(h * 0.2)), (beam_x, int(h * 0.78))], fill=(255, 250, 235, 190), width=6)
        for idx, r_txt in enumerate(rows[:3]):
            ry = int(h * (0.28 + idx * 0.18))
            cw, ch_box = int(w * 0.64), int(h * 0.10)
            x0, y0 = beam_x - cw // 2, ry - ch_box // 2
            d2.rounded_rectangle([x0, y0, x0 + cw, y0 + ch_box], radius=22, fill=(255, 252, 245, 240), outline=hex_to_rgba(accent, 230), width=3)
            pl = render_text_plate_rgba(str(r_txt), max(28, int(w * 0.036)), "#181715", role="sans_bold", max_width=cw - 40)
            _paste_center(bg, pl, beam_x, ry)
        canvas.alpha_composite(bg)
        return

    if variant == "flow_comparison":
        # OrionEdits Before/After style 2-Node Animated Flow Card: Node A -> glowing arrow -> Node B
        pop_b = ease_out_cubic(clamp01((u - 0.18) / 0.28))
        arr_u = ease_out_cubic(clamp01((u - 0.14) / 0.26))
        fade = 1.0 - max(0.0, (u - 0.84) / 0.16)
        if cue.layer == "interstitial":
            backdrop = Image.new("RGBA", (w, h), (14, 11, 7, int(195 * min(1.0, u * 3.0) * fade)))
            canvas.alpha_composite(backdrop)
        cw = int(round(min(safe["max_text_width"] * 0.88, w * 0.72) * sc))
        nh = max(126, int(round(h * 0.088 * sc)))
        cy = _face_safe_card_y(w, h, int(round(h * 0.45)), nh * 2 + 120, context, cue.start + t_local, has_ov)
        label_a = str(cue.params.get("label_a") or (rows[0].split(":")[0] if len(rows) > 0 and ":" in rows[0] else "SETUP")).upper()[:24]
        val_a = str(cue.params.get("text_a") or (rows[0].split(":", 1)[1].strip() if len(rows) > 0 and ":" in rows[0] else (rows[0] if rows else title)))
        label_b = str(cue.params.get("label_b") or (rows[1].split(":")[0] if len(rows) > 1 and ":" in rows[1] else "PAYOFF")).upper()[:24]
        val_b = str(cue.params.get("text_b") or (rows[1].split(":", 1)[1].strip() if len(rows) > 1 and ":" in rows[1] else (rows[1] if len(rows) > 1 else "Key result")))

        ov_f = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov_f)
        ax0, ay0 = cx - cw // 2, cy - nh - 42
        # Node A card
        dr.rounded_rectangle([ax0, ay0, ax0 + cw, ay0 + nh], radius=22, fill=(24, 20, 16, int(232 * pop * fade)), outline=hex_to_rgba(accent, int(180 * pop * fade)), width=2)
        la_pl = render_text_plate_rgba(label_a, max(16, int(w * 0.019)), accent, role="sans_bold", max_width=cw - 48)
        va_pl = render_mixed_accent_plate_rgba(val_a, max(26, int(w * 0.032)), base_hex="#FFF8E7", accent_hex=accent, max_width=cw - 56, outline_px=1)
        _paste_center(ov_f, la_pl, cx, ay0 + 28, opacity=pop * fade)
        _paste_center(ov_f, va_pl, cx, ay0 + nh // 2 + 16, opacity=pop * fade)

        # Animated golden arrow connector
        arr_y0 = ay0 + nh + 10
        arr_y1 = arr_y0 + int(round(62 * arr_u))
        if arr_y1 > arr_y0 + 6:
            dr.line([(cx, arr_y0), (cx, arr_y1)], fill=hex_to_rgba(accent, int(245 * fade)), width=5)
            if arr_u > 0.65:
                dr.polygon([(cx, arr_y1 + 8), (cx - 11, arr_y1 - 6), (cx + 11, arr_y1 - 6)], fill=hex_to_rgba(accent, int(250 * fade)))

        # Continuous subtle breathing pulse on Node B keeps card alive & prevents ffmpeg freezedetect
        glow_pulse = int(round(220 + 28 * math.sin(u * math.pi * 4.0)))
        by0 = ay0 + nh + 84
        if pop_b > 0.04:
            dr.rounded_rectangle([ax0, by0, ax0 + cw, by0 + nh], radius=22, fill=(40, 28, 12, int(240 * pop_b * fade)), outline=hex_to_rgba(accent, int(glow_pulse * pop_b * fade)), width=3)
            lb_pl = render_text_plate_rgba(label_b, max(16, int(w * 0.019)), "#FDE68A", role="sans_bold", max_width=cw - 48)
            vb_pl = render_mixed_accent_plate_rgba(val_b, max(28, int(w * 0.035)), base_hex="#FFFFFF", accent_hex=accent, max_width=cw - 56, outline_px=1)
            _paste_center(ov_f, lb_pl, cx, by0 + 28, opacity=pop_b * fade)
            _paste_center(ov_f, vb_pl, cx, by0 + nh // 2 + 16, opacity=pop_b * fade)

        canvas.alpha_composite(ov_f)
        return

    card_w = int(round(min(safe["max_text_width"], w * 0.62) * sc))
    card_h = int(round((card_w * 1.45 if variant == "wine_phone" else card_w * 0.58)))
    if cue.layer == "foreground":
        cy = _face_safe_card_y(w, h, cy, card_h, context, cue.start + t_local, has_ov)
    card = Image.new("RGBA", (card_w, card_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(card)
    bg_alpha = int(205 * pop)
    draw.rounded_rectangle(
        [0, 0, card_w - 1, card_h - 1],
        radius=28,
        fill=(24, 20, 28, bg_alpha),
        outline=hex_to_rgba(accent, int(230 * pop)),
        width=3,
    )
    if variant == "wine_phone":
        draw.rounded_rectangle([card_w // 2 - 48, 16, card_w // 2 + 48, 28], radius=6, fill=(255, 255, 255, 110))
    row_h = (card_h - 60) // max(1, len(rows[:3]))
    for idx, row_txt in enumerate(rows[:3]):
        ry = 44 + idx * row_h + row_h // 2
        is_lit = idx == min(len(rows[:3]) - 1, int(u * len(rows[:3])))
        if is_lit:
            draw.rounded_rectangle([20, ry - row_h // 2 + 6, card_w - 20, ry + row_h // 2 - 6], radius=14, fill=hex_to_rgba(accent, 90))
        pl = render_text_plate_rgba(str(row_txt), max(22, int(card_w * 0.06)), "#FFFDF7", role="sans_bold", max_width=card_w - 60)
        _paste_center(card, pl, card_w // 2, ry)
    _paste_center(canvas, card, cx, int(cy + (1.0 - pop) * 35), opacity=pop)


def _draw_blurred_pull_quote(
    canvas: Image.Image,
    cue: MographCue,
    u: float,
    _t_local: float,
    w: int,
    h: int,
    context: dict[str, Any],
) -> None:
    safe = canvas_safe_rect(w, h)
    variant = str(cue.params.get("variant") or "pull_quote")
    quote = str(cue.params.get("text") or "The real insight nobody tells you.").strip()
    accent = str(cue.params.get("accent_hex") or "#F5C451")
    pop = ease_out_cubic(min(1.0, u / 0.25))

    if variant == "aurora_title_card":
        # OrionEdits dotted amber-orb interstitial title card + metallic gold wipe transitions
        fade = 1.0 - max(0.0, (u - 0.85) / 0.15)
        card = Image.new("RGBA", (w, h), hex_to_rgba("#140D05", int(246 * pop * fade)))
        draw = ImageDraw.Draw(card)
        # Subtle warm amber dot-matrix pattern
        step_d = max(24, int(w * 0.032))
        dot_col = hex_to_rgba(accent, int(44 * pop * fade))
        for gx in range(step_d // 2, w, step_d):
            for gy in range(step_d // 2, h, step_d):
                draw.ellipse([gx - 2, gy - 2, gx + 2, gy + 2], fill=dot_col)
        # Glowing warm 3D amber orb accent above headline
        orb_cx, orb_cy = safe["center_x"], int(h * 0.36)
        orb_r = max(32, int(w * 0.042))
        glow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow_layer)
        gd.ellipse([orb_cx - orb_r * 3, orb_cy - orb_r * 3, orb_cx + orb_r * 3, orb_cy + orb_r * 3], fill=hex_to_rgba(accent, int(95 * fade)))
        glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(radius=38))
        card.alpha_composite(glow_layer)
        d_orb = ImageDraw.Draw(card)
        d_orb.ellipse([orb_cx - orb_r, orb_cy - orb_r, orb_cx + orb_r, orb_cy + orb_r], fill=hex_to_rgba(accent, int(245 * pop * fade)), outline=(255, 248, 231, int(210 * pop * fade)), width=3)

        pl = render_mixed_accent_plate_rgba(
            quote.upper() if not contains_devanagari(quote) else quote,
            max(40, int(w * 0.056)),
            base_hex="#FFF8E7",
            accent_hex=accent,
            max_width=safe["max_text_width"] - 56,
            outline_px=2,
            accent_words=cue.params.get("accent_words"),
        )
        _paste_center(card, pl, safe["center_x"], int(h * 0.50), scale=0.95 + 0.05 * pop, opacity=pop * fade)

        # Metallic gold wipe streak on entry / exit
        if u < 0.16 or u > 0.86:
            wp = (u / 0.16) if u < 0.16 else ((u - 0.86) / 0.14)
            wx = int(round(w * clamp01(wp)))
            d_orb.rectangle([max(0, wx - 45), 0, min(w, wx + 45), h], fill=hex_to_rgba(accent, 115))
            d_orb.rectangle([max(0, wx - 10), 0, min(w, wx + 10), h], fill=(255, 248, 231, 180))
        canvas.alpha_composite(card)
        return

    # Borderless floating pull quote over Gaussian-blurred close-up footage + thin gold rule & highlight accent
    fade = 1.0 - max(0.0, (u - 0.84) / 0.16)
    scrim_alpha = int((170 if context.get("blur_applied") else 208) * pop * fade)
    overlay = Image.new("RGBA", (w, h), (14, 11, 7, scrim_alpha))
    pl = render_mixed_accent_plate_rgba(
        f'"{quote}"',
        max(38, int(w * 0.052)),
        base_hex="#FFF8E7",
        accent_hex=accent,
        max_width=int(safe["max_text_width"] * 0.90),
        outline_px=2,
        accent_words=cue.params.get("accent_words"),
    )
    q_cy = int(h * 0.45)
    draw = ImageDraw.Draw(overlay)
    # Soft warm amber highlight band behind quote center + thin centered gold rule above (no box outline!)
    strip_w = min(int(safe["max_text_width"] * 0.94), pl.width + 64)
    strip_h = pl.height + 36
    draw.rounded_rectangle(
        [safe["center_x"] - strip_w // 2, q_cy - strip_h // 2, safe["center_x"] + strip_w // 2, q_cy + strip_h // 2],
        radius=20,
        fill=hex_to_rgba(accent, int(26 * pop * fade)),
    )
    rule_w = max(84, int(130 * pop))
    draw.rounded_rectangle(
        [safe["center_x"] - rule_w // 2, q_cy - strip_h // 2 - 22, safe["center_x"] + rule_w // 2, q_cy - strip_h // 2 - 17],
        radius=3,
        fill=hex_to_rgba(accent, int(245 * pop * fade)),
    )
    _paste_center(overlay, pl, safe["center_x"], q_cy, scale=0.96 + 0.04 * pop, opacity=pop * fade)
    canvas.alpha_composite(overlay)


def _draw_landing_page_card_dive(
    canvas: Image.Image,
    cue: MographCue,
    u: float,
    _t_local: float,
    w: int,
    h: int,
    context: dict[str, Any],
) -> None:
    """OrionEdits 3D dark-glass Explorer/UI mockup with slider timeline & embedded live footage cards."""
    accent = str(cue.params.get("accent_hex") or "#F5C451")
    title = str(cue.params.get("title") or cue.params.get("text") or "EXPLORER STORY")
    badge = str(cue.params.get("badge") or "FEATURED").strip()[:20]
    rows = [
        str(r).strip()
        for r in (cue.params.get("rows") or ["New insight", "Key beat", "Live proof"])
        if str(r).strip()
    ][:3]
    prog = ease_out_cubic(u)
    fade = 1.0 - max(0.0, (u - 0.80) / 0.20)

    backdrop_a = int((168 if context.get("blur_applied") else 218) * min(1.0, prog * 2.2) * fade)
    backdrop = Image.new("RGBA", (w, h), (12, 14, 20, backdrop_a))
    canvas.alpha_composite(backdrop)

    pw, ph = int(w * 0.72), int(h * 0.36)
    page = Image.new("RGBA", (pw, ph), (16, 19, 28, 245))
    draw = ImageDraw.Draw(page)
    draw.rounded_rectangle([0, 0, pw - 1, ph - 1], radius=26, outline=hex_to_rgba(accent, 210), width=3)

    # Top centered glass badge pill (e.g. EXPLORER / topic pill)
    bp = render_text_plate_rgba(badge.upper(), max(16, int(pw * 0.025)), "#FFF8E7", role="sans_bold", max_width=pw - 80)
    bp_w = bp.width + 34
    draw.rounded_rectangle([pw // 2 - bp_w // 2, 22, pw // 2 + bp_w // 2, 54], radius=16, fill=(38, 42, 54, 240), outline=hex_to_rgba(accent, 180), width=2)
    _paste_center(page, bp, pw // 2, 38)

    # Mixed Sans + Gold Italic headline
    hd_pl = render_mixed_accent_plate_rgba(
        title,
        max(28, int(pw * 0.056)),
        base_hex="#FFFFFF",
        accent_hex=accent,
        max_width=pw - 64,
        outline_px=1,
        accent_words=cue.params.get("accent_words"),
    )
    _paste_center(page, hd_pl, pw // 2, int(ph * 0.24))

    # Horizontal interactive timeline slider bar (padded x-margins so outer labels never clip)
    sl_x0, sl_x1, sl_y = 104, pw - 104, int(ph * 0.43)
    draw.line([(sl_x0, sl_y), (sl_x1, sl_y)], fill=(255, 255, 255, 65), width=4)
    thumb_x = int(sl_x0 + (sl_x1 - sl_x0) * clamp01(u * 1.1))
    draw.line([(sl_x0, sl_y), (thumb_x, sl_y)], fill=hex_to_rgba(accent, 235), width=5)
    for idx_s, lbl in enumerate(rows[:3]):
        nx = int(sl_x0 + (sl_x1 - sl_x0) * (idx_s / 2.0))
        draw.ellipse([nx - 6, sl_y - 6, nx + 6, sl_y + 6], fill=hex_to_rgba(accent, 240))
        lb_pl = render_text_plate_rgba(lbl[:15], max(14, int(pw * 0.020)), "#CBD5E1", role="sans", max_width=136)
        _paste_center(page, lb_pl, nx, sl_y + 24)
    draw.ellipse([thumb_x - 10, sl_y - 10, thumb_x + 10, sl_y + 10], fill=(255, 248, 231, 255), outline=hex_to_rgba(accent, 255), width=3)

    # Lower 2 live video-frame thumbnail cards inside the UI mockup
    samples = list(context.get("sample_frames") or [])
    card_top = int(ph * 0.56)
    card_h = ph - card_top - 26
    card_w = (pw - 96) // 2
    for c_i in range(2):
        cx0 = 36 + c_i * (card_w + 24)
        draw.rounded_rectangle([cx0, card_top, cx0 + card_w, card_top + card_h], radius=16, fill=(28, 32, 46, 240), outline=hex_to_rgba(accent, 140), width=2)
        if samples:
            fr_bgr = samples[c_i % len(samples)]
            try:
                rgb_s = cv2.cvtColor(fr_bgr, cv2.COLOR_BGR2RGB)
                pil_s = Image.fromarray(rgb_s).resize((max(8, card_w - 8), max(8, card_h - 36)), Image.Resampling.LANCZOS).convert("RGBA")
                page.alpha_composite(pil_s, dest=(cx0 + 4, card_top + 4))
            except Exception:
                pass
        else:
            draw.rounded_rectangle([cx0 + 14, card_top + 14, cx0 + card_w - 14, card_top + card_h - 40], radius=10, fill=hex_to_rgba(accent, 42))
        cap_txt = rows[c_i] if c_i < len(rows) else title
        cp_pl = render_text_plate_rgba(cap_txt[:18], max(15, int(pw * 0.024)), "#FFF8E7", role="sans_bold", max_width=card_w - 18)
        _paste_center(page, cp_pl, cx0 + card_w // 2, card_top + card_h - 17)

    src_pts = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    tilt = int(round(pw * 0.13 * (1.0 - prog)))
    cx, cy = w // 2, int(h * (0.45 - 0.04 * prog))
    sc = 0.80 + 0.24 * prog
    dw, dh = int(pw * sc), int(ph * sc)
    x0, y0 = cx - dw // 2, cy - dh // 2
    dst_pts = np.float32([
        [x0 + tilt, y0],
        [x0 + dw - tilt, y0 + int(tilt * 0.35)],
        [x0 + dw, y0 + dh],
        [x0, y0 + dh - int(tilt * 0.25)],
    ])
    mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(np.array(page), mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    if fade < 0.99:
        warped[:, :, 3] = (warped[:, :, 3].astype(np.float32) * fade).astype(np.uint8)
    canvas.alpha_composite(Image.fromarray(warped))


def _draw_behind_head_ambient_gfx(
    canvas: Image.Image,
    cue: MographCue,
    u: float,
    t_local: float,
    w: int,
    h: int,
    context: dict[str, Any],
) -> None:
    safe = canvas_safe_rect(w, h)
    subtype = str(cue.params.get("subtype") or "rings")
    accent = str(cue.params.get("accent_hex") or "#F5C451")
    def_cx = safe["center_x"]
    def_cy = int(h * 0.28)
    fb = _active_face_box(context, cue.start + t_local, w, h)
    if fb is not None:
        fx1, fy1, fx2, fy2 = fb
        face_h = max(80, fy2 - fy1)
        def_cx = max(safe["left"] + 120, min(safe["right"] - 120, (fx1 + fx2) // 2))
        def_cy = max(int(safe["critical_top"]) + 115, min(int(h * 0.45), int(round(fy1 + 0.14 * face_h))))
    cx, cy, sc, _ = _resolve_cue_override(cue, context, def_cx, def_cy)
    r_base = int(round(min(w, h) * 0.30 * sc))
    draw = ImageDraw.Draw(canvas)
    col = hex_to_rgba(accent, 235)
    col_soft = hex_to_rgba(accent, 145)
    col_glow = hex_to_rgba(accent, 55)

    # Soft radial behind-head glow halo so ambient geometry reads crisply on dark backdrops
    draw.ellipse([cx - int(r_base * 1.15), cy - int(r_base * 1.15), cx + int(r_base * 1.15), cy + int(r_base * 1.15)], fill=col_glow)

    if subtype == "spiral_ribbon":
        pts = []
        for i in range(44):
            ang = i * 0.35 + t_local * 2.5
            rad = r_base * (0.35 + 0.85 * (i / 44.0))
            pts.append((cx + math.cos(ang) * rad * 1.35, cy + math.sin(ang) * rad * 0.65))
        if len(pts) > 2:
            draw.line(pts, fill=col_soft, width=26, joint="curve")
            draw.line(pts, fill=col, width=10, joint="curve")
        return

    if subtype == "gauge":
        bbox = [cx - r_base, cy - r_base, cx + r_base, cy + r_base]
        draw.arc(bbox, start=140, end=40, fill=col_soft, width=20)
        sweep = int(260 * ease_out_cubic(u))
        draw.arc(bbox, start=140, end=140 + sweep, fill=col, width=22)
        return

    if subtype == "globe":
        draw.ellipse([cx - r_base, cy - r_base, cx + r_base, cy + r_base], outline=col, width=7)
        for k in range(-2, 3):
            rx = max(12, int(abs(math.cos(t_local * 1.8 + k * 0.6)) * r_base))
            draw.ellipse([cx - rx, cy - r_base, cx + rx, cy + r_base], outline=col_soft, width=5)
        draw.line([(cx - r_base, cy), (cx + r_base, cy)], fill=col_soft, width=5)
        return

    if subtype == "radar":
        for mult in (0.4, 0.7, 1.0):
            rr = int(r_base * mult)
            draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=col_soft, width=6)
        ang = t_local * 3.2
        draw.line([(cx, cy), (cx + int(math.cos(ang) * r_base), cy + int(math.sin(ang) * r_base))], fill=col, width=8)
        return

    # Default: pulsing concentric rings + radial nodes
    for k in range(3):
        phase = (u * 1.8 + k * 0.33) % 1.0
        rr = int(r_base * (0.42 + 0.72 * phase))
        alpha = int(240 * (1.0 - phase * 0.75))
        draw.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=hex_to_rgba(accent, alpha), width=9)
    # Outer anchor ring + pulsing radial ticks so beat stays visible at any phase
    draw.ellipse([cx - int(r_base * 0.92), cy - int(r_base * 0.92), cx + int(r_base * 0.92), cy + int(r_base * 0.92)], outline=col_soft, width=4)
    for k in range(8):
        ang = k * (math.pi / 4.0) + t_local * 0.6
        px = int(cx + math.cos(ang) * r_base * 0.92)
        py = int(cy + math.sin(ang) * r_base * 0.92)
        draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=col)


def _draw_typing_search_bar(
    canvas: Image.Image,
    cue: MographCue,
    u: float,
    t_local: float,
    w: int,
    h: int,
    context: dict[str, Any],
) -> None:
    safe = canvas_safe_rect(w, h)
    query = str(cue.params.get("text") or "how does this work?").strip()
    accent = str(cue.params.get("accent_hex") or "#E5E7EB")
    cx, cy, sc, has_ov = _resolve_cue_override(cue, context, safe["center_x"], int(h * 0.32))
    bar_w = int(min(safe["max_text_width"], w * 0.74) * sc)
    bar_h = max(68, int(round(82 * sc)))
    cy = _face_safe_card_y(w, h, cy, bar_h, context, cue.start + t_local, has_ov)
    x0, y0 = cx - bar_w // 2, cy - bar_h // 2
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle([x0, y0, x0 + bar_w, y0 + bar_h], radius=bar_h // 2, fill=(22, 22, 28, 225), outline=hex_to_rgba(accent, 220), width=3)
    # Magnifying glass icon
    ic_x, ic_y = x0 + 38, cy
    draw.ellipse([ic_x - 12, ic_y - 12, ic_x + 12, ic_y + 12], outline=hex_to_rgba(accent, 240), width=3)
    draw.line([(ic_x + 9, ic_y + 9), (ic_x + 18, ic_y + 18)], fill=hex_to_rgba(accent, 240), width=3)

    n_chars = max(1, int(round(len(query) * clamp01(u / 0.75))))
    typed = query[:n_chars] + ("|" if int(t_local * 4) % 2 == 0 else "")
    pl = render_text_plate_rgba(typed, max(26, int(bar_h * 0.40)), "#FFFFFF", role="sans", max_width=bar_w - 90)
    _paste_center(canvas, pl, cx + 16, cy)


def _draw_trend_line_cutaway(
    canvas: Image.Image,
    cue: MographCue,
    u: float,
    _t_local: float,
    w: int,
    h: int,
    context: dict[str, Any],
) -> None:
    safe = canvas_safe_rect(w, h)
    direction = str(cue.params.get("direction") or "up").lower()
    accent = "#F5C451" if direction == "up" else "#EF4444"
    label = str(cue.params.get("text") or ("SURGING +340%" if direction == "up" else "SHARP DROP"))
    pop = ease_out_cubic(min(1.0, u / 0.25))

    bg = Image.new("RGBA", (w, h), (16, 10, 14, int(218 * pop)))
    draw = ImageDraw.Draw(bg)
    gx0, gx1 = safe["left"] + 20, safe["right"] - 20
    gy0, gy1 = int(h * 0.28), int(h * 0.62)
    draw.rounded_rectangle([gx0 - 20, gy0 - 30, gx1 + 20, gy1 + 50], radius=24, fill=(28, 18, 24, 235), outline=hex_to_rgba(accent, 220), width=3)
    pts: list[tuple[float, float]] = []
    steps = 24
    max_i = max(2, int(round(steps * ease_out_cubic(u))))
    for i in range(max_i):
        frac = i / max(1, steps - 1)
        px = gx0 + (gx1 - gx0) * frac
        curve = (frac ** 1.6) if direction == "up" else (1.0 - frac ** 1.4)
        wobble = math.sin(frac * 9.0) * 0.05
        py = gy1 - (gy1 - gy0) * clamp01(curve + wobble)
        pts.append((px, py))
    if len(pts) >= 2:
        draw.line(pts, fill=hex_to_rgba(accent, 255), width=8, joint="curve")
        lx, ly = pts[-1]
        draw.ellipse([lx - 10, ly - 10, lx + 10, ly + 10], fill=(255, 255, 255, 255), outline=hex_to_rgba(accent, 255), width=4)
    pl = render_text_plate_rgba(label, max(30, int(w * 0.044)), accent, role="sans_bold", max_width=safe["max_text_width"])
    _paste_center(bg, pl, safe["center_x"], gy0 + 18)
    canvas.alpha_composite(bg)


def _draw_gold_orb_card_fan(
    canvas: Image.Image,
    cue: MographCue,
    u: float,
    t_local: float,
    w: int,
    h: int,
    context: dict[str, Any],
) -> None:
    safe = canvas_safe_rect(w, h)
    accent = str(cue.params.get("accent_hex") or "#F5C451")
    cards = list(cue.params.get("cards") or ["HOOK", "STORY", "PROOF", "PAYOFF"])[:6]
    cx, cy, sc, has_ov = _resolve_cue_override(cue, context, safe["center_x"], int(h * 0.38))
    cy = _face_safe_card_y(w, h, cy, int(220 * sc), context, cue.start + t_local, has_ov)
    fan = ease_out_cubic(min(1.0, u / 0.45))

    draw = ImageDraw.Draw(canvas)
    orb_r = int(round((54 + 8 * math.sin(t_local * 5.0)) * sc))
    draw.ellipse([cx - orb_r * 2, cy - orb_r * 2, cx + orb_r * 2, cy + orb_r * 2], fill=hex_to_rgba(accent, 70))
    draw.ellipse([cx - orb_r, cy - orb_r, cx + orb_r, cy + orb_r], fill=hex_to_rgba(accent, 235), outline=(255, 255, 255, 210), width=3)

    n = len(cards)
    for idx, label in enumerate(cards):
        ang = -math.pi * 0.8 + (idx / max(1, n - 1)) * (math.pi * 0.6) if n > 1 else -math.pi / 2
        dist = int(round(min(w, h) * 0.25 * fan * sc))
        kx = int(cx + math.cos(ang) * dist * 1.15)
        ky = int(cy + math.sin(ang) * dist)
        cw, ch_b = int(170 * sc), int(58 * sc)
        draw.rounded_rectangle([kx - cw // 2, ky - ch_b // 2, kx + cw // 2, ky + ch_b // 2], radius=16, fill=(28, 22, 26, 228), outline=hex_to_rgba(accent, 225), width=2)
        pl = render_text_plate_rgba(str(label), max(20, int(24 * sc)), "#FFF8E7", role="sans_bold", max_width=cw - 20)
        _paste_center(canvas, pl, kx, ky)


def _draw_cursor_button_click(
    canvas: Image.Image,
    cue: MographCue,
    u: float,
    t_local: float,
    w: int,
    h: int,
    context: dict[str, Any],
) -> None:
    safe = canvas_safe_rect(w, h)
    label = str(cue.params.get("text") or "WATCH NOW").strip()
    accent = str(cue.params.get("accent_hex") or "#7C3AED")
    cx, cy, sc, has_ov = _resolve_cue_override(cue, context, safe["center_x"], int(h * 0.42))
    bw, bh = int(340 * sc), int(84 * sc)
    cy = _face_safe_card_y(w, h, cy, bh, context, cue.start + t_local, has_ov)
    click_u = clamp01((u - 0.35) / 0.25)
    press_sc = 0.92 if (0.35 <= u <= 0.55) else 1.0

    draw = ImageDraw.Draw(canvas)
    if u >= 0.42:
        rp = clamp01((u - 0.42) / 0.50)
        rr = int((bw * 0.45) * (0.4 + rp))
        draw.ellipse([cx - rr, cy - rr // 2, cx + rr, cy + rr // 2], outline=hex_to_rgba(accent, int(220 * (1.0 - rp))), width=4)

    eff_bw, eff_bh = int(bw * press_sc), int(bh * press_sc)
    draw.rounded_rectangle([cx - eff_bw // 2, cy - eff_bh // 2, cx + eff_bw // 2, cy + eff_bh // 2], radius=20, fill=(255, 250, 240, 245), outline=hex_to_rgba(accent, 230), width=4)
    pl = render_text_plate_rgba(label, max(24, int(34 * sc)), "#181715", role="sans_bold", max_width=eff_bw - 32)
    _paste_center(canvas, pl, cx, cy)

    # Cursor pointer arriving at button
    cur_t = ease_out_cubic(min(1.0, u / 0.40))
    px = int(cx + 180 * (1.0 - cur_t) + 28)
    py = int(cy + 150 * (1.0 - cur_t) + 12)
    poly = [(px, py), (px, py + 36), (px + 12, py + 28), (px + 24, py + 32)]
    draw.polygon(poly, fill=(255, 255, 255, 255), outline=(20, 20, 20, 255))
    _ = click_u


def _draw_checklist_and_rolling_numbers(
    canvas: Image.Image,
    cue: MographCue,
    u: float,
    t_local: float,
    w: int,
    h: int,
    context: dict[str, Any],
) -> None:
    safe = canvas_safe_rect(w, h)
    accent = str(cue.params.get("accent_hex") or "#E8FF47")
    items = list(
        cue.params.get("items")
        or cue.params.get("rows")
        or ["Step 1: Hook", "Step 2: Proof", "Step 3: Payoff"]
    )[:4]
    target_num = int(cue.params.get("target_number") or 0)
    cx, cy, sc, has_ov = _resolve_cue_override(cue, context, safe["center_x"], int(h * 0.34))
    cw = int(min(safe["max_text_width"], w * 0.72) * sc)
    ch_box = int((74 * len(items) + (70 if target_num > 0 else 28)) * sc)
    cy = _face_safe_card_y(w, h, cy, ch_box, context, cue.start + t_local, has_ov)
    x0, y0 = cx - cw // 2, cy - ch_box // 2

    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle([x0, y0, x0 + cw, y0 + ch_box], radius=22, fill=(18, 20, 26, 224), outline=hex_to_rgba(accent, 210), width=3)
    cur_y = y0 + 20
    if target_num > 0:
        val = int(round(target_num * ease_out_cubic(u)))
        n_pl = render_text_plate_rgba(f"{val:,}", max(34, int(46 * sc)), accent, role="impact", max_width=cw - 40)
        _paste_center(canvas, n_pl, cx, cur_y + 24)
        cur_y += 64

    for idx, label in enumerate(items):
        ry = cur_y + idx * int(70 * sc) + 28
        checked = u >= (idx + 0.5) / max(1, len(items))
        bx = x0 + 36
        draw.rounded_rectangle([bx - 14, ry - 14, bx + 14, ry + 14], radius=6, outline=hex_to_rgba(accent if checked else "#9CA3AF", 240), width=3, fill=hex_to_rgba(accent, 210) if checked else None)
        pl = render_text_plate_rgba(str(label), max(22, int(28 * sc)), "#FFFFFF", role="sans_bold", max_width=cw - 90)
        _paste_center(canvas, pl, cx + 16, ry)
        if checked and cue.params.get("cross_out"):
            draw.line([(x0 + 60, ry), (x0 + cw - 30, ry)], fill=hex_to_rgba(accent, 230), width=3)


def _draw_chat_phone_avatar_card(
    canvas: Image.Image,
    cue: MographCue,
    u: float,
    t_local: float,
    w: int,
    h: int,
    context: dict[str, Any],
) -> None:
    safe = canvas_safe_rect(w, h)
    accent = str(cue.params.get("accent_hex") or "#E8FF47")
    msg = str(cue.params.get("text") or "Wait—how did you do that?").strip()
    reply = str(cue.params.get("reply") or "Watch the breakdown").strip()
    pop = spring_pop(min(1.0, u / 0.3))
    cx, cy, sc, has_ov = _resolve_cue_override(cue, context, safe["center_x"], int(h * 0.35))
    bw = int(min(safe["max_text_width"], w * 0.74) * sc)
    bh = int(154 * sc)
    cy = _face_safe_card_y(w, h, cy, bh, context, cue.start + t_local, has_ov)
    x0, y0 = cx - bw // 2, cy - bh // 2

    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=24, fill=(20, 24, 32, int(230 * pop)), outline=hex_to_rgba(accent, 220), width=2)
    # Circular avatar placeholder
    av_r = int(28 * sc)
    draw.ellipse([x0 + 22, y0 + 22, x0 + 22 + av_r * 2, y0 + 22 + av_r * 2], fill=hex_to_rgba(accent, 240))
    pl = render_text_plate_rgba(msg, max(22, int(28 * sc)), "#FFFFFF", role="sans_bold", max_width=bw - 120)
    _paste_center(canvas, pl, cx + 30, y0 + 50, opacity=pop)
    if u > 0.35:
        r_pl = render_text_plate_rgba(reply, max(20, int(24 * sc)), "#111111", role="sans_bold", max_width=bw - 120)
        pill_w = min(bw - 110, r_pl.width + 36)
        px0 = x0 + bw - pill_w - 22
        draw.rounded_rectangle([px0, y0 + 94, px0 + pill_w, y0 + 134], radius=16, fill=hex_to_rgba(accent, 245))
        _paste_center(canvas, r_pl, px0 + pill_w // 2, y0 + 114)


def _draw_sticker_icon_chip(
    canvas: Image.Image,
    cue: MographCue,
    u: float,
    _t_local: float,
    w: int,
    h: int,
    context: dict[str, Any],
) -> None:
    safe = canvas_safe_rect(w, h)
    accent = str(cue.params.get("accent_hex") or "#2563EB")
    label = str(cue.params.get("text") or "KEY FACT").strip().upper()
    pop = overshoot_back(min(1.0, u / 0.25))
    def_y = max(safe["critical_top"] + 44, int(round(h * 0.16)))
    cx, cy, sc, _ = _resolve_cue_override(cue, context, safe["center_x"], def_y)
    cx = max(safe["critical_left"] + 140, min(safe["critical_right"] - 140, cx))
    cy = max(safe["critical_top"] + 36, min(safe["critical_bottom"] - 36, cy))

    pl = render_text_plate_rgba(label, max(22, int(28 * sc)), "#FFFFFF", role="sans_bold", max_width=safe["max_text_width"] - 120)
    chip_w = min(safe["max_text_width"], pl.width + 92)
    chip_h = max(56, pl.height + 24)
    x0, y0 = cx - chip_w // 2, cy - chip_h // 2
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle([x0, y0, x0 + chip_w, y0 + chip_h], radius=chip_h // 2, fill=(11, 16, 32, int(235 * clamp01(pop))), outline=hex_to_rgba(accent, 235), width=3)
    draw.ellipse([x0 + 16, cy - 12, x0 + 40, cy + 12], fill=hex_to_rgba(accent, 255))
    _paste_center(canvas, pl, cx + 16, cy, opacity=clamp01(pop))


def _draw_hand_drawn_marks(
    canvas: Image.Image,
    cue: MographCue,
    u: float,
    _t_local: float,
    w: int,
    h: int,
    context: dict[str, Any],
) -> None:
    safe = canvas_safe_rect(w, h)
    kind = str(cue.params.get("mark") or "circle")
    accent = str(cue.params.get("accent_hex") or "#E85D4A")
    cx, cy, sc, _ = _resolve_cue_override(cue, context, safe["center_x"], int(h * 0.45))
    trim = ease_out_cubic(min(1.0, u / 0.55))
    draw = ImageDraw.Draw(canvas)
    col = hex_to_rgba(accent, 235)

    if kind == "underline":
        span = int(260 * sc * trim)
        draw.line([(cx - 130 * sc, cy + 28), (cx - 130 * sc + span, cy + 24)], fill=col, width=7)
        draw.line([(cx - 120 * sc, cy + 38), (cx - 120 * sc + int(span * 0.85), cy + 35)], fill=col, width=5)
    elif kind == "arrow":
        pts = [(cx - 140 * sc, cy + 60), (cx - 40 * sc, cy - 10), (cx + 100 * sc, cy - 30)]
        draw.line(pts[: max(2, int(round(len(pts) * trim)))], fill=col, width=7)
        if trim > 0.7:
            ex, ey = pts[-1]
            draw.polygon([(ex, ey), (ex - 20, ey - 10), (ex - 16, ey + 14)], fill=col)
    elif kind == "highlighter":
        span = int(320 * sc * trim)
        draw.rounded_rectangle([cx - 160 * sc, cy - 24, cx - 160 * sc + span, cy + 24], radius=10, fill=hex_to_rgba(accent, 115))
    else:
        # Hand-drawn oval trim path 0..1
        rx, ry = int(170 * sc), int(64 * sc)
        draw.arc([cx - rx, cy - ry, cx + rx, cy + ry], start=-20, end=-20 + int(370 * trim), fill=col, width=7)


def _draw_retro_poster_elements(
    canvas: Image.Image,
    cue: MographCue,
    u: float,
    _t_local: float,
    w: int,
    h: int,
    context: dict[str, Any],
) -> None:
    safe = canvas_safe_rect(w, h)
    headline = str(cue.params.get("text") or "BREAKTHROUGH").upper()
    stamp = str(cue.params.get("stamp") or "VERIFIED")
    bg_hex = str(cue.params.get("bg_hex") or "#7F1D1D")
    accent = str(cue.params.get("accent_hex") or "#F59E0B")
    pattern = str(cue.params.get("pattern") or "sunburst")

    bg = Image.new("RGBA", (w, h), hex_to_rgba(bg_hex, 255))
    draw = ImageDraw.Draw(bg)
    cx, cy = w // 2, h // 2
    if pattern == "sunburst":
        for i in range(12):
            a0 = i * (2 * math.pi / 12) + u * 0.25
            a1 = a0 + (math.pi / 12)
            rad = max(w, h)
            draw.polygon([(cx, cy), (cx + math.cos(a0) * rad, cy + math.sin(a0) * rad), (cx + math.cos(a1) * rad, cy + math.sin(a1) * rad)], fill=hex_to_rgba(accent, 45))
    elif pattern == "stripe":
        for x in range(0, w, 64):
            draw.rectangle([x, 0, x + 28, h], fill=hex_to_rgba(accent, 30))

    # 3D-extruded headline
    shake_x = int(math.sin(u * 45.0) * 6) if (0.35 <= u <= 0.45) else 0
    fs = max(44, int(min(w, h) * 0.085))
    shadow_pl = render_text_plate_rgba(headline, fs, "#181715", role="retro_chunky", max_width=safe["max_text_width"])
    main_pl = render_text_plate_rgba(headline, fs, "#FFF8E7", role="retro_chunky", outline_hex="#181715", outline_px=5, max_width=safe["max_text_width"])
    _paste_center(bg, shadow_pl, cx + 8 + shake_x, int(h * 0.36) + 8)
    _paste_center(bg, main_pl, cx + shake_x, int(h * 0.36))

    # Slammed ink stamp
    if u >= 0.25:
        st_u = overshoot_back(min(1.0, (u - 0.25) / 0.2))
        st_pl = render_text_plate_rgba(stamp, max(28, int(w * 0.042)), "#FFF8E7", role="impact", outline_hex="#181715", outline_px=3, max_width=320)
        sw, sh_b = st_pl.width + 36, st_pl.height + 24
        stamp_img = Image.new("RGBA", (sw, sh_b), (0, 0, 0, 0))
        sd = ImageDraw.Draw(stamp_img)
        sd.rounded_rectangle([0, 0, sw - 1, sh_b - 1], radius=12, fill=hex_to_rgba("#B91C1C", 230), outline=(255, 248, 231, 240), width=4)
        _paste_center(stamp_img, st_pl, sw // 2, sh_b // 2)
        stamp_rot = stamp_img.rotate(-10, expand=True, resample=Image.Resampling.BICUBIC)
        _paste_center(bg, stamp_rot, int(w * 0.68), int(h * 0.62), scale=1.25 - 0.25 * st_u)
    canvas.alpha_composite(bg)


_PRIMITIVE_DISPATCH = {
    "behind_head_word": _draw_behind_head_word,
    "frosted_glass_card": _draw_frosted_glass_card,
    "blurred_pull_quote": _draw_blurred_pull_quote,
    "landing_page_card_dive": _draw_landing_page_card_dive,
    "behind_head_ambient_gfx": _draw_behind_head_ambient_gfx,
    "typing_search_bar": _draw_typing_search_bar,
    "trend_line_cutaway": _draw_trend_line_cutaway,
    "gold_orb_card_fan": _draw_gold_orb_card_fan,
    "cursor_button_click": _draw_cursor_button_click,
    "checklist_and_rolling_numbers": _draw_checklist_and_rolling_numbers,
    "chat_phone_avatar_card": _draw_chat_phone_avatar_card,
    "sticker_icon_chip": _draw_sticker_icon_chip,
    "hand_drawn_marks": _draw_hand_drawn_marks,
    "retro_poster_elements": _draw_retro_poster_elements,
}


def build_ffmpeg_burst_overlay_expr(
    input_idx: int,
    start_sec: float,
    end_sec: float,
    *,
    in_label: str = "v_cur",
    out_label: str = "v_next",
) -> tuple[list[str], str]:
    """Always emit setpts=PTS-STARTPTS+{start}/TB so sparse burst overlays animate from frame 0 at start_sec."""
    s = max(0.0, float(start_sec))
    e = max(s + 0.05, float(end_sec))
    ov_lbl = f"mg_burst_{input_idx}"
    lines = [
        f"[{input_idx}:v]setpts=PTS-STARTPTS+{s:.3f}/TB,format=rgba[{ov_lbl}]",
        f"[{in_label}][{ov_lbl}]overlay=x=0:y=0:eof_action=pass:enable='between(t,{s:.3f},{e:.3f})'[{out_label}]",
    ]
    return lines, out_label


class MographSceneRenderer:
    """Pure-Python 1-frame streaming and sparse RGBA burst encoder for all 14 primitives."""

    def render_cue_frame(
        self,
        cue: MographCue,
        frame_idx: int,
        total_frames: int,
        width: int,
        height: int,
        fps: float,
        context: dict[str, Any] | None = None,
    ) -> np.ndarray:
        """Render a single (H, W, 4) uint8 RGBA frame for the given cue."""
        ctx = context or {}
        u = clamp01(frame_idx / max(1, total_frames - 1))
        t_local = frame_idx / max(1.0, float(fps or 30.0))
        canvas = Image.new("RGBA", (int(width), int(height)), (0, 0, 0, 0))
        fn = _PRIMITIVE_DISPATCH.get(cue.primitive)
        if fn is not None:
            fn(canvas, cue, u, t_local, int(width), int(height), ctx)
        return np.asarray(canvas, dtype=np.uint8)

    def iter_rgba_frames(
        self,
        cue: MographCue,
        width: int,
        height: int,
        fps: float = 30.0,
        context: dict[str, Any] | None = None,
    ) -> Iterator[np.ndarray]:
        """Lazy 1-frame generator keeping peak RAM minimal during behind-head compositing."""
        dur = max(0.1, float(cue.end) - float(cue.start))
        n_frames = max(1, int(round(dur * max(1.0, float(fps or 30.0)))))
        for idx in range(n_frames):
            yield self.render_cue_frame(cue, idx, n_frames, width, height, fps, context=context)

    def render_burst_clip(
        self,
        cue: MographCue,
        out_path: Path,
        width: int = 1080,
        height: int = 1920,
        fps: float = 30.0,
        context: dict[str, Any] | None = None,
    ) -> Path:
        """Write sparse transparent RGBA burst clip via fast qtrle (.mov) or png/matroska (never slow vp9).

        Routes FFmpeg stderr to a temp log file so Windows pipes NEVER deadlock on >4KB logs.
        """
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = out_path.suffix.lower()
        codec_args = ["-c:v", "qtrle", "-pix_fmt", "argb"] if suffix == ".mov" else ["-c:v", "png", "-pix_fmt", "rgba"]

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            f"{int(width)}x{int(height)}",
            "-r",
            f"{float(fps):.3f}",
            "-i",
            "-",
            *codec_args,
            str(out_path),
        ]
        stderr_log = out_path.with_suffix(".ffmpeg.log")
        with open(stderr_log, "wb") as err_f:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_f)
            try:
                for rgba in self.iter_rgba_frames(cue, width, height, fps, context=context):
                    assert proc.stdin is not None
                    try:
                        proc.stdin.write(np.ascontiguousarray(rgba, dtype=np.uint8).tobytes())
                    except BrokenPipeError:
                        break
                if proc.stdin is not None:
                    proc.stdin.close()
                ret = proc.wait(timeout=120)
            except Exception:
                proc.kill()
                proc.wait(timeout=5)
                raise
        if ret != 0 or not out_path.exists():
            err_txt = stderr_log.read_text(encoding="utf-8", errors="replace") if stderr_log.exists() else ""
            stderr_log.unlink(missing_ok=True)
            raise RuntimeError(f"Burst RGBA encode failed ({cue.primitive}): {err_txt.strip()}")
        stderr_log.unlink(missing_ok=True)
        return out_path
