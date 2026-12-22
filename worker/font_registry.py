"""Cross-platform font registry, Windows-safe FFmpeg filter path escaper, & dynamic canvas_safe_rect()."""

from __future__ import annotations

import logging
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from PIL import ImageFont

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_FONTS_DIR = ROOT_DIR / "assets" / "fonts"

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Canonical bundled / fallback font file search order per role
FONT_ROLE_CANDIDATES: dict[str, list[str]] = {
    "sans": [
        "Inter-Bold.ttf",
        "Inter-Regular.ttf",
        "Montserrat-Bold.ttf",
        "Poppins-Bold.ttf",
        "segoeui.ttf",
        "arial.ttf",
    ],
    "sans_bold": [
        "Inter-Bold.ttf",
        "Montserrat-ExtraBold.ttf",
        "Montserrat-Bold.ttf",
        "Poppins-ExtraBold.ttf",
        "segoeuib.ttf",
        "arialbd.ttf",
    ],
    "display": [
        "Anton-Regular.ttf",
        "Oswald-Bold.ttf",
        "BebasNeue-Regular.ttf",
        "Montserrat-Black.ttf",
        "impact.ttf",
        "arialbd.ttf",
    ],
    "impact": [
        "Anton-Regular.ttf",
        "Oswald-Bold.ttf",
        "impact.ttf",
        "Montserrat-Black.ttf",
        "arialbd.ttf",
    ],
    "serif": [
        "PlayfairDisplay-Bold.ttf",
        "DMSerifDisplay-Regular.ttf",
        "Gloock-Regular.ttf",
        "arial.ttf",
    ],
    "serif_italic": [
        "PlayfairDisplay-Italic.ttf",
        "PlayfairDisplay-Bold.ttf",
        "DMSerifDisplay-Regular.ttf",
        "arial.ttf",
    ],
    "gloock": [
        "Gloock-Regular.ttf",
        "PlayfairDisplay-Bold.ttf",
        "DMSerifDisplay-Regular.ttf",
        "arialbd.ttf",
    ],
    "retro_chunky": [
        "LuckiestGuy-Regular.ttf",
        "Anton-Regular.ttf",
        "Oswald-Bold.ttf",
        "BebasNeue-Regular.ttf",
        "impact.ttf",
    ],
    "devanagari": [
        "NotoSansDevanagari-Bold.ttf",
        "NotoSansDevanagari-SemiBold.ttf",
        "Hind-Bold.ttf",
        "Mukta-Bold.ttf",
        "Teko-Bold.ttf",
    ],
    "emoji": [
        "NotoColorEmoji.ttf",
    ],
}

# Family-name aliases -> candidate files
FONT_FAMILY_FILES: dict[str, list[str]] = {
    "inter": ["Inter-Bold.ttf", "Inter-Regular.ttf", "Montserrat-Bold.ttf"],
    "playfair display": ["PlayfairDisplay-Bold.ttf", "DMSerifDisplay-Regular.ttf"],
    "playfair display italic": ["PlayfairDisplay-Italic.ttf", "PlayfairDisplay-Bold.ttf"],
    "oswald": ["Oswald-Bold.ttf", "Anton-Regular.ttf", "BebasNeue-Regular.ttf"],
    "anton": ["Anton-Regular.ttf", "Oswald-Bold.ttf", "impact.ttf"],
    "gloock": ["Gloock-Regular.ttf", "PlayfairDisplay-Bold.ttf", "DMSerifDisplay-Regular.ttf"],
    "montserrat": ["Montserrat-Bold.ttf", "Montserrat-ExtraBold.ttf", "Montserrat-Regular.ttf"],
    "montserrat black": ["Montserrat-Black.ttf", "Montserrat-ExtraBold.ttf"],
    "montserrat extrabold": ["Montserrat-ExtraBold.ttf", "Montserrat-Bold.ttf"],
    "bebas neue": ["BebasNeue-Regular.ttf", "Anton-Regular.ttf"],
    "dm serif display": ["DMSerifDisplay-Regular.ttf", "PlayfairDisplay-Bold.ttf"],
    "poppins": ["Poppins-Bold.ttf", "Poppins-ExtraBold.ttf"],
    "luckiest guy": ["LuckiestGuy-Regular.ttf", "Anton-Regular.ttf"],
    "noto sans devanagari": ["NotoSansDevanagari-Bold.ttf", "NotoSansDevanagari-SemiBold.ttf"],
    "noto color emoji": ["NotoColorEmoji.ttf"],
    "rock salt": ["RockSalt-Regular.ttf", "Kalam-Bold.ttf"],
    "rozha one": ["RozhaOne-Regular.ttf", "NotoSansDevanagari-Bold.ttf"],
    "teko": ["Teko-Bold.ttf", "NotoSansDevanagari-Bold.ttf"],
    "kalam": ["Kalam-Bold.ttf", "NotoSansDevanagari-Bold.ttf"],
    "mukta": ["Mukta-Bold.ttf", "NotoSansDevanagari-Bold.ttf"],
    "hind": ["Hind-Bold.ttf", "Hind-Medium.ttf", "NotoSansDevanagari-Bold.ttf"],
}


def contains_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI_RE.search(text or ""))


def escape_ffmpeg_filter_path(path: str | Path) -> str:
    """Escape Windows/POSIX path cleanly for FFmpeg filter arguments (ass/subtitles/fontsdir).

    Converts backslashes to `/`, escapes Windows drive colons (`D\\:/...`), and escapes `'`.
    Returns unquoted escaped string so callers can wrap in `'...'` safely.
    """
    p = Path(path)
    try:
        posix_str = p.resolve().as_posix()
    except OSError:
        posix_str = str(p).replace("\\", "/")
    return posix_str.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def _system_font_fallbacks() -> list[Path]:
    cands: list[Path] = []
    if os.name == "nt":
        win_fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        for name in ("segoeui.ttf", "segoeuib.ttf", "arial.ttf", "arialbd.ttf", "NirmalaB.ttf", "Nirmala.ttf"):
            p = win_fonts / name
            if p.is_file():
                cands.append(p)
    else:
        for base in (
            Path("/usr/share/fonts/truetype/dejavu"),
            Path("/usr/share/fonts/truetype/liberation"),
            Path("/usr/share/fonts/truetype/noto"),
            Path("/usr/share/fonts"),
        ):
            if base.is_dir():
                for p in sorted(base.rglob("*.ttf"))[:8]:
                    cands.append(p)
    return cands


@lru_cache(maxsize=128)
def resolve_font_path(
    role_or_family: str = "sans_bold",
    *,
    text: str = "",
    fonts_dir: Path | None = None,
    custom_font_path: Path | None = None,
) -> Path | None:
    """Resolve best available .ttf/.otf path with Devanagari safety and offline system fallbacks."""
    if custom_font_path is not None:
        cp = Path(custom_font_path)
        if cp.is_file() and cp.stat().st_size > 0:
            if not contains_devanagari(text):
                return cp

    search_dirs: list[Path] = []
    if fonts_dir is not None:
        search_dirs.append(Path(fonts_dir))
    if DEFAULT_FONTS_DIR not in search_dirs:
        search_dirs.append(DEFAULT_FONTS_DIR)

    if contains_devanagari(text):
        candidates = list(FONT_ROLE_CANDIDATES["devanagari"])
    else:
        key = (role_or_family or "sans_bold").strip().lower()
        candidates = list(FONT_FAMILY_FILES.get(key) or FONT_ROLE_CANDIDATES.get(key) or FONT_ROLE_CANDIDATES["sans_bold"])

    for d in search_dirs:
        if not d.exists():
            continue
        for fname in candidates:
            p = d / fname
            if p.is_file() and p.stat().st_size > 0:
                return p
        # Direct filename match if caller passed e.g. "Inter-Bold.ttf"
        direct = d / str(role_or_family)
        if direct.is_file() and direct.stat().st_size > 0:
            return direct

    # Any bundled TTF fallback
    for d in search_dirs:
        if d.exists():
            for p in sorted(d.glob("*.ttf")):
                if p.stat().st_size > 0:
                    return p

    # OS fallback when assets/fonts is empty offline
    for sys_p in _system_font_fallbacks():
        return sys_p
    return None


def resolve_ass_font_name(
    role_or_family: str = "Inter",
    *,
    text: str = "",
    brand_font_name: str | None = None,
) -> str:
    """Return HarfBuzz-compatible font family name for libass (.ass) subtitles."""
    if contains_devanagari(text):
        return "Noto Sans Devanagari"
    if brand_font_name and brand_font_name.strip():
        return brand_font_name.strip()
    key = (role_or_family or "Inter").strip().lower()
    mapping = {
        "sans": "Inter",
        "sans_bold": "Inter",
        "display": "Anton",
        "impact": "Anton",
        "serif": "Playfair Display",
        "serif_italic": "Playfair Display",
        "gloock": "Gloock",
        "retro_chunky": "Luckiest Guy",
        "oswald": "Oswald",
        "anton": "Anton",
        "inter": "Inter",
        "playfair display": "Playfair Display",
        "playfair display italic": "Playfair Display",
    }
    return mapping.get(key, role_or_family.strip() or "Inter")


def load_pil_font(
    role_or_family: str = "sans_bold",
    size: int = 48,
    *,
    text: str = "",
    fonts_dir: Path | None = None,
    custom_font_path: Path | None = None,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a Pillow FreeTypeFont safely across Windows/Linux, falling back cleanly offline."""
    px = max(10, int(size))
    p = resolve_font_path(
        role_or_family,
        text=text,
        fonts_dir=fonts_dir,
        custom_font_path=custom_font_path,
    )
    if p is not None:
        try:
            return ImageFont.truetype(str(p), size=px)
        except Exception as exc:
            logger.debug("Could not load font %s (%s)", p, exc)
    try:
        return ImageFont.load_default(size=px)
    except TypeError:
        return ImageFont.load_default()


def canvas_safe_rect(width: int = 1080, height: int = 1920) -> dict[str, Any]:
    """Compute aspect-aware safe zone geometry dynamically for 9:16, 1:1, and 16:9 canvases.

    For 9:16 (1080x1920), respects Meta Reels & YouTube Shorts UI intersection:
      - Critical overlays: left >= 110, right <= 940, top >= 120, bottom <= 1500
      - Subtitle/caption safe box: x: 120..888 (left of right-edge engagement rail), y: 288..1248
    """
    w = max(320, int(width or 1080))
    h = max(320, int(height or 1920))
    aspect = float(w) / float(h)

    if aspect <= 0.72:
        # 9:16 vertical (1080x1920 canonical scaling)
        sx = w / 1080.0
        sy = h / 1920.0
        left = int(round(120 * sx))
        right = int(round(888 * sx))
        top = int(round(288 * sy))
        bottom = int(round(1248 * sy))
        critical_left = int(round(110 * sx))
        critical_right = int(round(940 * sx))
        critical_top = int(round(120 * sy))
        critical_bottom = int(round(1500 * sy))
        wm_w = max(120, int(round(172 * sx)))
        wm_h = max(38, int(round(54 * sy)))
        wm_x = int(round(48 * sx))
        wm_y = int(round(130 * sy))
        wm_alt_y = int(round(1420 * sy))
        hook_y = int(round(310 * sy))
        progress_y = int(round(108 * sy))
        brand_sz = max(64, int(round(96 * sx)))
        brand_x = max(critical_left, critical_right - brand_sz)
        brand_y = critical_top + 12
    elif aspect <= 1.25:
        # 1:1 square (e.g. 1080x1080 Explainer / Retro)
        left = int(round(w * 0.08))
        right = int(round(w * 0.92))
        top = int(round(h * 0.10))
        bottom = int(round(h * 0.88))
        critical_left = int(round(w * 0.06))
        critical_right = int(round(w * 0.94))
        critical_top = int(round(h * 0.06))
        critical_bottom = int(round(h * 0.92))
        wm_w = max(120, int(round(172 * (w / 1080.0))))
        wm_h = max(38, int(round(54 * (h / 1080.0))))
        wm_x = int(round(w * 0.045))
        wm_y = int(round(h * 0.055))
        wm_alt_y = int(round(h * 0.86))
        hook_y = int(round(h * 0.14))
        progress_y = int(round(h * 0.035))
        brand_sz = max(64, int(round(w * 0.08)))
        brand_x = max(critical_left, critical_right - brand_sz)
        brand_y = critical_top + 10
    else:
        # 16:9 landscape (e.g. 1920x1080 Vox / Layercut)
        left = int(round(w * 0.07))
        right = int(round(w * 0.93))
        top = int(round(h * 0.09))
        bottom = int(round(h * 0.89))
        critical_left = int(round(w * 0.05))
        critical_right = int(round(w * 0.95))
        critical_top = int(round(h * 0.05))
        critical_bottom = int(round(h * 0.92))
        wm_w = 172
        wm_h = 54
        wm_x = int(round(w * 0.04))
        wm_y = int(round(h * 0.055))
        wm_alt_y = int(round(h * 0.86))
        hook_y = int(round(h * 0.13))
        progress_y = int(round(h * 0.03))
        brand_sz = max(64, int(round(h * 0.085)))
        brand_x = max(critical_left, critical_right - brand_sz)
        brand_y = critical_top + 10

    seam_y = h // 2
    return {
        "width": w,
        "height": h,
        "aspect": round(aspect, 4),
        "left": left,
        "right": right,
        "top": top,
        "bottom": bottom,
        "center_x": (left + right) // 2,
        "max_text_width": max(200, right - left),
        "critical_left": critical_left,
        "critical_right": critical_right,
        "critical_top": critical_top,
        "critical_bottom": critical_bottom,
        "seam_y": seam_y,
        "hook_y_default": hook_y,
        "progress_y_default": progress_y,
        "watermark_default": {
            "x": wm_x,
            "y": wm_y,
            "alt_y": wm_alt_y,
            "w": wm_w,
            "h": wm_h,
            "anchor": "top_left",
        },
        "brand_logo_default": {
            "x": brand_x,
            "y": brand_y,
            "w": brand_sz,
            "h": brand_sz,
        },
    }
