"""Stage 7a: Devanagari-safe pysubs2 libass (.ass) Motion-Typography & Karaoke Compiler."""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pysubs2

from backend.config import Settings, get_settings
from worker.font_registry import canvas_safe_rect
from worker.manifest import CaptionPreset, CaptionWord, ClipManifest, DepthHeroBeat
from worker.templates.registry import (
    CaptionTemplateSpec,
    hex_to_ass_abgr,
    resolve_template_for_clip,
)

logger = logging.getLogger(__name__)

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
DEVANAGARI_COMBINING_RE = re.compile(
    r"[\u0900-\u0903\u093A-\u094F\u0951-\u0957\u0962-\u0963\u093C]"
)


@dataclass(frozen=True)
class CaptionStylePreset:
    name: str
    font_name: str
    font_size: int
    primary_abgr: str
    secondary_abgr: str
    outline_abgr: str
    back_abgr: str
    bold: int
    outline: int
    shadow: int
    uppercase: bool


# Backward-compatible export for legacy imports
PRESETS: dict[CaptionPreset, CaptionStylePreset] = {
    "hormozi_yellow": CaptionStylePreset(
        name="Hormozi Bold Yellow",
        font_name="Anton",
        font_size=72,
        primary_abgr="&H0000D7FF",
        secondary_abgr="&H00FFFFFF",
        outline_abgr="&H00000000",
        back_abgr="&H80000000",
        bold=-1,
        outline=5,
        shadow=2,
        uppercase=True,
    ),
    "clean_minimal": CaptionStylePreset(
        name="Clean Minimal White",
        font_name="Montserrat",
        font_size=54,
        primary_abgr="&H00FFFFFF",
        secondary_abgr="&H00B8B8B8",
        outline_abgr="&H00181818",
        back_abgr="&H64000000",
        bold=-1,
        outline=3,
        shadow=1,
        uppercase=False,
    ),
    "neon_pop": CaptionStylePreset(
        name="Neon Pop",
        font_name="Anton",
        font_size=70,
        primary_abgr="&H00FFFF00",
        secondary_abgr="&H00FFFFFF",
        outline_abgr="&H00380028",
        back_abgr="&H80140014",
        bold=-1,
        outline=5,
        shadow=2,
        uppercase=True,
    ),
    "podcast_split": CaptionStylePreset(
        name="Podcast Split Seam",
        font_name="Montserrat",
        font_size=56,
        primary_abgr="&H0026C7FF",
        secondary_abgr="&H00FFFFFF",
        outline_abgr="&H00000000",
        back_abgr="&HA0000000",
        bold=-1,
        outline=5,
        shadow=2,
        uppercase=True,
    ),
}


def normalize_nfc(text: str) -> str:
    """Invariant 1: Normalize all subtitle text to Unicode NFC so Devanagari matras combine properly."""
    return unicodedata.normalize("NFC", text or "")


def contains_devanagari(text: str) -> bool:
    return bool(DEVANAGARI_RE.search(text or ""))


def _format_ass_time(seconds: float) -> str:
    s = max(0.0, float(seconds))
    total_cs = int(round(s * 100))
    cs = total_cs % 100
    total_sec = total_cs // 100
    sec = total_sec % 60
    total_min = total_sec // 60
    minutes = total_min % 60
    hours = total_min // 60
    return f"{hours}:{minutes:02d}:{sec:02d}.{cs:02d}"


_COLOR_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")


def _escape_ass_text(text: str) -> str:
    clean = _COLOR_EMOJI_RE.sub("", normalize_nfc(text))
    return clean.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def _hex_to_pysubs2_color(hex_color: str, opacity: float = 1.0) -> pysubs2.Color:
    raw = hex_color.strip().lstrip("#")
    r = int(raw[0:2], 16)
    g = int(raw[2:4], 16)
    b = int(raw[4:6], 16)
    a = int(round((1.0 - max(0.0, min(1.0, opacity))) * 255))
    return pysubs2.Color(r=r, g=g, b=b, a=a)


def _apply_case_transform(word: str, mode: str) -> str:
    clean = normalize_nfc(word)
    if contains_devanagari(clean):
        # Devanagari has no letter case; never mutate Unicode codepoints
        return clean
    if mode == "upper":
        return clean.upper()
    if mode == "lower":
        return clean.lower()
    if mode == "sentence":
        return clean[:1].upper() + clean[1:].lower() if clean else clean
    return clean


def _count_grapheme_bases(word: str) -> int:
    """Count visual base characters (excluding combining marks/virama) for pill box calibration."""
    nfc = normalize_nfc(word)
    stripped = DEVANAGARI_COMBINING_RE.sub("", nfc).replace("\u094D", "")
    return max(1, len(stripped))


def measure_text_box_px(
    text: str,
    font_size: int,
    font_path: Path | None = None,
    is_upper: bool = False,
) -> tuple[float, float]:
    """Measure approximate pixel width/height using uharfbuzz if available, else calibrated metrics."""
    nfc = normalize_nfc(text)
    is_dev = contains_devanagari(nfc)
    if font_path is not None and font_path.exists():
        try:
            import uharfbuzz as hb  # type: ignore[import-not-found]

            blob = hb.Blob.from_file_path(str(font_path))
            face = hb.Face(blob)
            font = hb.Font(face)
            upem = face.upem or 1000
            scale = font_size / float(upem)
            buf = hb.Buffer()
            buf.add_str(nfc)
            buf.guess_segment_properties()
            hb.shape(font, buf)
            adv_x = sum(pos.x_advance for pos in (buf.glyph_positions or [])) * scale
            if adv_x > 0:
                line_h = font_size * (1.4 if is_dev else 1.18)
                return adv_x, line_h
        except Exception:
            pass

    char_factor = 0.58 if is_dev else (0.62 if is_upper else 0.54)
    width = 0.0
    for token in re.split(r"(\s+)", nfc):
        if not token:
            continue
        if token.isspace():
            width += font_size * 0.28 * len(token)
        else:
            width += _count_grapheme_bases(token) * font_size * char_factor
    height = font_size * (1.4 if is_dev else 1.18)
    return max(float(font_size) * 0.75, width), height


def _ass_rounded_rect_drawing(x0: int, y0: int, x1: int, y1: int, radius: int) -> str:
    """Build an ASS \\p1 vector rounded-rectangle Bezier drawing in 1080x1920 pixel space."""
    w = max(8, x1 - x0)
    h = max(8, y1 - y0)
    r = max(2, min(radius, w // 2, h // 2))
    return (
        f"m {x0 + r} {y0} "
        f"l {x1 - r} {y0} "
        f"b {x1} {y0} {x1} {y0} {x1} {y0 + r} "
        f"l {x1} {y1 - r} "
        f"b {x1} {y1} {x1} {y1} {x1 - r} {y1} "
        f"l {x0 + r} {y1} "
        f"b {x0} {y1} {x0} {y1} {x0} {y1 - r} "
        f"l {x0} {y0 + r} "
        f"b {x0} {y0} {x0} {y0} {x0 + r} {y0}"
    )


def group_words_into_lines(
    words: list[CaptionWord],
    max_words_per_line: int = 3,
    max_line_duration: float = 2.0,
    max_gap_sec: float = 0.55,
) -> list[list[CaptionWord]]:
    """Group word timestamps into punchy 1-4 word display lines (supports Hindi danda ।)."""
    if not words:
        return []

    lines: list[list[CaptionWord]] = []
    current: list[CaptionWord] = []

    for w in words:
        if not current:
            current.append(w)
            continue

        gap = w.start - current[-1].end
        projected_dur = w.end - current[0].start
        prev_punct = current[-1].word.endswith((".", "?", "!", ",", ";", "।"))

        if (
            len(current) >= max_words_per_line
            or projected_dur > max_line_duration
            or gap > max_gap_sec
            or (prev_punct and len(current) >= 2)
        ):
            lines.append(current)
            current = [w]
        else:
            current.append(w)

    if current:
        lines.append(current)

    merged: list[list[CaptionWord]] = []
    for line in lines:
        if (
            len(line) == 1
            and merged
            and max_words_per_line >= 2
            and len(merged[-1]) <= max(3, max_words_per_line)
            and (line[0].start - merged[-1][-1].end) <= 1.0
            and (line[0].end - merged[-1][0].start) <= 3.6
        ):
            merged[-1].append(line[0])
        else:
            merged.append(line)
    return merged


def _resolve_caption_y_for_time(
    manifest: ClipManifest,
    t: float,
    template: CaptionTemplateSpec | None = None,
) -> int:
    """Resolve safe-zone caption Y coordinate based on active shot layout."""
    split_y = template.style.split_y if template else 960
    default_y = template.style.default_y if template else 1150
    for shot in manifest.shots:
        if shot.start <= t <= shot.end:
            if shot.layout == "SPLIT":
                return split_y
            # Keep user override if explicitly tuned away from 1150, otherwise honor template default_y
            base_y = shot.caption_y if shot.caption_y != 1150 else default_y
            return max(288, min(1248, base_y))
    return default_y


_DEV_VOWELS: dict[str, str] = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "अं": "am", "अः": "ah",
}
_DEV_MATRAS: dict[str, str] = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ं": "n", "ँ": "n", "ः": "h",
}
_DEV_CONSONANTS: dict[str, str] = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "n",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h", "क़": "q", "ख़": "kh",
    "ग़": "gh", "ज़": "z", "ड़": "d", "ढ़": "dh", "फ़": "f",
}
_DEV_DIGITS: dict[str, str] = {
    "०": "0", "१": "1", "२": "2", "३": "3", "४": "4",
    "५": "5", "६": "6", "७": "7", "८": "8", "९": "9",
}


def devanagari_word_to_hinglish_fallback(token: str) -> str:
    """Deterministic phonetic Devanagari->Romanized Hinglish fallback (never leaves Devanagari behind)."""
    text = normalize_nfc(token)
    if not contains_devanagari(text):
        return text
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if ch in _DEV_DIGITS:
            out.append(_DEV_DIGITS[ch])
        elif ch in _DEV_VOWELS:
            out.append(_DEV_VOWELS[ch])
        elif ch in _DEV_CONSONANTS:
            base = _DEV_CONSONANTS[ch]
            if nxt == "़":  # nukta already handled on precomposed, ignore stray
                i += 1
                nxt = text[i + 1] if i + 1 < n else ""
            if nxt == "्":  # virama/halant: suppress inherent schwa
                out.append(base)
                i += 2
                continue
            if nxt in _DEV_MATRAS:
                out.append(base + _DEV_MATRAS[nxt])
                i += 2
                continue
            # Inherent 'a' except word-final consonant
            if i < n - 1 and ("\u0900" <= nxt <= "\u097F") and nxt not in ("।", "॥"):
                out.append(base + "a")
            else:
                out.append(base)
        elif ch in _DEV_MATRAS:
            out.append(_DEV_MATRAS[ch])
        elif ch == "्":
            pass
        elif ch in ("।", "॥"):
            out.append(".")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


async def transliterate_words_to_hinglish(
    words: list[CaptionWord],
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
) -> list[CaptionWord]:
    """1-to-1 Devanagari-to-Romanized Hinglish transliteration preserving exact word timestamps.

    Batches in <=40-word windows so long clips never suffer global length mismatch, and
    applies phonetic fallback on any stubborn batch so 0 Devanagari leaks into Hinglish captions.
    """
    if not words or not any(contains_devanagari(w.word) for w in words):
        return words

    settings = settings or get_settings()
    if not settings.openrouter_api_key and transport is None:
        return [
            CaptionWord(
                id=w.id,
                word=devanagari_word_to_hinglish_fallback(w.word),
                start=w.start,
                end=w.end,
                emphasis=w.emphasis,
                confidence=w.confidence,
            )
            for w in words
        ]

    url = f"{settings.openrouter_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
    }
    client_kwargs: dict[str, Any] = {}
    if transport is not None:
        client_kwargs["transport"] = transport

    out_words: list[CaptionWord] = []
    batch_size = 40

    async with httpx.AsyncClient(**client_kwargs) as client:
        for b_start in range(0, len(words), batch_size):
            batch = words[b_start : b_start + batch_size]
            if not any(contains_devanagari(w.word) for w in batch):
                out_words.extend(batch)
                continue

            source_tokens = [normalize_nfc(w.word) for w in batch]
            prompt = (
                "Transliterate each Hindi/Devanagari word into natural conversational Romanized Hinglish "
                "(Latin letters like 'haan', 'bhai', 'main', 'wapas', 'raha', 'tha', 'samshan', 'karo', 'kya') "
                "in an exact 1-to-1 JSON array of the EXACT same length. "
                "Do NOT translate meaning, do NOT merge or split tokens, keep English words and punctuation verbatim.\n"
                f"Input ({len(source_tokens)} items): {json.dumps(source_tokens, ensure_ascii=False)}\n"
                'Respond strictly as JSON: {"words": ["..."]}'
            )
            body: dict[str, Any] = {
                "model": settings.openrouter_highlight_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": max(320, len(source_tokens) * 14),
                "response_format": {"type": "json_object"},
                "reasoning": {"effort": "none"},
            }
            roman_list: list[str] | None = None
            for attempt in range(2):
                try:
                    resp = await client.post(url, headers=headers, json=body, timeout=45.0)
                    resp.raise_for_status()
                    data = resp.json()
                    usage = data.get("usage")
                    if cost_accumulator is not None and isinstance(usage, dict) and usage.get("cost") is not None:
                        try:
                            cost_accumulator.append(float(usage["cost"]))
                        except (TypeError, ValueError):
                            pass
                    content = data["choices"][0]["message"]["content"]
                    parsed = json.loads(content)
                    cand_list = parsed.get("words") or []
                    if len(cand_list) == len(batch):
                        roman_list = [str(item) for item in cand_list]
                        break
                    logger.warning(
                        "Hinglish transliteration batch %d length mismatch (%d != %d, attempt %d)",
                        b_start // batch_size,
                        len(cand_list),
                        len(batch),
                        attempt + 1,
                    )
                except Exception as exc:
                    logger.warning("Hinglish transliteration batch failed (%s)", exc)

            if roman_list is not None:
                for i, w in enumerate(batch):
                    tok = roman_list[i]
                    if contains_devanagari(tok):
                        tok = devanagari_word_to_hinglish_fallback(tok)
                    out_words.append(
                        CaptionWord(
                            id=w.id,
                            word=tok,
                            start=w.start,
                            end=w.end,
                            emphasis=w.emphasis,
                            confidence=w.confidence,
                        )
                    )
            else:
                for w in batch:
                    out_words.append(
                        CaptionWord(
                            id=w.id,
                            word=devanagari_word_to_hinglish_fallback(w.word),
                            start=w.start,
                            end=w.end,
                            emphasis=w.emphasis,
                            confidence=w.confidence,
                        )
                    )

    return out_words


def _is_split_or_non_portrait(manifest: ClipManifest) -> bool:
    is_split = any(s.layout == "SPLIT" for s in (manifest.shots or [])) or (
        manifest.scene_layout_map is not None
        and any(seg.layout == "SPLIT" for seg in (manifest.scene_layout_map.segments or []))
    )
    return is_split or (not bool(manifest.has_headroom_portrait)) or manifest.depth_fallback_reason == "non_portrait_layout"


def _fit_font_size_to_safe_width(
    lines: Sequence[str],
    font_size: int,
    font_path: Path | None,
    is_upper: bool,
    max_width_px: int = 768,
    min_font_size: int = 28,
) -> tuple[int, float, float]:
    """Measure lines and clamp font_size so widest line fits inside 2026 safe band (x=120..888 -> 768px)."""
    if not lines:
        return font_size, 0.0, 0.0
    eff = max(min_font_size, int(font_size))
    max_w = 0.0
    total_h = 0.0
    for ln in lines:
        lw, lh = measure_text_box_px(ln, eff, font_path=font_path, is_upper=is_upper)
        max_w = max(max_w, lw)
        total_h += lh
    if max_w > max_width_px and max_w > 0:
        ratio = float(max_width_px) / max_w
        eff = max(min_font_size, int(eff * ratio * 0.96))
        max_w = 0.0
        total_h = 0.0
        for ln in lines:
            lw, lh = measure_text_box_px(ln, eff, font_path=font_path, is_upper=is_upper)
            max_w = max(max_w, lw)
            total_h += lh
    return eff, max_w, total_h


def _pick_depth_headline(manifest: ClipManifest, words: list[CaptionWord]) -> str:
    raw = normalize_nfc((manifest.on_screen_hook or manifest.hook_title or "").strip())
    if raw:
        tokens = raw.split()
        return " ".join(tokens[:3])
    emph = [normalize_nfc(w.word) for w in words if w.emphasis]
    if emph:
        return " ".join(emph[:2])
    if words:
        return " ".join(normalize_nfc(w.word) for w in words[:2])
    return ""


def _build_depth_ssa_style(
    template: CaptionTemplateSpec,
    overrides: dict[str, Any],
    has_dev: bool,
    hero_scale: float,
    opacity: float = 0.96,
    variant_override: str | None = None,
) -> pysubs2.SSAStyle:
    depth = template.depth
    variant_key = str(variant_override or overrides.get("variant") or "monument").lower()
    variant_cfg = depth.variants.get(variant_key, {}) if (depth and depth.variants) else {}
    if depth is not None:
        if has_dev:
            hero_font = str(variant_cfg.get("devanagari_hero_font") or depth.devanagari_hero_font)
            hero_size = depth.devanagari_hero_size
        else:
            hero_font = str(variant_cfg.get("latin_hero_font") or depth.latin_hero_font)
            hero_size = depth.latin_hero_size
        hero_hex = str(variant_cfg.get("accent_hex") or depth.hero_colors_hex[0])
    else:
        hero_font = template.devanagari.font_name if has_dev else template.latin.font_name
        hero_size = 220
        hero_hex = template.colors.accent_hex

    return pysubs2.SSAStyle(
        fontname=hero_font,
        fontsize=float(round(hero_size * hero_scale)),
        primarycolor=_hex_to_pysubs2_color(hero_hex, opacity),
        secondarycolor=_hex_to_pysubs2_color(hero_hex, opacity),
        outlinecolor=_hex_to_pysubs2_color("#000000", 0.85),
        backcolor=_hex_to_pysubs2_color("#000000", 0.5),
        bold=True,
        spacing=0.0,
        borderstyle=1,
        outline=4.0,
        shadow=4.0,
        alignment=pysubs2.Alignment.MIDDLE_CENTER,
        marginl=80,
        marginr=80,
        marginv=0,
    )


def generate_depth_hero_ass(
    manifest: ClipManifest,
    output_path: Path,
    beats: list[DepthHeroBeat] | None = None,
) -> Path:
    """Compile depth_hero.ass with ONLY behind-speaker hero beats (supports multi-template Director beats)."""
    overrides = dict(manifest.captions.template_overrides or {})
    default_tpl = resolve_template_for_clip(manifest.captions.template_id, manifest.captions.preset, overrides)
    tl = getattr(manifest, "text_layout", None)
    raw_beats = beats if beats is not None else manifest.depth_hero_beats
    if not raw_beats and tl is not None and tl.depth_beats:
        raw_beats = [
            DepthHeroBeat(
                text=" ".join(ln for ln in tb.lines if ln.strip()),
                start_sec=tb.start_sec,
                end_sec=tb.end_sec,
                emphasis=tb.emphasis,
                template_id=tb.template_id,
                variant=tb.variant,
                y_pos=tb.y_px,
                promote_to_front=(tb.promote_to_front or tb.layer == "front"),
            )
            for tb in tl.depth_beats
            if any(ln.strip() for ln in tb.lines)
        ]
    target_beats = [] if _is_split_or_non_portrait(manifest) else [b for b in raw_beats if not b.promote_to_front]
    has_dev = any(contains_devanagari(b.text) for b in target_beats)

    subs = pysubs2.SSAFile()
    subs.info["ScriptType"] = "v4.00+"
    subs.info["PlayResX"] = str(manifest.output_video.width)
    subs.info["PlayResY"] = str(manifest.output_video.height)
    subs.info["WrapStyle"] = "2"
    subs.info["ScaledBorderAndShadow"] = "yes"

    hero_scale = max(0.5, min(2.0, float(getattr(manifest, "hero_scale", 1.0) or 1.0)))
    hero_y_offset = int(getattr(manifest, "hero_y_offset", 0) or 0)
    subs.styles["DepthHero"] = _build_depth_ssa_style(default_tpl, overrides, has_dev, hero_scale, opacity=0.96)

    # Prefer canonical interactive text_layout depth_beats if caller did not pass explicit overrides
    tl = getattr(manifest, "text_layout", None)
    tl_beats_by_span: dict[tuple[int, int], Any] = {}
    if tl is not None and tl.depth_beats:
        for tb in tl.depth_beats:
            tl_beats_by_span[(int(round(tb.start_sec * 10)), int(round(tb.end_sec * 10)))] = tb

    for beat in target_beats:
        tl_match = tl_beats_by_span.get((int(round(beat.start_sec * 10)), int(round(beat.end_sec * 10))))
        beat_tpl = (
            resolve_template_for_clip(
                (tl_match.template_id if tl_match else beat.template_id),
                manifest.captions.preset,
                overrides,
            )
            if (beat.template_id or (tl_match and tl_match.template_id))
            else default_tpl
        )
        eff_var = tl_match.variant if (tl_match and tl_match.variant) else beat.variant
        style_name = "DepthHero"
        if beat.template_id or eff_var or (tl_match and tl_match.template_id):
            style_name = f"DepthHero_{beat_tpl.template_id}_{eff_var or 'default'}"
            if style_name not in subs.styles:
                subs.styles[style_name] = _build_depth_ssa_style(
                    beat_tpl,
                    overrides,
                    has_dev or contains_devanagari(beat.text),
                    hero_scale,
                    opacity=0.96,
                    variant_override=eff_var,
                )

        b_depth = beat_tpl.depth
        slam = max(60, b_depth.slam_ms) if b_depth is not None else 180
        default_y = ((b_depth.hero_y_min + b_depth.hero_y_max) // 2) if b_depth is not None else 550
        raw_lines = (tl_match.lines if (tl_match and tl_match.lines) else [beat.text])
        case_lines = [_apply_case_transform(normalize_nfc(ln), beat_tpl.case_transform) for ln in raw_lines if ln.strip()]
        txt_lines = [_escape_ass_text(ln) for ln in case_lines]
        txt = r"\N".join(txt_lines)
        cx = int(tl_match.x_px) if tl_match is not None else 504
        is_user_pos = bool(tl_match is not None and getattr(tl_match, "is_user_overridden", False))
        if is_user_pos and tl_match is not None:
            base_cy = int(tl_match.y_px)
        elif beat.y_pos is not None:
            base_cy = int(beat.y_pos)
        elif tl_match is not None:
            base_cy = int(tl_match.y_px)
        else:
            base_cy = default_y
        cy = max(160, min(1680, base_cy if is_user_pos else (base_cy + hero_y_offset)))
        scale_pct = int(round(max(0.5, min(2.0, float(tl_match.scale if tl_match is not None else 1.0))) * 100))
        rot_tag = f"\\frz{-float(tl_match.rotation_deg):.1f}" if (tl_match is not None and abs(float(tl_match.rotation_deg)) > 0.05) else ""
        fsp = r"\fsp0" if contains_devanagari("".join(raw_lines)) else ""
        base_fs = int(round(subs.styles[style_name].fontsize)) if style_name in subs.styles else 220
        fit_fs, _, _ = _fit_font_size_to_safe_width(
            case_lines,
            int(round(base_fs * (scale_pct / 100.0))),
            font_path=None,
            is_upper=(beat_tpl.case_transform == "upper" and not contains_devanagari("".join(raw_lines))),
            max_width_px=768,
            min_font_size=48,
        )
        fs_tag = f"\\fs{int(round(fit_fs / max(0.5, scale_pct / 100.0)))}" if fit_fs < int(round(base_fs * (scale_pct / 100.0))) else ""
        start_pct = max(50, int(round(scale_pct * 0.90)))
        subs.events.append(
            pysubs2.SSAEvent(
                layer=0,
                start=int(round(max(0.0, beat.start_sec) * 1000)),
                end=int(round(max(beat.start_sec + 0.05, beat.end_sec) * 1000)),
                style=style_name,
                text=f"{{\\an5{fsp}{fs_tag}{rot_tag}\\pos({cx},{cy})\\fscx{start_pct}\\fscy{start_pct}\\t(0,{slam},\\fscx{scale_pct}\\fscy{scale_pct})}}{txt}",
            )
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(subs.to_string("ass"), encoding="utf-8")
    return output_path


def _register_foreground_template_styles(
    subs: pysubs2.SSAFile,
    *,
    karaoke_style_name: str,
    pill_style_name: str,
    tpl: CaptionTemplateSpec,
    has_devanagari: bool,
) -> tuple[str, int, Any]:
    """Register Karaoke + PillBox ASS styles for one template (Devanagari-safe +10% & \\fsp0)."""
    font_layer = tpl.devanagari if has_devanagari else tpl.latin
    karaoke_font = font_layer.font_name
    karaoke_size = font_layer.font_size
    if has_devanagari:
        karaoke_size = max(karaoke_size, int(round(tpl.latin.font_size * 1.10)))

    active_color = _hex_to_pysubs2_color(tpl.colors.active_hex, 1.0)
    base_color = _hex_to_pysubs2_color(tpl.colors.primary_hex, tpl.colors.base_opacity)
    outline_color = _hex_to_pysubs2_color(tpl.colors.outline_hex, 1.0)
    shadow_color = _hex_to_pysubs2_color(tpl.colors.shadow_hex, 0.72)

    subs.styles[karaoke_style_name] = pysubs2.SSAStyle(
        fontname=karaoke_font,
        fontsize=float(karaoke_size),
        primarycolor=active_color,
        secondarycolor=base_color,
        outlinecolor=outline_color,
        backcolor=shadow_color,
        bold=(font_layer.bold != 0),
        italic=(font_layer.italic != 0),
        scalex=100.0,
        scaley=100.0,
        spacing=0.0,  # Invariant 3: \fsp0 so Devanagari shirorekha never fractures
        borderstyle=1,
        outline=float(tpl.style.outline),
        shadow=float(tpl.style.shadow),
        alignment=pysubs2.Alignment.MIDDLE_CENTER,
        marginl=125,
        marginr=305,
        marginv=0,
    )

    subs.styles[pill_style_name] = pysubs2.SSAStyle(
        fontname=karaoke_font,
        fontsize=float(karaoke_size),
        primarycolor=_hex_to_pysubs2_color(tpl.colors.pill_bg_hex or "#171614", tpl.colors.pill_bg_opacity or 0.9),
        secondarycolor=_hex_to_pysubs2_color("#000000", 0.0),
        outlinecolor=_hex_to_pysubs2_color("#000000", 0.0),
        backcolor=_hex_to_pysubs2_color("#000000", 0.0),
        borderstyle=1,
        outline=0.0,
        shadow=0.0,
        alignment=pysubs2.Alignment.TOP_LEFT,
        marginl=0,
        marginr=0,
        marginv=0,
    )
    return karaoke_font, karaoke_size, font_layer


_SIGNATURE_LOOK_CAPS: dict[str, dict[str, Any]] = {
    "aurora_gold_pill": {
        "latin": {"font_name": "Inter", "font_size": 64, "emphasis_font_name": "Playfair Display", "emphasis_font_size": 76, "pill_pad_v": 10},
        "devanagari": {"font_name": "Noto Sans Devanagari", "font_size": 68, "pill_pad_v": 10},
        "colors": {"primary_hex": "#FFF8E7", "active_hex": "#F5C451", "accent_hex": "#D97706", "outline_hex": "#14110B", "pill_bg_hex": "#18120B", "pill_bg_opacity": 0.80},
        "style": {"outline": 2, "shadow": 1, "has_pill_layer": True, "animation": "capsule_slide", "pill_pad_h": 24, "pill_pad_v": 10, "pill_radius_px": 18},
    },
    "layercut_serif_accent": {
        "latin": {"font_name": "Inter", "font_size": 72, "emphasis_font_name": "Playfair Display", "emphasis_font_size": 88},
        "devanagari": {"font_name": "Noto Sans Devanagari", "font_size": 76},
        "colors": {"primary_hex": "#FFFFFF", "active_hex": "#E5E7EB", "accent_hex": "#93C5FD", "outline_hex": "#0B0F17"},
        "style": {"outline": 3, "shadow": 2, "has_pill_layer": False, "animation": "serif_rise"},
    },
    "billboard_thin_outlined": {
        "latin": {"font_name": "Inter", "font_size": 72, "emphasis_font_name": "Anton", "emphasis_font_size": 84},
        "devanagari": {"font_name": "Noto Sans Devanagari", "font_size": 76},
        "colors": {"primary_hex": "#FFFFFF", "active_hex": "#E8FF47", "accent_hex": "#E8FF47", "outline_hex": "#000000"},
        "style": {"outline": 6, "shadow": 2, "has_pill_layer": False, "animation": "pop_in", "animation_ms": 90},
    },
    "wine_peach_gold_karaoke": {
        "latin": {"font_name": "Inter", "font_size": 66, "emphasis_font_name": "Playfair Display", "emphasis_font_size": 80, "pill_pad_v": 10},
        "devanagari": {"font_name": "Noto Sans Devanagari", "font_size": 70, "pill_pad_v": 10},
        "colors": {"primary_hex": "#FFFFFF", "active_hex": "#FDBA74", "accent_hex": "#F5C451", "outline_hex": "#1F080D", "pill_bg_hex": "#4A0E1B", "pill_bg_opacity": 0.72},
        "style": {"outline": 3, "shadow": 2, "has_pill_layer": True, "animation": "serif_rise", "pill_pad_h": 24, "pill_pad_v": 10, "pill_radius_px": 16},
    },
    "eclipse_dark_plate_wipe": {
        "latin": {"font_name": "Inter", "font_size": 64, "emphasis_font_name": "Playfair Display", "emphasis_font_size": 78, "pill_pad_v": 10},
        "devanagari": {"font_name": "Noto Sans Devanagari", "font_size": 68, "pill_pad_v": 10},
        "colors": {"primary_hex": "#FFFFFF", "active_hex": "#60A5FA", "accent_hex": "#2563EB", "outline_hex": "#050814", "pill_bg_hex": "#0B1020", "pill_bg_opacity": 0.84},
        "style": {"outline": 2, "shadow": 1, "has_pill_layer": True, "animation": "capsule_slide", "pill_pad_h": 24, "pill_pad_v": 10, "pill_radius_px": 16},
    },
    "retro_cream_outline": {
        "latin": {"font_name": "Oswald", "font_size": 82, "emphasis_font_name": "Gloock", "emphasis_font_size": 94},
        "devanagari": {"font_name": "Noto Sans Devanagari", "font_size": 88},
        "colors": {"primary_hex": "#FFF8E7", "active_hex": "#FDE047", "accent_hex": "#B91C1C", "outline_hex": "#1A1512"},
        "style": {"outline": 7, "shadow": 3, "has_pill_layer": False, "animation": "pop_in", "animation_ms": 80},
        "case_transform": "upper",
    },
}


def _apply_signature_look_to_template(
    tpl: CaptionTemplateSpec,
    overrides: dict[str, Any],
) -> CaptionTemplateSpec:
    fam = str(overrides.get("look_caption_family") or "").strip().lower()
    spec_ov = _SIGNATURE_LOOK_CAPS.get(fam)
    if not spec_ov:
        return tpl
    data = tpl.model_dump()
    for sec in ("latin", "devanagari", "colors", "style"):
        if isinstance(spec_ov.get(sec), dict):
            data[sec].update(spec_ov[sec])
    if spec_ov.get("case_transform"):
        data["case_transform"] = spec_ov["case_transform"]
    # Explicit accent / Brand Kit overrides always win
    if overrides.get("look_accent_color"):
        acc = str(overrides["look_accent_color"]).strip()
        if acc.startswith("#"):
            data["colors"]["active_hex"] = acc
            data["colors"]["accent_hex"] = acc
    if overrides.get("font_name"):
        data["latin"]["font_name"] = str(overrides["font_name"]).strip()
    if overrides.get("primary_hex"):
        data["colors"]["primary_hex"] = str(overrides["primary_hex"]).strip()
    if overrides.get("active_hex"):
        data["colors"]["active_hex"] = str(overrides["active_hex"]).strip()
    return CaptionTemplateSpec.model_validate(data)


def generate_ass_subtitles(
    manifest: ClipManifest,
    output_path: Path,
    remapped_words: list[CaptionWord] | None = None,
    watermark: bool | None = None,
    fonts_dir: Path | None = None,
    include_depth_hero: bool = True,
    promoted_beats: list[DepthHeroBeat] | None = None,
) -> Path:
    """Compile a Devanagari-safe pysubs2 .ass file supporting all 10 templates, 6 signature looks, \\p1 pill boxes, depth hero & #Ad."""
    raw_words = remapped_words if remapped_words is not None else manifest.captions.words
    words = [
        CaptionWord(
            id=w.id,
            word=normalize_nfc(w.word),
            start=w.start,
            end=w.end,
            emphasis=w.emphasis,
            confidence=w.confidence,
        )
        for w in raw_words
    ]
    is_wm = manifest.watermark if watermark is None else bool(watermark)

    # Resolve template (preserving legacy #FFD700 gold for pure hormozi_yellow without template_id)
    plan = getattr(manifest.captions, "template_plan", None)
    explicit_tid = manifest.captions.template_id
    if explicit_tid == "auto" and plan is not None:
        explicit_tid = plan.body_template_id
    elif explicit_tid == "auto":
        explicit_tid = None

    overrides = dict(manifest.captions.template_overrides or {})
    if not explicit_tid and manifest.captions.preset == "hormozi_yellow" and "colors" not in overrides:
        overrides.setdefault("colors", {})["active_hex"] = "#FFD700"
    template = resolve_template_for_clip(explicit_tid, manifest.captions.preset, overrides)
    template = _apply_signature_look_to_template(template, overrides)
    out_w = int(manifest.output_video.width or 1080)
    out_h = int(manifest.output_video.height or 1920)
    safe = canvas_safe_rect(out_w, out_h)

    banner_text = ""
    if manifest.show_hook_banner and (manifest.on_screen_hook or "").strip():
        banner_text = normalize_nfc(manifest.on_screen_hook.strip())
    elif manifest.hook_title_enabled and (manifest.hook_title or "").strip():
        banner_text = normalize_nfc(manifest.hook_title.strip())

    has_devanagari = any(contains_devanagari(w.word) for w in words) or contains_devanagari(banner_text)
    hook_font = "Noto Sans Devanagari" if has_devanagari else "Montserrat"
    resolved_fonts_dir = fonts_dir or get_settings().assets_fonts_dir

    subs = pysubs2.SSAFile()
    subs.info["ScriptType"] = "v4.00+"
    subs.info["PlayResX"] = str(manifest.output_video.width)
    subs.info["PlayResY"] = str(manifest.output_video.height)
    subs.info["WrapStyle"] = "2"
    subs.info["ScaledBorderAndShadow"] = "yes"

    # Always register default "Karaoke" and "PillBox" styles for backward compatibility
    _register_foreground_template_styles(
        subs,
        karaoke_style_name="Karaoke",
        pill_style_name="PillBox",
        tpl=template,
        has_devanagari=has_devanagari,
    )

    subs.styles["HookBanner"] = pysubs2.SSAStyle(
        fontname=hook_font,
        fontsize=44.0,
        primarycolor=_hex_to_pysubs2_color("#FFFFFF", 1.0),
        secondarycolor=_hex_to_pysubs2_color("#FFFFFF", 1.0),
        outlinecolor=_hex_to_pysubs2_color("#000000", 1.0),
        backcolor=_hex_to_pysubs2_color("#101010", 0.78),
        bold=True,
        spacing=0.0,
        borderstyle=3,
        outline=12.0,
        shadow=0.0,
        alignment=pysubs2.Alignment.TOP_CENTER,
        marginl=125,
        marginr=200,
        marginv=310,
    )

    hero_scale = max(0.5, min(2.0, float(getattr(manifest, "hero_scale", 1.0) or 1.0)))
    if template.style.has_depth_hero and template.depth is not None:
        subs.styles["DepthHero"] = _build_depth_ssa_style(template, overrides, has_devanagari, hero_scale, opacity=0.92)

    def _add_event(layer: int, start_s: float, end_s: float, style: str, text: str) -> None:
        subs.events.append(
            pysubs2.SSAEvent(
                layer=layer,
                start=int(round(max(0.0, start_s) * 1000)),
                end=int(round(max(start_s + 0.02, end_s) * 1000)),
                style=style,
                text=text,
            )
        )

    # Free-tier watermark is applied strictly via single-pass PNG overlay in renderer.py (zero ASS duplicate)
    _ = is_wm

    # Depth Hero Layer (y=320..780 band; or promoted foreground beats when occlusion guard / fallback runs)
    tl_cfg = getattr(manifest, "text_layout", None)
    tl_depth_by_span = {}
    if tl_cfg is not None and tl_cfg.depth_beats:
        for tb in tl_cfg.depth_beats:
            tl_depth_by_span[(int(round(tb.start_sec * 10)), int(round(tb.end_sec * 10)))] = tb

    effective_beats_for_front: list[DepthHeroBeat] = list(promoted_beats or [])
    if not effective_beats_for_front and tl_cfg is not None and tl_cfg.depth_beats:
        effective_beats_for_front = [
            DepthHeroBeat(
                text=" ".join(ln for ln in tb.lines if ln.strip()),
                start_sec=tb.start_sec,
                end_sec=tb.end_sec,
                emphasis=tb.emphasis,
                template_id=tb.template_id,
                variant=tb.variant,
                y_pos=tb.y_px,
                promote_to_front=(tb.promote_to_front or tb.layer == "front"),
            )
            for tb in tl_cfg.depth_beats
            if any(ln.strip() for ln in tb.lines)
        ]
    elif not effective_beats_for_front and manifest.depth_hero_beats:
        effective_beats_for_front = list(manifest.depth_hero_beats)
    elif not effective_beats_for_front and plan is not None and plan.depth_beats:
        effective_beats_for_front = [
            DepthHeroBeat(
                text=b.text,
                start_sec=b.start_sec,
                end_sec=b.end_sec,
                emphasis=b.emphasis,
                template_id=b.template_id,
                variant=b.variant,
            )
            for b in plan.depth_beats
        ]

    is_split_or_non_portrait = _is_split_or_non_portrait(manifest)
    has_opening_depth = False
    opening_depth_end = 0.0
    opening_depth_y = 510
    if effective_beats_for_front and not is_split_or_non_portrait:
        beats_to_render = (
            effective_beats_for_front
            if include_depth_hero
            else [b for b in effective_beats_for_front if b.promote_to_front]
        )
        opening_cand = next((b for b in effective_beats_for_front if b.start_sec < 1.5), None)
        if opening_cand is not None:
            has_opening_depth = True
            opening_depth_end = float(opening_cand.end_sec)
            tl_op = tl_depth_by_span.get((int(round(opening_cand.start_sec * 10)), int(round(opening_cand.end_sec * 10))))
            opening_depth_y = int(tl_op.y_px) if tl_op is not None else int(opening_cand.y_pos or 510)
        for beat in beats_to_render:
            tl_b = tl_depth_by_span.get((int(round(beat.start_sec * 10)), int(round(beat.end_sec * 10))))
            beat_tpl = (
                resolve_template_for_clip(
                    (tl_b.template_id if tl_b else beat.template_id),
                    manifest.captions.preset,
                    overrides,
                )
                if (beat.template_id or (tl_b and tl_b.template_id))
                else template
            )
            eff_var = tl_b.variant if (tl_b and tl_b.variant) else beat.variant
            d_style = "DepthHero"
            if beat.template_id or eff_var or (tl_b and tl_b.template_id) or d_style not in subs.styles:
                d_style = f"DepthHero_{beat_tpl.template_id}_{eff_var or 'default'}"
                if d_style not in subs.styles:
                    subs.styles[d_style] = _build_depth_ssa_style(
                        beat_tpl,
                        overrides,
                        has_devanagari or contains_devanagari(beat.text),
                        hero_scale,
                        opacity=0.92,
                        variant_override=eff_var,
                    )
            b_depth = beat_tpl.depth
            slam = max(60, b_depth.slam_ms) if b_depth is not None else 180
            default_y = ((b_depth.hero_y_min + b_depth.hero_y_max) // 2) if b_depth is not None else 550
            hero_y_offset = int(getattr(manifest, "hero_y_offset", 0) or 0)
            raw_lines = tl_b.lines if (tl_b and tl_b.lines) else [beat.text]
            case_lines = [
                _apply_case_transform(normalize_nfc(ln), beat_tpl.case_transform)
                for ln in raw_lines
                if ln.strip()
            ]
            txt = r"\N".join(_escape_ass_text(ln) for ln in case_lines)
            cx = int(tl_b.x_px) if tl_b is not None else 504
            is_user_b = bool(tl_b is not None and getattr(tl_b, "is_user_overridden", False))
            if is_user_b and tl_b is not None:
                cy = max(160, min(1680, int(tl_b.y_px)))
            elif beat.y_pos is not None:
                cy = max(160, min(1680, int(beat.y_pos) + hero_y_offset))
            elif tl_b is not None:
                cy = max(160, min(1680, int(tl_b.y_px)))
            else:
                cy = max(160, min(1680, default_y + hero_y_offset))
            # Never paste front-promoted giant DepthHero text straight across actor faces
            if not is_user_b and not include_depth_hero and manifest.scene_layout_map and manifest.scene_layout_map.segments:
                b_mid = (float(beat.start_sec) + float(beat.end_sec)) * 0.5
                seg_m = next(
                    (sg for sg in manifest.scene_layout_map.segments if sg.start_sec <= b_mid <= sg.end_sec),
                    None,
                )
                if seg_m and seg_m.zones:
                    fboxes = [z.face_box for z in seg_m.zones if z.face_box and len(z.face_box) >= 4]
                    if fboxes:
                        hits_face = any(
                            (fb[1] - 0.30 * max(60, fb[3] - fb[1]) - 60) <= cy <= (fb[3] + 55)
                            for fb in fboxes
                        )
                        if hits_face:
                            min_crown = min(fb[1] - 0.30 * max(60, fb[3] - fb[1]) for fb in fboxes)
                            above_cy = int(round(min_crown - 85))
                            if above_cy >= 205:
                                cy = above_cy
                            else:
                                continue
            b_scale_pct = int(round(max(0.5, min(2.0, float(tl_b.scale if tl_b is not None else 1.0))) * 100))
            base_fs = int(round(subs.styles[d_style].fontsize)) if d_style in subs.styles else 220
            fit_fs, _, _ = _fit_font_size_to_safe_width(
                case_lines,
                int(round(base_fs * (b_scale_pct / 100.0))),
                font_path=None,
                is_upper=(beat_tpl.case_transform == "upper" and not contains_devanagari("".join(raw_lines))),
                max_width_px=768,
                min_font_size=48,
            )
            fs_tag = f"\\fs{int(round(fit_fs / max(0.5, b_scale_pct / 100.0)))}" if fit_fs < int(round(base_fs * (b_scale_pct / 100.0))) else ""
            b_start_pct = max(50, int(round(b_scale_pct * 0.90)))
            b_rot = f"\\frz{-float(tl_b.rotation_deg):.1f}" if (tl_b is not None and abs(float(tl_b.rotation_deg)) > 0.05) else ""
            fsp = r"\fsp0" if contains_devanagari("".join(raw_lines)) else ""
            _add_event(
                1,
                beat.start_sec,
                beat.end_sec,
                d_style,
                f"{{\\an5{fsp}{fs_tag}{b_rot}\\pos({cx},{cy})\\fscx{b_start_pct}\\fscy{b_start_pct}\\t(0,{slam},\\fscx{b_scale_pct}\\fscy{b_scale_pct})}}{txt}",
            )
    elif include_depth_hero and not is_split_or_non_portrait and template.style.has_depth_hero and template.depth is not None:
        has_opening_depth = True
        slam = max(60, template.depth.slam_ms)
        hero_y_offset = int(getattr(manifest, "hero_y_offset", 0) or 0)
        default_hero_y = max(160, min(1680, ((template.depth.hero_y_min + template.depth.hero_y_max) // 2) + hero_y_offset))
        opening_depth_y = default_hero_y
        headline = _pick_depth_headline(manifest, words)
        if headline:
            hero_text = _apply_case_transform(headline, template.case_transform)
            hero_end = min(3.5, max([s.end for s in manifest.shots], default=3.5))
            opening_depth_end = hero_end
            fsp = r"\fsp0" if contains_devanagari(hero_text) else ""
            base_fs = int(round(subs.styles["DepthHero"].fontsize)) if "DepthHero" in subs.styles else 220
            fit_fs, _, _ = _fit_font_size_to_safe_width(
                [hero_text],
                base_fs,
                font_path=None,
                is_upper=(template.case_transform == "upper" and not contains_devanagari(hero_text)),
                max_width_px=768,
                min_font_size=48,
            )
            fs_tag = f"\\fs{fit_fs}" if fit_fs < base_fs else ""
            _add_event(
                0,
                0.0,
                hero_end,
                "DepthHero",
                f"{{\\an5\\pos(504,{default_hero_y}){fsp}{fs_tag}\\fscx90\\fscy90\\t(0,{slam},\\fscx100\\fscy100)}}{_escape_ass_text(hero_text)}",
            )

    # Persistent Draggable Top Hook Title Bar (when text_layout.hook_bar is present) vs legacy 3.5s HookBanner
    hook_bar = tl_cfg.hook_bar if (tl_cfg is not None and getattr(tl_cfg, "hook_bar", None) is not None) else None
    clip_end = max(
        [s.end for s in manifest.shots]
        + ([words[-1].end] if words else []),
        default=3.5,
    )
    if hook_bar is not None:
        if hook_bar.enabled and (hook_bar.title or hook_bar.kicker).strip():
            hb_title = normalize_nfc((hook_bar.title or "").strip())
            hb_kicker = normalize_nfc((hook_bar.kicker or "").strip())
            hb_has_dev = contains_devanagari(hb_title) or contains_devanagari(hb_kicker)
            hb_font = "Noto Sans Devanagari" if hb_has_dev else (overrides.get("font_name") or "Montserrat")
            st_mode = getattr(hook_bar, "style", "shamani_dark")
            if st_mode == "vermilion_pill":
                fg_hex, bg_hex, kick_hex, bg_alpha = "#FCFBF8", "#E54826", "#FFE600", 0.94
            elif st_mode == "minimal_paper":
                fg_hex, bg_hex, kick_hex, bg_alpha = "#181715", "#FCFBF8", "#E54826", 0.95
            else:
                fg_hex, bg_hex, kick_hex, bg_alpha = "#FFFFFF", "#171614", "#E54826", 0.86

            subs.styles["HookBar"] = pysubs2.SSAStyle(
                fontname=str(hb_font),
                fontsize=36.0 * (1.08 if hb_has_dev else 1.0),
                primarycolor=_hex_to_pysubs2_color(fg_hex, 1.0),
                secondarycolor=_hex_to_pysubs2_color(fg_hex, 1.0),
                outlinecolor=_hex_to_pysubs2_color(bg_hex, bg_alpha),
                backcolor=_hex_to_pysubs2_color(bg_hex, bg_alpha),
                bold=True,
                spacing=0.0,
                borderstyle=3,
                outline=10.0,
                shadow=0.0,
                alignment=pysubs2.Alignment.MIDDLE_CENTER,
                marginl=56,
                marginr=56,
                marginv=28,
            )
            hb_scale = int(round(max(0.5, min(2.0, float(hook_bar.scale or 1.0))) * 100))
            hb_rot = f"\\frz{-float(hook_bar.rotation_deg):.1f}" if abs(float(hook_bar.rotation_deg or 0.0)) > 0.05 else ""
            fsp = r"\fsp0" if hb_has_dev else ""
            kick_abgr = hex_to_ass_abgr(kick_hex, 1.0)
            fg_abgr = hex_to_ass_abgr(fg_hex, 1.0)
            parts: list[str] = []
            if hb_kicker:
                parts.append(f"{{\\fs22\\1c{kick_abgr}}}{_escape_ass_text(hb_kicker.upper())}")
            if hb_title:
                title_sz = 38 if hb_has_dev else 34
                title_sz, _, _ = _fit_font_size_to_safe_width(
                    [hb_title],
                    title_sz,
                    font_path=None,
                    is_upper=False,
                    max_width_px=740,
                    min_font_size=22,
                )
                parts.append(f"{{\\fs{title_sz}\\1c{fg_abgr}}}{_escape_ass_text(hb_title)}")
            hb_text = r"\N".join(parts)
            hb_start = float(getattr(hook_bar, "effective_start_sec", 0.0) or 0.0)
            if (
                not bool(getattr(hook_bar, "is_user_overridden", False))
                and hb_start <= 0.0
                and has_opening_depth
                and abs(int(hook_bar.y_px) - opening_depth_y) < 260
            ):
                hb_start = opening_depth_end
            hb_start = max(0.0, min(hb_start, max(0.0, clip_end - 0.15)))
            hb_end = clip_end if hook_bar.is_user_overridden else min(clip_end, hb_start + 5.0)
            if hb_end > hb_start + 0.05:
                _add_event(
                    2,
                    hb_start,
                    hb_end,
                    "HookBar",
                    f"{{\\an5{fsp}{hb_rot}\\pos({int(hook_bar.x_px)},{int(hook_bar.y_px)})\\fscx{hb_scale}\\fscy{hb_scale}\\fad(0,250)}}{hb_text}",
                )
    elif banner_text:
        banner_end = min(clip_end, 3.5)
        first_layout = manifest.shots[0].layout if manifest.shots else "TRACK"
        banner_y = 820 if first_layout == "SPLIT" else 310
        banner_start = opening_depth_end if (has_opening_depth and abs(banner_y - opening_depth_y) < 260) else 0.0
        banner_end = max(banner_end, min(clip_end, banner_start + 3.0))
        banner_esc = _escape_ass_text(banner_text)
        fsp = r"\fsp0" if contains_devanagari(banner_text) else ""
        if banner_end > banner_start + 0.05:
            _add_event(
                1,
                banner_start,
                banner_end,
                "HookBanner",
                f"{{\\an8{fsp}\\pos(504,{banner_y})\\fad(0,250)}}{banner_esc}",
            )

    # 6px Progress Bar: seam placement on SPLIT, else dynamic top safe hairline strip
    if tl_cfg is not None and getattr(tl_cfg, "progress_bar_enabled", True) and clip_end > 0.2:
        subs.styles["ProgressBar"] = pysubs2.SSAStyle(
            fontname="Arial",
            fontsize=20.0,
            primarycolor=_hex_to_pysubs2_color("#FFFFFF", 0.28),
            secondarycolor=_hex_to_pysubs2_color("#FFFFFF", 0.28),
            outlinecolor=_hex_to_pysubs2_color("#000000", 0.0),
            backcolor=_hex_to_pysubs2_color("#000000", 0.0),
            bold=False,
            spacing=0.0,
            borderstyle=1,
            outline=0.0,
            shadow=0.0,
            alignment=pysubs2.Alignment.TOP_LEFT,
            marginl=0,
            marginr=0,
            marginv=0,
        )
        bar_x = int(safe["left"])
        bar_w = int(safe["max_text_width"])
        bar_h = 5
        shots_all = list(manifest.shots or [])
        tot_shot_dur = sum(max(0.0, float(s.end) - float(s.start)) for s in shots_all)
        split_shot_dur = sum(
            max(0.0, float(s.end) - float(s.start))
            for s in shots_all
            if s.layout == "SPLIT"
        )
        has_split_shot = bool(tot_shot_dur > 0.0 and (split_shot_dur / tot_shot_dur) > 0.5)
        bar_y = int(safe["seam_y"] - 3) if has_split_shot else int(safe["progress_y_default"])
        dur_ms = max(200, int(round(clip_end * 1000)))
        track_abgr = hex_to_ass_abgr("#FFFFFF", 0.25)
        fill_abgr = hex_to_ass_abgr(str(overrides.get("look_accent_color") or "#E54826"), 0.95)
        rect_draw = f"m 0 0 l {bar_w} 0 l {bar_w} {bar_h} l 0 {bar_h}"
        _add_event(
            2,
            0.0,
            clip_end,
            "ProgressBar",
            f"{{\\an7\\pos({bar_x},{bar_y})\\bord0\\shad0\\1c{track_abgr}\\p1}}{rect_draw}{{\\p0}}",
        )
        _add_event(
            3,
            0.0,
            clip_end,
            "ProgressBar",
            f"{{\\an7\\pos({bar_x},{bar_y})\\bord0\\shad0\\1c{fill_abgr}\\fscx1\\fscy100\\t(0,{dur_ms},\\fscx100)\\p1}}{rect_draw}{{\\p0}}",
        )

    # ASCI / FTC #Ad Disclosure Badge (libass + HarfBuzz, inside canvas_safe_rect clear of watermark & HookBar)
    ad_cfg = overrides.get("ad_disclosure")
    if isinstance(ad_cfg, dict) and ad_cfg.get("enabled") and str(ad_cfg.get("text") or "").strip():
        ad_txt = normalize_nfc(str(ad_cfg.get("text") or "#Ad").strip())
        ad_s = max(0.0, float(ad_cfg.get("start_sec", 0.0)))
        ad_e = min(clip_end, max(ad_s + 0.5, float(ad_cfg.get("end_sec", 3.0))))
        ad_font = "Noto Sans Devanagari" if contains_devanagari(ad_txt) else "Inter"
        subs.styles["AdDisclosure"] = pysubs2.SSAStyle(
            fontname=ad_font,
            fontsize=30.0,
            primarycolor=_hex_to_pysubs2_color("#FFFFFF", 0.96),
            secondarycolor=_hex_to_pysubs2_color("#FFFFFF", 0.96),
            outlinecolor=_hex_to_pysubs2_color("#171614", 0.85),
            backcolor=_hex_to_pysubs2_color("#171614", 0.82),
            bold=True,
            spacing=0.0,
            borderstyle=3,
            outline=10.0,
            shadow=0.0,
            alignment=pysubs2.Alignment.TOP_RIGHT,
            marginl=20,
            marginr=20,
            marginv=20,
        )
        ad_x = int(safe["critical_right"] - 24)
        ad_y = int(safe["critical_top"] + 16)
        if overrides.get("brand_logo_path"):
            ad_y = int(safe["critical_top"] + 132)
        fsp_ad = r"\fsp0" if contains_devanagari(ad_txt) else ""
        _add_event(
            4,
            ad_s,
            ad_e,
            "AdDisclosure",
            f"{{\\an9{fsp_ad}\\pos({ad_x},{ad_y})}}{_escape_ass_text(ad_txt)}",
        )

    # Foreground Karaoke / Pill-Box / Motion-Typography Captions
    pull_quote_spans = [
        (float(mc.get("start", 0.0)), float(mc.get("end", 0.0)))
        for mc in (overrides.get("mograph_cues") or [])
        if isinstance(mc, dict)
        and (
            str(mc.get("primitive") or "") == "blurred_pull_quote"
            or str(mc.get("layer") or "") == "interstitial"
        )
    ]
    if manifest.captions.enabled and tl_cfg is not None and tl_cfg.foreground_cues:
        # Canonical interactive text_layout execution path (exact x_px, y_px, scale, rotation_deg, lines \N)
        global_word_idx = 0
        for cue in tl_cfg.foreground_cues:
            c_mid = (float(cue.start_sec) + float(cue.end_sec)) * 0.5
            if any(qs + 0.05 <= c_mid <= qe - 0.05 for qs, qe in pull_quote_spans):
                continue
            cue_ov = dict(overrides)
            if cue.variant:
                cue_ov["variant"] = cue.variant
            seg_tpl = _apply_signature_look_to_template(
                resolve_template_for_clip(cue.template_id, manifest.captions.preset, cue_ov),
                overrides,
            )
            k_style_name = f"Karaoke_{seg_tpl.template_id}_{cue.variant or 'std'}"
            p_style_name = f"PillBox_{seg_tpl.template_id}_{cue.variant or 'std'}"
            if k_style_name not in subs.styles:
                _register_foreground_template_styles(
                    subs,
                    karaoke_style_name=k_style_name,
                    pill_style_name=p_style_name,
                    tpl=seg_tpl,
                    has_devanagari=has_devanagari,
                )
            seg_font_layer = seg_tpl.devanagari if has_devanagari else seg_tpl.latin
            seg_karaoke_font = seg_font_layer.font_name
            seg_karaoke_size = seg_font_layer.font_size
            if has_devanagari:
                seg_karaoke_size = max(seg_karaoke_size, int(round(seg_tpl.latin.font_size * 1.10)))
            seg_font_path = resolved_fonts_dir / seg_font_layer.font_file

            cue_lines = [normalize_nfc(ln.strip()) for ln in (cue.lines or []) if ln.strip()]
            if not cue_lines and cue.words:
                cue_lines = [" ".join(normalize_nfc(w.text) for w in cue.words)]
            if not cue_lines:
                continue

            cue_is_dev = any(contains_devanagari(ln) for ln in cue_lines) or has_devanagari
            scale_mult = max(0.5, min(2.0, float(cue.scale or 1.0)))
            base_scaled_sz = int(round(seg_karaoke_size * scale_mult))
            eff_size = base_scaled_sz
            has_split_now = any(s.layout == "SPLIT" for s in (manifest.shots or [])) or (
                manifest.scene_layout_map is not None
                and any(seg.layout == "SPLIT" for seg in (manifest.scene_layout_map.segments or []))
            )
            if is_split_or_non_portrait and has_split_now:
                eff_size = min(eff_size, 68)
            pad_v = seg_font_layer.pill_pad_v if cue_is_dev else seg_tpl.style.pill_pad_v
            if cue_is_dev:
                pad_v = max(10, min(16, pad_v))
            pad_h = seg_tpl.style.pill_pad_h

            center_x = max(60, min(out_w - 60, int(cue.x_px)))
            cap_y = max(80, min(out_h - 80, int(cue.y_px)))
            text_layer = 1 if seg_tpl.style.has_pill_layer else 0

            transformed_lines = [
                " ".join(_apply_case_transform(tok, seg_tpl.case_transform) for tok in ln.split())
                for ln in cue_lines
            ]
            clamped_eff_size, max_w_px, total_h_px = _fit_font_size_to_safe_width(
                transformed_lines,
                eff_size,
                font_path=seg_font_path,
                is_upper=(seg_tpl.case_transform == "upper" and not cue_is_dev),
                max_width_px=int(safe["max_text_width"]),
            )
            width_clamped = clamped_eff_size < base_scaled_sz

            if seg_tpl.style.has_pill_layer:
                bg_abgr = hex_to_ass_abgr(
                    seg_tpl.colors.pill_bg_hex or "#171614",
                    seg_tpl.colors.pill_bg_opacity or 0.78,
                )
                if seg_tpl.style.animation == "pill_box":
                    palette = seg_tpl.colors.pill_palette_hex or ["#E54826", "#7C3AED", "#2563EB", "#168457"]
                    bg_abgr = hex_to_ass_abgr(palette[global_word_idx % len(palette)], 0.92)
                pill_h_tight = total_h_px * (0.86 if cue_is_dev else 0.92)
                x0 = max(40, int(round(center_x - max_w_px / 2.0 - pad_h)))
                x1 = min(1040, int(round(center_x + max_w_px / 2.0 + pad_h)))
                y0 = int(round(cap_y - pill_h_tight / 2.0 - pad_v))
                y1 = int(round(cap_y + pill_h_tight / 2.0 + pad_v))
                draw_cmd = _ass_rounded_rect_drawing(x0, y0, x1, y1, seg_tpl.style.pill_radius_px or 16)
                _add_event(
                    0,
                    cue.start_sec,
                    cue.end_sec,
                    p_style_name,
                    f"{{\\p1\\an7\\pos(0,0)\\bord0\\shad0\\1c{bg_abgr}}}{draw_cmd}",
                )

            # Distribute karaoke word timestamps across explicit lines
            words_queue = list(cue.words or [])
            w_cursor = 0
            ass_line_strs: list[str] = []
            for tln in transformed_lines:
                tokens = [t for t in tln.split() if t]
                line_tokens: list[str] = []
                for tok in tokens:
                    w_obj = words_queue[w_cursor] if w_cursor < len(words_queue) else None
                    next_w = words_queue[w_cursor + 1] if (w_cursor + 1) < len(words_queue) else None
                    if w_obj is not None:
                        dur_s = max(0.02, (next_w.start_sec if next_w else cue.end_sec) - w_obj.start_sec)
                        cs = max(1, int(round(dur_s * 100)))
                        is_emph = w_obj.emphasis
                    else:
                        cs = max(5, int(round(((cue.end_sec - cue.start_sec) / max(1, len(tokens))) * 100)))
                        is_emph = False
                    esc_tok = _escape_ass_text(tok)
                    scale_pct_word = seg_tpl.style.active_scale_pct
                    if seg_tpl.style.animation == "serif_rise" and is_emph and seg_font_layer.emphasis_font_name:
                        emph_fn = seg_font_layer.emphasis_font_name
                        emph_fs = seg_font_layer.emphasis_font_size or int(round(seg_karaoke_size * 1.45))
                        accent_abgr = hex_to_ass_abgr(seg_tpl.colors.active_hex, 1.0)
                        line_tokens.append(
                            f"{{\\k{cs}\\fn{emph_fn}\\fs{emph_fs}\\1c{accent_abgr}}}{esc_tok}"
                            f"{{\\fn{seg_karaoke_font}\\fs{seg_karaoke_size}\\1c{hex_to_ass_abgr(seg_tpl.colors.active_hex, 1.0)}}}"
                        )
                    elif seg_tpl.style.animation == "weight_shift" and is_emph and seg_font_layer.emphasis_font_name:
                        emph_fn = seg_font_layer.emphasis_font_name
                        emph_fs = seg_font_layer.emphasis_font_size or (seg_karaoke_size + 2)
                        line_tokens.append(
                            f"{{\\k{cs}\\fn{emph_fn}\\fs{emph_fs}\\b1}}{esc_tok}"
                            f"{{\\fn{seg_karaoke_font}\\fs{seg_karaoke_size}\\b0}}"
                        )
                    elif seg_tpl.style.animation != "none" and is_emph and scale_pct_word > 100:
                        line_tokens.append(
                            f"{{\\k{cs}\\fscx{scale_pct_word}\\fscy{scale_pct_word}}}{esc_tok}{{\\fscx100\\fscy100}}"
                        )
                    else:
                        line_tokens.append(f"{{\\k{cs}}}{esc_tok}")
                    w_cursor += 1
                    global_word_idx += 1
                ass_line_strs.append(" ".join(line_tokens))

            scale_pct = int(round(scale_mult * 100))
            prefix_tags = ["\\an5", f"\\pos({center_x},{cap_y})"]
            if width_clamped:
                prefix_tags.append(f"\\fs{int(round(clamped_eff_size / max(0.5, scale_mult)))}")
            if cue_is_dev:
                prefix_tags.append("\\fsp0")
            if abs(float(cue.rotation_deg)) > 0.05:
                prefix_tags.append(f"\\frz{-float(cue.rotation_deg):.1f}")
            if scale_pct != 100:
                prefix_tags.append(f"\\fscx{scale_pct}\\fscy{scale_pct}")
            if seg_tpl.style.blur > 0:
                prefix_tags.append(f"\\blur{seg_tpl.style.blur:g}")
            if seg_tpl.style.animation == "pop_in" and seg_tpl.style.animation_ms > 0 and scale_pct == 100:
                ms = seg_tpl.style.animation_ms
                prefix_tags.append(f"\\fscx92\\fscy92\\t(0,{ms},\\fscx100\\fscy100)")
            elif seg_tpl.style.animation in ("glow_float", "serif_rise") and seg_tpl.style.animation_ms > 0:
                prefix_tags.append(f"\\fad({seg_tpl.style.animation_ms},0)")

            prefix = "{" + "".join(prefix_tags) + "}"
            joined_ass = r"\N".join(ass_line_strs)
            _add_event(text_layer, cue.start_sec, cue.end_sec, k_style_name, f"{prefix}{joined_ass}")

    elif manifest.captions.enabled and words:
        fg_segments = list(plan.foreground_segments) if (plan is not None and plan.foreground_segments) else []
        segment_batches: list[tuple[CaptionTemplateSpec, str, str, list[CaptionWord]]] = []

        if len(fg_segments) > 1:
            # Partition words by foreground segment so no line crosses a template boundary
            seg_word_lists: list[list[CaptionWord]] = [[] for _ in fg_segments]
            for w in words:
                w_mid = (w.start + w.end) / 2.0
                matched_idx = len(fg_segments) - 1
                for idx, seg in enumerate(fg_segments):
                    if seg.start_sec <= w_mid <= seg.end_sec:
                        matched_idx = idx
                        break
                    if w_mid < seg.start_sec:
                        matched_idx = idx
                        break
                seg_word_lists[matched_idx].append(w)

            for seg, seg_words in zip(fg_segments, seg_word_lists):
                if not seg_words:
                    continue
                seg_ov = dict(overrides)
                if seg.variant:
                    seg_ov["variant"] = seg.variant
                seg_tpl = resolve_template_for_clip(seg.template_id, manifest.captions.preset, seg_ov)
                k_name = f"Karaoke_{seg_tpl.template_id}_{seg.variant or 'std'}"
                p_name = f"PillBox_{seg_tpl.template_id}_{seg.variant or 'std'}"
                if k_name not in subs.styles:
                    _register_foreground_template_styles(
                        subs,
                        karaoke_style_name=k_name,
                        pill_style_name=p_name,
                        tpl=seg_tpl,
                        has_devanagari=has_devanagari,
                    )
                segment_batches.append((seg_tpl, k_name, p_name, seg_words))
        else:
            single_tpl = template
            if len(fg_segments) == 1:
                s0 = fg_segments[0]
                s_ov = dict(overrides)
                if s0.variant:
                    s_ov["variant"] = s0.variant
                single_tpl = resolve_template_for_clip(s0.template_id, manifest.captions.preset, s_ov)
                _register_foreground_template_styles(
                    subs,
                    karaoke_style_name="Karaoke",
                    pill_style_name="PillBox",
                    tpl=single_tpl,
                    has_devanagari=has_devanagari,
                )
            segment_batches.append((single_tpl, "Karaoke", "PillBox", words))

        global_word_idx = 0
        for seg_tpl, k_style_name, p_style_name, seg_words in segment_batches:
            seg_font_layer = seg_tpl.devanagari if has_devanagari else seg_tpl.latin
            seg_karaoke_font = seg_font_layer.font_name
            seg_karaoke_size = seg_font_layer.font_size
            if has_devanagari:
                seg_karaoke_size = max(seg_karaoke_size, int(round(seg_tpl.latin.font_size * 1.10)))
            seg_font_path = resolved_fonts_dir / seg_font_layer.font_file

            lines = group_words_into_lines(seg_words, max_words_per_line=seg_tpl.max_words_per_line)
            text_layer = 1 if seg_tpl.style.has_pill_layer else 0

            for line_idx, line in enumerate(lines):
                line_start = line[0].start
                next_line_start = (
                    lines[line_idx + 1][0].start if line_idx + 1 < len(lines) else line[-1].end + 0.15
                )
                line_end = min(
                    max(line[-1].end, line_start + 0.2),
                    max(line[-1].end + 0.15, next_line_start),
                )
                cap_y = _resolve_caption_y_for_time(manifest, (line_start + line_end) / 2.0, template=seg_tpl)

                line_is_dev = any(contains_devanagari(w.word) for w in line)
                pad_v = seg_font_layer.pill_pad_v if line_is_dev else seg_tpl.style.pill_pad_v
                if line_is_dev:
                    pad_v = max(18, pad_v)
                pad_h = seg_tpl.style.pill_pad_h

                rendered_words = [
                    _apply_case_transform(w.word, seg_tpl.case_transform) for w in line
                ]
                line_plain = " ".join(rendered_words)
                target_fs = min(seg_karaoke_size, 68) if (is_split_or_non_portrait and any(s.layout == "SPLIT" for s in (manifest.shots or []))) else seg_karaoke_size
                eff_line_fs, line_w_px, line_h_px = _fit_font_size_to_safe_width(
                    [line_plain],
                    target_fs,
                    font_path=seg_font_path,
                    is_upper=(seg_tpl.case_transform == "upper" and not line_is_dev),
                    max_width_px=768,
                )
                center_x = 450

                # Layer 0: Rounded Pill Boxes (\p1 vector drawings) behind Layer 1 text
                if seg_tpl.style.has_pill_layer:
                    if seg_tpl.style.animation == "capsule_slide":
                        bg_abgr = hex_to_ass_abgr(
                            seg_tpl.colors.pill_bg_hex or "#171614",
                            seg_tpl.colors.pill_bg_opacity or 0.78,
                        )
                        x0 = max(60, int(round(center_x - line_w_px / 2.0 - pad_h)))
                        x1 = min(1020, int(round(center_x + line_w_px / 2.0 + pad_h)))
                        y0 = int(round(cap_y - line_h_px / 2.0 - pad_v))
                        y1 = int(round(cap_y + line_h_px / 2.0 + pad_v))
                        draw_cmd = _ass_rounded_rect_drawing(x0, y0, x1, y1, seg_tpl.style.pill_radius_px or 18)
                        _add_event(
                            0,
                            line_start,
                            line_end,
                            p_style_name,
                            f"{{\\p1\\an7\\pos(0,0)\\bord0\\shad0\\1c{bg_abgr}}}{draw_cmd}",
                        )
                    elif seg_tpl.style.animation == "pill_box":
                        word_widths = [
                            measure_text_box_px(
                                rw,
                                seg_karaoke_size,
                                font_path=seg_font_path,
                                is_upper=(seg_tpl.case_transform == "upper" and not line_is_dev),
                            )[0]
                            for rw in rendered_words
                        ]
                        space_w = seg_karaoke_size * 0.28
                        total_w = sum(word_widths) + space_w * max(0, len(word_widths) - 1)
                        cursor_x = center_x - total_w / 2.0
                        palette = seg_tpl.colors.pill_palette_hex or ["#E54826", "#7C3AED", "#2563EB", "#168457"]
                        for w_idx, w in enumerate(line):
                            next_start = line[w_idx + 1].start if w_idx + 1 < len(line) else line_end
                            ww = word_widths[w_idx]
                            pill_hex = palette[(global_word_idx + w_idx) % len(palette)]
                            pill_abgr = hex_to_ass_abgr(pill_hex, 0.96)
                            x0 = max(60, int(round(cursor_x - pad_h * 0.65)))
                            x1 = min(1020, int(round(cursor_x + ww + pad_h * 0.65)))
                            y0 = int(round(cap_y - line_h_px / 2.0 - pad_v))
                            y1 = int(round(cap_y + line_h_px / 2.0 + pad_v))
                            draw_cmd = _ass_rounded_rect_drawing(
                                x0, y0, x1, y1, seg_tpl.style.pill_radius_px or 14
                            )
                            _add_event(
                                0,
                                w.start,
                                next_start,
                                p_style_name,
                                f"{{\\p1\\an7\\pos(0,0)\\bord0\\shad0\\1c{pill_abgr}}}{draw_cmd}",
                            )
                            cursor_x += ww + space_w

                # Layer 0 (or Layer 1 when pill box is present): Text tokens with word-boundary tags ONLY
                k_tokens: list[str] = []
                for w_idx, w in enumerate(line):
                    next_start = line[w_idx + 1].start if w_idx + 1 < len(line) else line_end
                    dur_sec = max(0.02, next_start - w.start)
                    cs = max(1, int(round(dur_sec * 100)))
                    token_text = rendered_words[w_idx]
                    escaped = _escape_ass_text(token_text)
                    scale_pct = seg_tpl.style.active_scale_pct

                    if seg_tpl.style.animation == "serif_rise" and w.emphasis and seg_font_layer.emphasis_font_name:
                        emph_fn = seg_font_layer.emphasis_font_name
                        emph_fs = seg_font_layer.emphasis_font_size or int(round(seg_karaoke_size * 1.45))
                        accent_abgr = hex_to_ass_abgr(seg_tpl.colors.active_hex, 1.0)
                        k_tokens.append(
                            f"{{\\k{cs}\\fn{emph_fn}\\fs{emph_fs}\\1c{accent_abgr}}}{escaped}"
                            f"{{\\fn{seg_karaoke_font}\\fs{seg_karaoke_size}\\1c{hex_to_ass_abgr(seg_tpl.colors.active_hex, 1.0)}}}"
                        )
                    elif seg_tpl.style.animation == "weight_shift" and w.emphasis and seg_font_layer.emphasis_font_name:
                        emph_fn = seg_font_layer.emphasis_font_name
                        emph_fs = seg_font_layer.emphasis_font_size or (seg_karaoke_size + 2)
                        k_tokens.append(
                            f"{{\\k{cs}\\fn{emph_fn}\\fs{emph_fs}\\b1}}{escaped}"
                            f"{{\\fn{seg_karaoke_font}\\fs{seg_karaoke_size}\\b0}}"
                        )
                    elif seg_tpl.style.animation == "none":
                        k_tokens.append(f"{{\\k{cs}}}{escaped}")
                    elif w.emphasis and scale_pct > 100:
                        k_tokens.append(
                            f"{{\\k{cs}\\fscx{scale_pct}\\fscy{scale_pct}}}{escaped}{{\\fscx100\\fscy100}}"
                        )
                    else:
                        k_tokens.append(f"{{\\k{cs}}}{escaped}")

                global_word_idx += len(line)

                prefix_tags = ["\\an5", f"\\pos({center_x},{cap_y})"]
                if eff_line_fs < seg_karaoke_size:
                    prefix_tags.append(f"\\fs{eff_line_fs}")
                if line_is_dev or has_devanagari:
                    prefix_tags.append("\\fsp0")
                if seg_tpl.style.blur > 0:
                    prefix_tags.append(f"\\blur{seg_tpl.style.blur:g}")
                if seg_tpl.style.animation == "pop_in" and seg_tpl.style.animation_ms > 0:
                    ms = seg_tpl.style.animation_ms
                    prefix_tags.append(f"\\fscx92\\fscy92\\t(0,{ms},\\fscx100\\fscy100)")
                elif seg_tpl.style.animation in ("glow_float", "serif_rise") and seg_tpl.style.animation_ms > 0:
                    prefix_tags.append(f"\\fad({seg_tpl.style.animation_ms},0)")

                prefix = "{" + "".join(prefix_tags) + "}"
                body = " ".join(k_tokens)
                _add_event(text_layer, line_start, line_end, k_style_name, f"{prefix}{body}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ass_str = subs.to_string("ass")
    output_path.write_text(ass_str, encoding="utf-8")
    return output_path
