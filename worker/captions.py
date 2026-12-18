"""Stage 7a: libass (.ass) Karaoke Caption Generator (Hindi/Devanagari + Hinglish + 2026 Safe Zones)."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from backend.config import Settings, get_settings
from worker.manifest import CaptionPreset, CaptionWord, ClipManifest

logger = logging.getLogger(__name__)

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


@dataclass(frozen=True)
class CaptionStylePreset:
    name: str
    font_name: str
    font_size: int
    primary_abgr: str  # Active/spoken karaoke color (&HAABBGGRR)
    secondary_abgr: str  # Upcoming/unspoken karaoke color (&HAABBGGRR)
    outline_abgr: str
    back_abgr: str
    bold: int
    outline: int
    shadow: int
    uppercase: bool


# Note: ASS colors are &HAABBGGRR (Alpha, Blue, Green, Red)
PRESETS: dict[CaptionPreset, CaptionStylePreset] = {
    "hormozi_yellow": CaptionStylePreset(
        name="Hormozi Bold Yellow",
        font_name="Anton",
        font_size=72,
        primary_abgr="&H0000D7FF",  # Gold/Yellow (R=255, G=215, B=0)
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
        primary_abgr="&H00FFFF00",  # Electric Cyan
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
        primary_abgr="&H0026C7FF",  # Warm Amber
        secondary_abgr="&H00FFFFFF",
        outline_abgr="&H00000000",
        back_abgr="&HA0000000",
        bold=-1,
        outline=5,
        shadow=2,
        uppercase=True,
    ),
}


def contains_devanagari(text: str) -> bool:
    return bool(DEVANAGARI_RE.search(text))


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


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def group_words_into_lines(
    words: list[CaptionWord],
    max_words_per_line: int = 3,
    max_line_duration: float = 2.0,
    max_gap_sec: float = 0.55,
) -> list[list[CaptionWord]]:
    """Group word timestamps into punchy 2-4 word display lines (supports Hindi danda ।)."""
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
            and len(merged[-1]) < 4
            and (line[0].end - merged[-1][0].start) <= 2.3
        ):
            merged[-1].append(line[0])
        else:
            merged.append(line)
    return merged


def _resolve_caption_y_for_time(manifest: ClipManifest, t: float) -> int:
    """Resolve safe-zone caption Y coordinate based on active shot layout."""
    for shot in manifest.shots:
        if shot.start <= t <= shot.end:
            if shot.layout == "SPLIT":
                return 960
            return max(288, min(1248, shot.caption_y))
    return 1150


async def transliterate_words_to_hinglish(
    words: list[CaptionWord],
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
) -> list[CaptionWord]:
    """1-to-1 Devanagari-to-Romanized Hinglish transliteration preserving exact word timestamps."""
    if not words or not any(contains_devanagari(w.word) for w in words):
        return words

    settings = settings or get_settings()
    if not settings.openrouter_api_key and transport is None:
        return words

    source_tokens = [w.word for w in words]
    prompt = (
        "Transliterate each Hindi/Devanagari word into natural Romanized Hinglish (Latin script) "
        "in an exact 1-to-1 JSON array of the EXACT same length. Do not translate meaning, do not "
        "merge or split words, keep English words and punctuation unchanged.\n"
        f"Input ({len(source_tokens)} items): {json.dumps(source_tokens, ensure_ascii=False)}\n"
        'Respond strictly as JSON: {"words": ["..."]}'
    )

    url = f"{settings.openrouter_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
    }
    body: dict[str, Any] = {
        "model": settings.openrouter_highlight_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": max(300, len(source_tokens) * 12),
        "response_format": {"type": "json_object"},
        "reasoning": {"effort": "none"},
    }
    client_kwargs: dict[str, Any] = {}
    if transport is not None:
        client_kwargs["transport"] = transport

    try:
        async with httpx.AsyncClient(**client_kwargs) as client:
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
            roman_list = parsed.get("words") or []
            if len(roman_list) != len(words):
                logger.warning(
                    "Hinglish transliteration length mismatch (%d != %d); keeping original words",
                    len(roman_list),
                    len(words),
                )
                return words
            return [
                CaptionWord(
                    id=w.id,
                    word=str(roman_list[i]),
                    start=w.start,
                    end=w.end,
                    emphasis=w.emphasis,
                )
                for i, w in enumerate(words)
            ]
    except Exception as exc:
        logger.warning("Hinglish transliteration skipped (%s)", exc)
        return words


def generate_ass_subtitles(
    manifest: ClipManifest,
    output_path: Path,
    remapped_words: list[CaptionWord] | None = None,
    watermark: bool | None = None,
) -> Path:
    """Generate a libass .ass subtitle file with cumulative {\\k<cs>} timing, hook banner, watermark, and Devanagari font switching."""
    preset = PRESETS.get(manifest.captions.preset, PRESETS["hormozi_yellow"])
    words = remapped_words if remapped_words is not None else manifest.captions.words
    is_wm = manifest.watermark if watermark is None else bool(watermark)

    banner_text = ""
    if manifest.show_hook_banner and (manifest.on_screen_hook or "").strip():
        banner_text = manifest.on_screen_hook.strip()
    elif manifest.hook_title_enabled and (manifest.hook_title or "").strip():
        banner_text = manifest.hook_title.strip()

    has_devanagari = any(contains_devanagari(w.word) for w in words) or contains_devanagari(banner_text)
    karaoke_font = "Noto Sans Devanagari" if has_devanagari else preset.font_name
    hook_font = "Noto Sans Devanagari" if contains_devanagari(banner_text) else "Montserrat"

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {manifest.output_video.width}
PlayResY: {manifest.output_video.height}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Karaoke,{karaoke_font},{preset.font_size},{preset.primary_abgr},{preset.secondary_abgr},{preset.outline_abgr},{preset.back_abgr},{preset.bold},0,0,0,100,100,0,0,1,{preset.outline},{preset.shadow},5,125,305,0,1
Style: HookBanner,{hook_font},44,&H00FFFFFF,&H00FFFFFF,&H00000000,&HC8101010,-1,0,0,0,100,100,0,0,3,12,0,8,125,200,310,1
Style: Watermark,Montserrat,26,&H75FFFFFF,&H75FFFFFF,&H88000000,&H50000000,-1,0,0,0,100,100,0,0,1,2,0,9,30,45,30,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events: list[str] = []

    if is_wm:
        wm_end = max([s.end for s in manifest.shots], default=5.0)
        events.append(
            f"Dialogue: 2,{_format_ass_time(0.0)},{_format_ass_time(wm_end)},"
            f"Watermark,,0,0,0,,{{\\an9\\pos(1035,190)}}Made with Clipu"
        )

    if banner_text:
        clip_end = max([s.end for s in manifest.shots], default=3.5)
        banner_end = min(clip_end, 3.5)
        first_layout = manifest.shots[0].layout if manifest.shots else "TRACK"
        # Position cleanly inside x: 120..888 (centered at x=504)
        # SPLIT uses y=820 cleanly above the y=960 seam; others use y=310 inside top safe zone >=288
        banner_y = 820 if first_layout == "SPLIT" else 310
        banner_esc = _escape_ass_text(banner_text)
        events.append(
            f"Dialogue: 1,{_format_ass_time(0.0)},{_format_ass_time(banner_end)},"
            f"HookBanner,,0,0,0,,{{\\an8\\pos(504,{banner_y})\\fad(0,250)}}{banner_esc}"
        )

    if manifest.captions.enabled and words:
        lines = group_words_into_lines(words)
        for line_idx, line in enumerate(lines):
            line_start = line[0].start
            next_line_start = (
                lines[line_idx + 1][0].start if line_idx + 1 < len(lines) else line[-1].end + 0.15
            )
            line_end = min(max(line[-1].end, line_start + 0.2), max(line[-1].end + 0.15, next_line_start))
            cap_y = _resolve_caption_y_for_time(manifest, (line_start + line_end) / 2.0)

            k_tokens: list[str] = []
            for w_idx, w in enumerate(line):
                next_start = line[w_idx + 1].start if w_idx + 1 < len(line) else line_end
                dur_sec = max(0.02, next_start - w.start)
                cs = max(1, int(round(dur_sec * 100)))
                # Only uppercase Latin text; Devanagari has no case and shouldn't be altered
                token_text = w.word.upper() if (preset.uppercase and not contains_devanagari(w.word)) else w.word
                escaped = _escape_ass_text(token_text)
                if w.emphasis:
                    k_tokens.append(f"{{\\k{cs}\\fscx110\\fscy110}}{escaped}{{\\fscx100\\fscy100}}")
                else:
                    k_tokens.append(f"{{\\k{cs}}}{escaped}")

            body = " ".join(k_tokens)
            events.append(
                f"Dialogue: 0,{_format_ass_time(line_start)},{_format_ass_time(line_end)},"
                f"Karaoke,,0,0,0,,{{\\an5\\pos(450,{cap_y})}}{body}"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")
    return output_path
