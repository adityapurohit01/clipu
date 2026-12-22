"""Stage 3: Dynamic Story/Scene-Complete Highlight Curation, Acoustic Tail, Low-Speech Visual Fallback, & Clip-First Slicing."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import httpx

from backend.config import (
    HARD_MAX_CLIP_DURATION_SEC,
    SAFE_RENDER_CEILING_SEC,
    CaptionScript,
    PacingMode,
    Settings,
    get_settings,
)
from worker.edl_schema import BriefConstraints, TimeRange
from worker.ingest import clean_hashtag_token, clean_source_tags
from worker.look_presets import resolve_look_preset
from worker.manifest import ArcType, BestPlatform, BoundaryAdjustments, DepthHeroBeat, EDLSegment, ViralityAxes
from worker.shots import refine_boundaries_to_scenes
from worker.transcribe import TranscriptResult, TranscriptWord, format_transcript_with_peaks

logger = logging.getLogger(__name__)

WINDOW_SECONDS = 720.0  # 12 minutes
WINDOW_STRIDE = 576.0  # 20% overlap
BUFFER_SEC = 5.0  # ±5.0s safety buffer for visual scene-cut snapping

PACING_BOUNDS: dict[str, tuple[float, float]] = {
    "auto_complete": (20.0, SAFE_RENDER_CEILING_SEC),
    "punchy": (15.0, 60.0),
    "deep_dive": (35.0, SAFE_RENDER_CEILING_SEC),
}
VALID_ARC_TYPES: set[str] = {"joke", "story", "insight", "debate", "scene"}
IG_FORBIDDEN_TAGS: set[str] = {"#shorts", "#youtubeshorts", "#reels", "#instareels"}
YT_FORBIDDEN_TAGS: set[str] = {"#reels", "#instareels"}
DEFAULT_NICHE_POOL: dict[str, list[str]] = {
    "joke": ["#standup", "#comedy", "#funny", "#relatable", "#punchline", "#humor"],
    "story": ["#storytime", "#realtalk", "#storytelling", "#mindblown", "#lifeadvice", "#podcast"],
    "insight": ["#insights", "#podcastclips", "#learnontiktok", "#mindset", "#tips", "#deepdive"],
    "debate": ["#debate", "#unpopularopinion", "#perspective", "#podcastclips", "#discussion", "#facts"],
    "scene": ["#highlights", "#gaming", "#epicmoments", "#gameplay", "#streamer", "#clutch"],
}


@dataclass
class HighlightCandidate:
    clip_id: str
    segments: list[EDLSegment]
    virality_score: int
    virality_reason: str
    virality_axes: ViralityAxes
    hook_title: str
    social_caption: str
    source_start: float
    source_end: float
    yt_shorts_score: int = 80
    ig_reels_score: int = 80
    best_platform: BestPlatform = "both"
    arc_type: ArcType = "insight"
    setup_summary: str = ""
    payoff_summary: str = ""
    on_screen_hook: str = ""
    thumbnail_text: str = ""
    one_line_caption: str = ""
    yt_shorts_title: str = ""
    ig_hashtags: list[str] = field(default_factory=list)
    yt_hashtags: list[str] = field(default_factory=list)
    scraped_tags_used: list[str] = field(default_factory=list)
    credit_line: str = ""
    boundary_adjustments: BoundaryAdjustments | None = None
    depth_hero_beats: list[DepthHeroBeat] = field(default_factory=list)
    clip_words: list[TranscriptWord] = field(default_factory=list)
    genre: str = "podcast"
    climax_ts: float | None = None
    ending_type: str = "takeaway"
    protected_pauses: list[TimeRange] = field(default_factory=list)

    @property
    def duration_sec(self) -> float:
        return max(0.1, round(float(self.source_end) - float(self.source_start), 3))


def _infer_genre_from_arc(arc_type: str, source_category: str = "") -> str:
    cat = (source_category or "").lower()
    if "cartoon" in cat or "animat" in cat or "anime" in cat:
        return "cartoon_animation"
    if "music" in cat or "song" in cat:
        return "music_video"
    if "film" in cat or "movie" in cat or "cinema" in cat or "drama" in cat:
        return "movie_drama_scene"
    if "comed" in cat or arc_type == "joke":
        return "standup_comedy"
    if "gam" in cat:
        return "gaming"
    if "edu" in cat or "tech" in cat or "science" in cat:
        return "educational_explainer"
    if "vlog" in cat:
        return "vlog_story"
    return "podcast_talk"


def _detect_protected_pauses_in_span(
    words: Sequence[TranscriptWord],
    start_sec: float,
    end_sec: float,
    climax_ts: float | None = None,
) -> list[TimeRange]:
    """Identify 0.35s-1.20s comedic/dramatic tension pauses before payoffs or emphasized beats."""
    span_words = [w for w in words if w.end >= start_sec and w.start <= end_sec]
    pauses: list[TimeRange] = []
    for i in range(1, len(span_words)):
        prev_w = span_words[i - 1]
        curr_w = span_words[i]
        gap = curr_w.start - prev_w.end
        if 0.35 <= gap <= 1.20:
            near_climax = climax_ts is not None and abs(curr_w.start - climax_ts) <= 3.5
            prev_end_punct = (prev_w.word or "").strip().endswith((".", "?", "!", "।", "..."))
            if near_climax or prev_end_punct:
                pauses.append(
                    TimeRange(
                        start=round(prev_w.end, 3),
                        end=round(curr_w.start, 3),
                        reason="dramatic_pause" if near_climax else "comedic_beat",
                    )
                )
        if len(pauses) >= 4:
            break
    return pauses


def rebase_hero_beats_to_clip(
    beats: Any,
    clip_start_sec: float,
    clip_duration_sec: float,
    source_slice_offset_sec: float = 0.0,
    fallback_hook: str = "",
    clip_words: Sequence[TranscriptWord] | None = None,
) -> list[DepthHeroBeat]:
    """Normalize hero beats from full-video / heatmap-sliced timestamps into strict clip-relative [0.25, dur-0.25] bounds."""
    dur = max(0.5, float(clip_duration_sec or 1.0))
    min_bound = 0.25
    max_bound = max(min_bound, dur - 0.25)
    effective_offset = max(0.0, float(clip_start_sec) - float(source_slice_offset_sec))

    candidates: list[DepthHeroBeat] = []
    if isinstance(beats, (list, tuple)):
        for item in beats:
            if isinstance(item, DepthHeroBeat):
                raw_text = item.text
                raw_s = float(item.start_sec)
                raw_e = float(item.end_sec)
                emp_raw = item.emphasis
                y_pos = item.y_pos
                promote = item.promote_to_front
            elif isinstance(item, dict):
                raw_text = str(item.get("text") or "")
                try:
                    raw_s = float(item.get("start_sec", 0.0))
                    raw_e = float(item.get("end_sec", raw_s + 2.5))
                except (TypeError, ValueError):
                    continue
                emp_raw = str(item.get("emphasis", "hook")).strip().lower()
                y_pos = item.get("y_pos")
                promote = bool(item.get("promote_to_front", False))
            else:
                continue

            tokens = " ".join(raw_text.split()).strip().split()[:2]
            short_text = " ".join(tokens)
            if not short_text:
                continue

            # Detect absolute timestamps vs already clip-relative timestamps
            is_absolute = False
            if effective_offset > 1.0 and (raw_s >= effective_offset - 1.0 or raw_e > dur + 1.0):
                is_absolute = True

            s = (raw_s - effective_offset) if is_absolute else raw_s
            e = (raw_e - effective_offset) if is_absolute else raw_e

            # Filter out beats completely outside the clip window
            if e <= min_bound or s >= max_bound:
                continue

            s = max(min_bound, s)
            e = min(max_bound, e)
            if e - s < 0.40:
                continue
            if e - s > 4.5:
                e = min(max_bound, s + 4.0)

            emp = emp_raw if emp_raw in ("hook", "punchline", "number") else "hook"
            candidates.append(
                DepthHeroBeat(
                    text=short_text,
                    start_sec=round(s, 3),
                    end_sec=round(e, 3),
                    emphasis=emp,  # type: ignore[arg-type]
                    y_pos=y_pos,
                    promote_to_front=promote,
                )
            )

    candidates.sort(key=lambda b: (b.start_sec, b.end_sec))
    disjoint: list[DepthHeroBeat] = []
    for b in candidates:
        if disjoint and b.start_sec < disjoint[-1].end_sec:
            # Trim start forward cleanly if overlap still leaves >=0.4s, otherwise skip
            trimmed_s = round(disjoint[-1].end_sec + 0.05, 3)
            if b.end_sec - trimmed_s >= 0.40:
                b = DepthHeroBeat(
                    text=b.text,
                    start_sec=trimmed_s,
                    end_sec=b.end_sec,
                    emphasis=b.emphasis,
                    y_pos=b.y_pos,
                    promote_to_front=b.promote_to_front,
                )
            else:
                continue
        disjoint.append(b)
        if len(disjoint) >= 4:
            break

    if disjoint:
        return disjoint

    # Fallback opening beat from on_screen_hook aligned with opening Whisper words
    clean_hook = " ".join(str(fallback_hook or "").split()).strip()
    if not clean_hook and clip_words:
        clean_hook = " ".join(w.word for w in clip_words[:2])
    tokens = [t for t in clean_hook.split() if len(t) > 1][:2] or clean_hook.split()[:2]
    if tokens and dur >= 0.8:
        word_start = float(clip_words[0].start) if clip_words else 0.4
        fb_start = round(max(0.4, min(max(0.4, dur - 0.8), word_start if word_start >= 0.25 else 0.4)), 3)
        fb_end = round(min(max_bound, max(fb_start + 0.45, min(3.0, fb_start + 2.6))), 3)
        if fb_end - fb_start >= 0.40:
            return [
                DepthHeroBeat(
                    text=" ".join(tokens),
                    start_sec=fb_start,
                    end_sec=fb_end,
                    emphasis="hook",
                )
            ]
    return []


def parse_depth_hero_beats(
    raw_beats: Any,
    clip_duration: float,
    fallback_hook: str = "",
    clip_start_sec: float = 0.0,
    source_slice_offset_sec: float = 0.0,
) -> list[DepthHeroBeat]:
    """Validate up to 4 short 1-2 word depth hero beats (~6-14s total) inside [0, clip_duration]."""
    return rebase_hero_beats_to_clip(
        raw_beats,
        clip_start_sec=clip_start_sec,
        clip_duration_sec=clip_duration,
        source_slice_offset_sec=source_slice_offset_sec,
        fallback_hook=fallback_hook,
    )


_SENTENCE_END_CHARS = (".", "?", "!", "।")
_ORPHAN_OPENING_PREFIXES: tuple[str, ...] = (
    "why would",
    "how would",
    "that thing",
    "that's why",
    "thats why",
    "because",
    "us cheez",
    "उस चीज़",
    "उस चीज",
    "iske",
    "uske",
    "isliye",
    "इसलिए",
    "kyunki",
    "क्योंकि",
    "wait a minute",
    "one minute",
    "ek minute",
    "एक minute",
    "एक सेकंड",
    "actually",
    "yes",
    "yeah",
    "nope",
    "haan",
    "हां",
    "हाँ",
    "nahi",
    "नहीं",
    "toh",
    "तो",
)


def _looks_like_orphan_reply_start(words: Sequence[TranscriptWord], start_idx: int) -> bool:
    """Detect conversational replies or anaphoric openers missing their initiating question/setup."""
    if start_idx <= 0 or start_idx >= len(words):
        return False
    head_tokens = [
        re.sub(r"^[^\w\u0900-\u097F]+|[^\w\u0900-\u097F]+$", "", (w.word or "").lower())
        for w in words[start_idx : min(len(words), start_idx + 4)]
    ]
    head_tokens = [t for t in head_tokens if t]
    if not head_tokens:
        return False
    head_phrase = " ".join(head_tokens)
    for pref in _ORPHAN_OPENING_PREFIXES:
        if head_phrase == pref or head_phrase.startswith(pref + " "):
            return True
    first_raw = (words[start_idx].word or "").strip()
    # Lowercase continuation word right after another speaker's line/question
    if first_raw and first_raw[0].islower() and head_tokens[0] not in ("i",):
        return True
    return False


def _snap_to_word_boundaries(
    words: list[TranscriptWord],
    target_start: float,
    target_end: float,
    total_duration: float,
    max_clip_duration: float = SAFE_RENDER_CEILING_SEC,
) -> tuple[float, float]:
    """Snap candidate start/end timestamps to complete-context sentence boundaries without trailing bleed."""
    if not words:
        s = max(0.0, min(target_start, max(0.0, total_duration - 1.0)))
        e = min(total_duration, max(s + 1.0, target_end))
        return round(s, 3), round(e, 3)

    n = len(words)
    start_idx = min(range(n), key=lambda i: abs(words[i].start - target_start))
    end_idx = min(range(n), key=lambda i: abs(words[i].end - target_end))

    def _is_sentence_start(idx: int) -> bool:
        if idx <= 0:
            return True
        prev_txt = (words[idx - 1].word or "").strip()
        if prev_txt.endswith(_SENTENCE_END_CHARS):
            return True
        return (words[idx].start - words[idx - 1].end) >= 0.45

    def _is_sentence_end(idx: int) -> bool:
        txt = (words[idx].word or "").strip()
        if txt.endswith(_SENTENCE_END_CHARS):
            return True
        if idx + 1 < n and (words[idx + 1].start - words[idx].end) >= 0.55:
            return True
        return idx == n - 1

    # 1) Fix mid-sentence or trailing-punctuation-word cold starts (e.g. "much. You are..." -> "You are...")
    if not _is_sentence_start(start_idx):
        fwd_cand = None
        for i in range(start_idx + 1, min(n, start_idx + 7)):
            if words[i].start - words[start_idx].start <= 1.8 and i < end_idx and _is_sentence_start(i):
                fwd_cand = i
                break
        bwd_cand = None
        for i in range(start_idx - 1, max(-1, start_idx - 14), -1):
            if words[start_idx].start - words[i].start <= 3.0 and _is_sentence_start(i):
                bwd_cand = i
                break
        if bwd_cand is not None and (fwd_cand is None or (words[start_idx].start - words[bwd_cand].start) <= 1.6):
            start_idx = bwd_cand
        elif fwd_cand is not None:
            start_idx = fwd_cand
    elif start_idx + 1 <= end_idx:
        w_tok = (words[start_idx].word or "").strip()
        if w_tok.endswith(_SENTENCE_END_CHARS) and start_idx + 1 < end_idx:
            gap_next = words[start_idx + 1].start - words[start_idx].end
            if gap_next >= 0.25 or len(w_tok.rstrip(".?!।")) <= 8:
                start_idx += 1

    # 1b) If opening is an orphan reply/back-reference (missing initiating question/premise), walk back cleanly
    if start_idx > 0 and _looks_like_orphan_reply_start(words, start_idx):
        cur_end_t = words[max(start_idx, end_idx)].end
        for back_sentences in range(2):
            prev_end_limit = max(0.0, words[start_idx].start - 11.0)
            chosen_prev = None
            for i in range(start_idx - 1, -1, -1):
                if words[i].start < prev_end_limit:
                    break
                if (words[end_idx].end - words[i].start) > max_clip_duration:
                    break
                if _is_sentence_start(i) and (words[start_idx].start - words[i].start) >= 1.2:
                    chosen_prev = i
                    break
            if chosen_prev is None or (cur_end_t - words[chosen_prev].start) > max_clip_duration:
                break
            start_idx = chosen_prev
            if not _looks_like_orphan_reply_start(words, start_idx):
                break

    # 2) Fix mid-sentence or orphan trailing-word endings (e.g. "...YouTube. अभी" -> "...YouTube.")
    if end_idx > start_idx:
        end_tok = (words[end_idx].word or "").strip()
        if not end_tok.endswith(_SENTENCE_END_CHARS):
            bwd_end = None
            for i in range(end_idx - 1, max(start_idx, end_idx - 6), -1):
                if words[end_idx].end - words[i].end <= 2.2 and (words[i].word or "").strip().endswith(_SENTENCE_END_CHARS):
                    bwd_end = i
                    break
            if bwd_end is not None and (words[end_idx].end - words[bwd_end].end) <= 1.6:
                end_idx = bwd_end
            elif not _is_sentence_end(end_idx):
                fwd_end = None
                for i in range(end_idx + 1, min(n, end_idx + 16)):
                    if words[i].end - words[end_idx].end <= 4.0 and _is_sentence_end(i):
                        fwd_end = i
                        break
                if fwd_end is not None:
                    end_idx = fwd_end

    if end_idx < start_idx:
        end_idx = start_idx

    s = max(0.0, words[start_idx].start)
    e = min(total_duration if total_duration > 0 else words[end_idx].end, words[end_idx].end)
    if e <= s + 2.0:
        e = min(total_duration if total_duration > 0 else s + 12.0, s + 12.0)
    return round(s, 3), round(e, 3)


def apply_pre_roll_and_reaction_tail(
    start_sec: float,
    end_sec: float,
    words: Sequence[TranscriptWord],
    energy_100ms: Sequence[float],
    ambient_silence_floor: float,
    total_duration: float,
    pre_roll_sec: float = 0.20,
    max_clip_duration: float = SAFE_RENDER_CEILING_SEC,
) -> tuple[float, float, float, float]:
    """Add 150-250ms clean pre-roll and extend end up to +4.0s for reaction tails, strictly <= max_clip_duration."""
    max_dur = min(SAFE_RENDER_CEILING_SEC, max(1.0, float(max_clip_duration)))
    # Pre-roll (clamped not to cross previous spoken word or push span past max_dur)
    prev_words = [w for w in words if w.end <= start_sec - 0.02]
    prev_end = prev_words[-1].end if prev_words else 0.0
    adj_start = max(0.0, prev_end + 0.03 if prev_words else 0.0, start_sec - pre_roll_sec)
    adj_start = min(start_sec, adj_start)
    if (end_sec - adj_start) > max_dur:
        adj_start = max(start_sec - pre_roll_sec, end_sec - max_dur)
        adj_start = min(start_sec, max(0.0, adj_start))
    actual_pre_roll = round(max(0.0, start_sec - adj_start), 3)

    # Reaction tail via 100ms RMS curve up to +4.0s (40 bins), clamped to max_dur ceiling
    headroom = max(0.0, max_dur - (end_sec - adj_start))
    next_words = [w for w in words if w.start >= end_sec + 0.12]
    next_speech_limit = (next_words[0].start - 0.10) if next_words else total_duration
    max_tail_end = min(total_duration, end_sec + 4.0, end_sec + headroom, max(end_sec, next_speech_limit))

    adj_end = min(end_sec, adj_start + max_dur)
    if energy_100ms and max_tail_end > adj_end + 0.15:
        start_bin = max(0, int(round(end_sec * 10)))
        max_bin = min(len(energy_100ms), int(round(max_tail_end * 10)))
        quiet_streak = 0
        last_active_bin = start_bin
        has_reaction = False

        for b in range(start_bin, max_bin):
            if energy_100ms[b] > ambient_silence_floor:
                has_reaction = True
                quiet_streak = 0
                last_active_bin = b + 1
            else:
                quiet_streak += 1
                # Stop once energy drops for >=300ms (3 consecutive 100ms bins)
                if quiet_streak >= 3:
                    break

        if has_reaction and last_active_bin > start_bin:
            # Add 300ms clean tail after reaction energy drops
            adj_end = min(max_tail_end, adj_start + max_dur, (last_active_bin / 10.0) + 0.30)

    actual_tail = round(max(0.0, adj_end - end_sec), 3)
    return round(adj_start, 3), round(adj_end, 3), actual_pre_roll, actual_tail


def clamp_segments_to_duration_ceiling(
    segments: Sequence[EDLSegment],
    words: Sequence[TranscriptWord],
    max_duration_sec: float = SAFE_RENDER_CEILING_SEC,
    min_duration_sec: float = 10.0,
) -> list[EDLSegment] | None:
    """Ensure cumulative EDL segment duration <= max_duration_sec (<=179.5s).

    If exceeded, trims the final segment backward to the last completed sentence
    boundary fitting within the ceiling; returns None if no clean boundary exists.
    """
    if not segments:
        return None
    ceiling = min(SAFE_RENDER_CEILING_SEC, max(1.0, float(max_duration_sec)))
    total = sum(s.source_end - s.source_start for s in segments)
    if total <= ceiling:
        return list(segments)

    over = total - ceiling
    last = segments[-1]
    target_last_end = last.source_end - over
    prefix_dur = total - (last.source_end - last.source_start)
    min_last_dur = max(2.0, min_duration_sec - prefix_dur)

    if target_last_end < last.source_start + min_last_dur:
        return None

    sentence_ends = [
        w
        for w in words
        if w.start >= last.source_start
        and w.end <= target_last_end
        and w.end >= last.source_start + min_last_dur
        and w.word.strip().endswith((".", "?", "!", "।"))
    ]
    if not sentence_ends:
        return None

    chosen_end = round(sentence_ends[-1].end, 3)
    trimmed_last = EDLSegment(source_start=last.source_start, source_end=chosen_end, role=last.role)
    return [*segments[:-1], trimmed_last]


def _trim_text_chars(text: str, max_chars: int) -> str:
    clean = " ".join((text or "").split()).strip()
    if len(clean) <= max_chars:
        return clean
    clipped = clean[:max_chars].rsplit(" ", 1)[0].strip()
    return clipped if clipped else clean[:max_chars].strip()


def _clamp_thumbnail_words(text: str, fallback: str) -> str:
    src = " ".join((text or fallback or "Must Watch").split()).strip()
    words = src.split()[:4]
    if len(words) < 2 and fallback:
        words = " ".join(fallback.split()).split()[:3]
    joined = " ".join(words)
    while len(joined) > 24 and len(words) > 1:
        words.pop()
        joined = " ".join(words)
    return joined[:24].strip()


def build_platform_metadata(
    item: dict[str, Any],
    arc_type: ArcType,
    hook_title: str,
    source_channel_name: str = "",
    source_category: str = "",
    scraped_description_hashtags: Sequence[str] | None = None,
    scraped_video_tags: Sequence[str] | None = None,
    clip_index: int = 0,
) -> dict[str, Any]:
    """Build normalized captions, 3-5 rotated IG/YT hashtags, hook text, and thumbnail text."""
    raw_desc_tags = clean_source_tags(scraped_description_hashtags or [])
    raw_vid_tags = clean_source_tags(scraped_video_tags or [])
    scraped_pool: list[str] = []
    for t in [*raw_desc_tags, *raw_vid_tags]:
        if t not in scraped_pool:
            scraped_pool.append(t)
    scraped_set = set(scraped_pool)

    # Rotate scraped pool cleanly across clips so consecutive clips do not repeat identical blocks
    if len(scraped_pool) > 1 and clip_index > 0:
        shift = clip_index % len(scraped_pool)
        rotated_scraped = scraped_pool[shift:] + scraped_pool[:shift]
    else:
        rotated_scraped = list(scraped_pool)

    llm_ig = [t for t in clean_source_tags(item.get("ig_hashtags") or []) if t not in IG_FORBIDDEN_TAGS]
    llm_yt = [t for t in clean_source_tags(item.get("yt_hashtags") or []) if t not in YT_FORBIDDEN_TAGS]

    niche_defaults = DEFAULT_NICHE_POOL.get(arc_type, DEFAULT_NICHE_POOL["insight"])
    rotated_niche = (
        niche_defaults[clip_index % len(niche_defaults) :] + niche_defaults[: clip_index % len(niche_defaults)]
    )
    extra_topic_tags: list[str] = []
    for raw_kw in [source_channel_name, source_category, *(hook_title.split()[:3])]:
        tok = clean_hashtag_token(str(raw_kw))
        if tok and tok not in extra_topic_tags:
            extra_topic_tags.append(tok)

    # IG hashtags: strictly 3-5 tags, scraped first, NEVER #shorts or #youtubeshorts
    ig_tags: list[str] = []
    for t in [*rotated_scraped, *llm_ig, *extra_topic_tags, *rotated_niche]:
        if t in IG_FORBIDDEN_TAGS or t in ig_tags:
            continue
        ig_tags.append(t)
        if len(ig_tags) >= 5:
            break

    # YT hashtags: #Shorts + 2-4 highest-relevance tags (strictly 3-5 total), NEVER #reels/#instareels
    yt_tags: list[str] = ["#Shorts"]
    for t in [*rotated_scraped, *llm_yt, *extra_topic_tags, *rotated_niche]:
        if t in YT_FORBIDDEN_TAGS or t.lower() == "#shorts" or t in yt_tags:
            continue
        yt_tags.append(t)
        if len(yt_tags) >= 5:
            break

    scraped_used = [t for t in [*ig_tags, *yt_tags] if t in scraped_set]
    # Deduplicate preserving order
    scraped_used = list(dict.fromkeys(scraped_used))

    on_screen_hook = _trim_text_chars(str(item.get("on_screen_hook") or hook_title or "Wait for this"), 55)
    yt_shorts_title = _trim_text_chars(str(item.get("yt_shorts_title") or hook_title or "Must Watch Moment"), 85)

    raw_thumb = str(item.get("thumbnail_text") or "").strip()
    if not raw_thumb or raw_thumb.lower() == yt_shorts_title.lower():
        raw_thumb = str(item.get("setup_summary") or hook_title or "Wait For It")
    thumbnail_text = _clamp_thumbnail_words(raw_thumb, hook_title)

    raw_one_line = str(item.get("one_line_caption") or item.get("social_caption") or hook_title).replace("\n", " ")
    one_line_caption = _trim_text_chars(raw_one_line, 110)

    channel_clean = " ".join((source_channel_name or "").split()).strip()
    credit_line = f"Credit: {channel_clean}" if channel_clean else ""

    return {
        "on_screen_hook": on_screen_hook,
        "thumbnail_text": thumbnail_text,
        "one_line_caption": one_line_caption,
        "yt_shorts_title": yt_shorts_title,
        "ig_hashtags": ig_tags[:5],
        "yt_hashtags": yt_tags[:5],
        "scraped_tags_used": scraped_used,
        "credit_line": credit_line,
    }


def normalize_disjoint_segments(
    raw_segments: Sequence[EDLSegment],
    fallback_start: float,
    fallback_end: float,
    enable_hook_reordering: bool,
) -> list[EDLSegment]:
    """Guarantee zero overlapping/duplicate source segments and <=5.0s reordered_hook cap."""
    if not enable_hook_reordering or len(raw_segments) <= 1:
        return [EDLSegment(source_start=fallback_start, source_end=fallback_end, role="body")]

    hook_segs = [s for s in raw_segments if s.role == "reordered_hook"]
    body_segs = [s for s in raw_segments if s.role != "reordered_hook"]

    if not hook_segs:
        # Sort and merge/keep strictly disjoint chronological body segments
        ordered = sorted(raw_segments, key=lambda s: s.source_start)
        disjoint: list[EDLSegment] = []
        for seg in ordered:
            if not disjoint:
                disjoint.append(seg)
            elif seg.source_start >= disjoint[-1].source_end:
                disjoint.append(seg)
            elif seg.source_end > disjoint[-1].source_end:
                disjoint.append(
                    EDLSegment(source_start=disjoint[-1].source_end, source_end=seg.source_end, role=seg.role)
                )
        return disjoint or [EDLSegment(source_start=fallback_start, source_end=fallback_end, role="body")]

    # Hard cap reordered_hook to <=5.0s
    raw_hook = hook_segs[0]
    h_start = raw_hook.source_start
    h_end = min(raw_hook.source_end, h_start + 5.0)
    if h_end <= h_start + 0.4:
        return [EDLSegment(source_start=fallback_start, source_end=fallback_end, role="body")]
    hook = EDLSegment(source_start=round(h_start, 3), source_end=round(h_end, 3), role="reordered_hook")

    # Ensure body segments are strictly disjoint from hook (split/carve out hook range if overlapping)
    b_src = sorted(body_segs, key=lambda s: s.source_start) or [
        EDLSegment(source_start=fallback_start, source_end=fallback_end, role="body")
    ]
    clean_bodies: list[EDLSegment] = []
    for b in b_src:
        bs, be = b.source_start, b.source_end
        if be <= h_start or bs >= h_end:
            clean_bodies.append(EDLSegment(source_start=bs, source_end=be, role="body"))
        else:
            if h_start - bs >= 1.0:
                clean_bodies.append(EDLSegment(source_start=bs, source_end=h_start, role="body"))
            if be - h_end >= 1.0:
                clean_bodies.append(EDLSegment(source_start=h_end, source_end=be, role="body"))

    # Deduplicate overlapping body intervals among themselves
    final_bodies: list[EDLSegment] = []
    for b in sorted(clean_bodies, key=lambda s: s.source_start):
        if not final_bodies:
            final_bodies.append(b)
        elif b.source_start >= final_bodies[-1].source_end:
            final_bodies.append(b)
        elif b.source_end > final_bodies[-1].source_end + 0.5:
            final_bodies.append(
                EDLSegment(source_start=final_bodies[-1].source_end, source_end=b.source_end, role="body")
            )

    if not final_bodies:
        return [EDLSegment(source_start=fallback_start, source_end=fallback_end, role="body")]
    return [hook, *final_bodies]


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    else:
        brace_start = text.find("{")
        brace_end = text.rfind("}")
        if brace_start != -1 and brace_end != -1:
            text = text[brace_start : brace_end + 1]
    return json.loads(text)


async def _call_openrouter_chat_json(
    messages: list[dict[str, Any]],
    model: str,
    settings: Settings,
    fallback_model: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
    reasoning_effort: str = "low",
    max_tokens: int = 2200,
) -> dict[str, Any]:
    url = f"{settings.openrouter_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
    }

    models_to_try = [model]
    if fallback_model and fallback_model != model:
        models_to_try.append(fallback_model)

    client_kwargs: dict[str, Any] = {}
    if transport is not None:
        client_kwargs["transport"] = transport

    last_err: Exception | None = None
    async with httpx.AsyncClient(**client_kwargs) as client:
        for candidate_model in models_to_try:
            body: dict[str, Any] = {
                "model": candidate_model,
                "messages": messages,
                "temperature": 0.2,
                "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
                "reasoning": {"effort": reasoning_effort},
            }
            try:
                resp = await client.post(url, headers=headers, json=body, timeout=60.0)
                resp.raise_for_status()
                data = resp.json()
                usage = data.get("usage")
                if cost_accumulator is not None and isinstance(usage, dict) and usage.get("cost") is not None:
                    try:
                        cost_accumulator.append(float(usage["cost"]))
                    except (TypeError, ValueError):
                        pass
                content = data["choices"][0]["message"].get("content")
                if not content:
                    reasoning_fallback = data["choices"][0]["message"].get("reasoning")
                    if reasoning_fallback and "{" in reasoning_fallback:
                        content = reasoning_fallback
                    else:
                        raise ValueError(
                            f"Empty message.content (finish_reason={data['choices'][0].get('finish_reason')})"
                        )
                return _extract_json_payload(content)
            except Exception as exc:
                logger.warning("LLM call failed on %s: %s", candidate_model, exc)
                last_err = exc
    raise RuntimeError(f"OpenRouter LLM failed across models: {last_err}") from last_err


def _compute_acoustic_axis(
    energy_timeline: list[float],
    start_sec: float,
    end_sec: float,
) -> int:
    if not energy_timeline:
        return 75
    i0 = max(0, int(start_sec))
    i1 = min(len(energy_timeline), max(i0 + 1, int(end_sec) + 1))
    seg = energy_timeline[i0:i1]
    if not seg:
        return 75
    global_max = max(max(energy_timeline), 1e-4)
    ratio = (max(seg) * 0.6 + (sum(seg) / len(seg)) * 0.4) / global_max
    return int(max(30, min(100, round(ratio * 100))))


def _deduplicate_candidates(
    candidates: list[HighlightCandidate],
    iou_threshold: float = 0.45,
) -> list[HighlightCandidate]:
    ordered = sorted(candidates, key=lambda c: c.virality_score, reverse=True)
    kept: list[HighlightCandidate] = []
    for cand in ordered:
        duplicate = False
        for existing in kept:
            inter = max(
                0.0,
                min(cand.source_end, existing.source_end) - max(cand.source_start, existing.source_start),
            )
            union = max(cand.source_end, existing.source_end) - min(
                cand.source_start, existing.source_start
            )
            if union > 0 and (inter / union) >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


def _extract_contact_sheet_frames(
    source_video: Path,
    total_duration: float,
    num_frames: int = 12,
    tile_width: int = 384,
) -> bytes | None:
    """Build a single low-res contact sheet JPEG via fast FFmpeg keyframe seeking."""
    dur = max(1.0, float(total_duration))
    tiles: list[Any] = []
    tmp_dir = source_video.parent / "_contact_tiles"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        for idx in range(num_frames):
            ts = (idx + 0.5) / num_frames * dur
            tile_path = tmp_dir / f"tile_{idx:02d}.jpg"
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{ts:.2f}",
                    "-i",
                    str(source_video),
                    "-frames:v",
                    "1",
                    "-vf",
                    f"scale={tile_width}:-2",
                    str(tile_path),
                ],
                capture_output=True,
                timeout=20,
            )
            if proc.returncode != 0 or not tile_path.exists():
                continue
            frame = cv2.imread(str(tile_path))
            if frame is None:
                continue
            cv2.rectangle(frame, (4, 4), (110, 30), (0, 0, 0), -1)
            cv2.putText(
                frame,
                f"{ts:.1f}s",
                (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )
            tiles.append(frame)
    finally:
        for p in tmp_dir.glob("*.jpg"):
            p.unlink(missing_ok=True)
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    if not tiles:
        return None

    # Normalize heights in case of rounding
    target_h = tiles[0].shape[0]
    tiles = [
        t if t.shape[0] == target_h else cv2.resize(t, (tile_width, target_h))
        for t in tiles
    ]
    cols = 4
    rows_imgs = []
    for r_idx in range(0, len(tiles), cols):
        row = tiles[r_idx : r_idx + cols]
        while len(row) < cols:
            row.append(row[-1] * 0)
        rows_imgs.append(cv2.hconcat(row))
    sheet = cv2.vconcat(rows_imgs)
    ok_enc, buf = cv2.imencode(".jpg", sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes() if ok_enc else None


async def _curate_low_speech_visual(
    source_video: Path,
    total_duration: float,
    target_clips: int,
    energy_timeline: list[float],
    settings: Settings,
    vlm_transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
    max_duration_sec: float = SAFE_RENDER_CEILING_SEC,
    source_channel_name: str = "",
    source_category: str = "",
    scraped_description_hashtags: Sequence[str] | None = None,
    scraped_video_tags: Sequence[str] | None = None,
    source_slice_offset_sec: float = 0.0,
) -> list[HighlightCandidate]:
    """Low-speech (<40 wpm) visual fallback using qwen/qwen3.8-flash on a contact sheet."""
    sheet_bytes = await asyncio.to_thread(_extract_contact_sheet_frames, source_video, total_duration)
    if not sheet_bytes:
        return []

    effective_max = min(SAFE_RENDER_CEILING_SEC, max(10.0, float(max_duration_sec)))
    b64 = base64.b64encode(sheet_bytes).decode("ascii")
    prompt = (
        f"This contact sheet shows timestamped frames across a {total_duration:.1f}s low-dialogue video. "
        f"Identify up to {target_clips} complete visual scene arcs (10-{min(174.0, effective_max):.0f}s each, NEVER exceed 179.5s) "
        "with strong action, visual payoff, or climax. Respond strictly as JSON:\n"
        '{"candidates": [{"source_start": float, "source_end": float, "arc_type": "scene", '
        '"setup_summary": str, "payoff_summary": str, "hook_title": str, '
        '"on_screen_hook": str, "thumbnail_text": str, "one_line_caption": str, "yt_shorts_title": str, '
        '"ig_hashtags": [str], "yt_hashtags": [str], "social_caption": str, '
        '"virality_reason": str, "yt_shorts_score": int, "ig_reels_score": int, '
        '"best_platform": "youtube_shorts|instagram_reels|both"}]}'
    )
    payload = await _call_openrouter_chat_json(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
        model=settings.openrouter_layout_vlm_model,
        fallback_model=settings.openrouter_layout_vlm_fallback_model,
        settings=settings,
        transport=vlm_transport,
        cost_accumulator=cost_accumulator,
        reasoning_effort="none",
        max_tokens=900,
    )

    out: list[HighlightCandidate] = []
    for idx, item in enumerate(payload.get("candidates", [])[:target_clips], start=1):
        s0 = max(0.0, float(item.get("source_start", 0.0)))
        e0 = min(
            total_duration,
            s0 + effective_max,
            max(s0 + 10.0, float(item.get("source_end", min(total_duration, s0 + 25.0)))),
        )
        yt_s = max(0, min(100, int(item.get("yt_shorts_score", 80))))
        ig_s = max(0, min(100, int(item.get("ig_reels_score", 80))))
        bp = str(item.get("best_platform", "both"))
        if bp not in ("youtube_shorts", "instagram_reels", "both"):
            bp = "both"
        hook_title = str(item.get("hook_title", f"Scene #{idx}"))[:80]
        pmeta = build_platform_metadata(
            item=item,
            arc_type="scene",
            hook_title=hook_title,
            source_channel_name=source_channel_name,
            source_category=source_category,
            scraped_description_hashtags=scraped_description_hashtags,
            scraped_video_tags=scraped_video_tags,
            clip_index=idx - 1,
        )
        out.append(
            HighlightCandidate(
                clip_id=f"clp_{idx:02d}",
                segments=[EDLSegment(source_start=round(s0, 3), source_end=round(e0, 3), role="body")],
                virality_score=round((yt_s + ig_s) / 2.0),
                yt_shorts_score=yt_s,
                ig_reels_score=ig_s,
                best_platform=bp,  # type: ignore[arg-type]
                virality_reason=str(item.get("virality_reason", "Visual highlight detected from contact sheet.")),
                virality_axes=ViralityAxes(
                    acoustic_energy=_compute_acoustic_axis(energy_timeline, s0, e0)
                ),
                arc_type="scene",
                setup_summary=str(item.get("setup_summary", "")),
                payoff_summary=str(item.get("payoff_summary", "")),
                hook_title=hook_title,
                social_caption=str(item.get("social_caption") or pmeta["one_line_caption"]),
                on_screen_hook=pmeta["on_screen_hook"],
                thumbnail_text=pmeta["thumbnail_text"],
                one_line_caption=pmeta["one_line_caption"],
                yt_shorts_title=pmeta["yt_shorts_title"],
                ig_hashtags=pmeta["ig_hashtags"],
                yt_hashtags=pmeta["yt_hashtags"],
                scraped_tags_used=pmeta["scraped_tags_used"],
                credit_line=pmeta["credit_line"],
                source_start=round(s0, 3),
                source_end=round(e0, 3),
            )
        )
    return out


def _fallback_short_video_candidates(
    transcript: TranscriptResult,
    total_duration: float,
    target_clips: int,
    max_duration_sec: float = SAFE_RENDER_CEILING_SEC,
    source_channel_name: str = "",
    source_category: str = "",
    scraped_description_hashtags: Sequence[str] | None = None,
    scraped_video_tags: Sequence[str] | None = None,
    source_slice_offset_sec: float = 0.0,
) -> list[HighlightCandidate]:
    """Fallback when a video has minimal/no speech (e.g. silent synthetic clip)."""
    effective_max = min(SAFE_RENDER_CEILING_SEC, max(10.0, float(max_duration_sec)))
    dur = max(1.0, total_duration or transcript.duration or 10.0)
    clip_len = min(dur, 45.0, effective_max)
    s, e = _snap_to_word_boundaries(transcript.words, 0.0, clip_len, dur)
    e = min(e, s + effective_max)
    if dur <= 65.0 or not transcript.words:
        pmeta = build_platform_metadata(
            item={},
            arc_type="scene",
            hook_title="Key Highlight",
            source_channel_name=source_channel_name,
            source_category=source_category,
            scraped_description_hashtags=scraped_description_hashtags,
            scraped_video_tags=scraped_video_tags,
            clip_index=0,
        )
        return [
            HighlightCandidate(
                clip_id="clp_01",
                segments=[EDLSegment(source_start=s, source_end=e, role="body")],
                virality_score=80,
                yt_shorts_score=80,
                ig_reels_score=78,
                best_platform="both",
                virality_reason="Complete scene selected for short-form framing and captioning.",
                virality_axes=ViralityAxes(
                    acoustic_energy=_compute_acoustic_axis(transcript.energy_timeline, s, e),
                ),
                arc_type="scene",
                setup_summary="Opening scene",
                payoff_summary="Closing payoff",
                hook_title="Key Highlight",
                social_caption=pmeta["one_line_caption"],
                on_screen_hook=pmeta["on_screen_hook"],
                thumbnail_text=pmeta["thumbnail_text"],
                one_line_caption=pmeta["one_line_caption"],
                yt_shorts_title=pmeta["yt_shorts_title"],
                ig_hashtags=pmeta["ig_hashtags"],
                yt_hashtags=pmeta["yt_hashtags"],
                scraped_tags_used=pmeta["scraped_tags_used"],
                credit_line=pmeta["credit_line"],
                source_start=s,
                source_end=e,
            )
        ]

    step = dur / max(1, min(target_clips, int(dur // 25) or 1))
    out: list[HighlightCandidate] = []
    idx = 0
    cursor = 0.0
    while cursor < dur - 5.0 and len(out) < target_clips:
        idx += 1
        cs, ce = _snap_to_word_boundaries(
            transcript.words, cursor, min(dur, cursor + min(45.0, step, effective_max)), dur
        )
        ce = min(ce, cs + effective_max)
        hook_t = f"Highlight #{idx}"
        pmeta = build_platform_metadata(
            item={},
            arc_type="scene",
            hook_title=hook_t,
            source_channel_name=source_channel_name,
            source_category=source_category,
            scraped_description_hashtags=scraped_description_hashtags,
            scraped_video_tags=scraped_video_tags,
            clip_index=idx - 1,
        )
        out.append(
            HighlightCandidate(
                clip_id=f"clp_{idx:02d}",
                segments=[EDLSegment(source_start=cs, source_end=ce, role="body")],
                virality_score=max(65, 85 - idx * 2),
                yt_shorts_score=max(65, 85 - idx * 2),
                ig_reels_score=max(65, 83 - idx * 2),
                best_platform="both",
                virality_reason="Segment selected based on continuous topical window.",
                virality_axes=ViralityAxes(
                    acoustic_energy=_compute_acoustic_axis(transcript.energy_timeline, cs, ce),
                ),
                arc_type="scene",
                setup_summary="Scene start",
                payoff_summary="Scene end",
                hook_title=hook_t,
                social_caption=pmeta["one_line_caption"],
                on_screen_hook=pmeta["on_screen_hook"],
                thumbnail_text=pmeta["thumbnail_text"],
                one_line_caption=pmeta["one_line_caption"],
                yt_shorts_title=pmeta["yt_shorts_title"],
                ig_hashtags=pmeta["ig_hashtags"],
                yt_hashtags=pmeta["yt_hashtags"],
                scraped_tags_used=pmeta["scraped_tags_used"],
                credit_line=pmeta["credit_line"],
                source_start=cs,
                source_end=ce,
                depth_hero_beats=rebase_hero_beats_to_clip(
                    None,
                    clip_start_sec=cs,
                    clip_duration_sec=max(1.0, ce - cs),
                    fallback_hook=pmeta["on_screen_hook"] or hook_t,
                ),
            )
        )
        cursor += step
    return out


async def curate_highlights(
    transcript: TranscriptResult,
    total_duration: float,
    target_clips: int = 6,
    settings: Settings | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    vlm_transport: httpx.AsyncBaseTransport | None = None,
    pacing_mode: PacingMode = "auto_complete",
    enable_hook_reordering: bool = False,
    heatmap_peaks: list[int] | None = None,
    source_video: Path | None = None,
    cost_accumulator: list[float] | None = None,
    max_duration_sec: float = HARD_MAX_CLIP_DURATION_SEC,
    caption_script: CaptionScript = "original",
    source_channel_name: str = "",
    source_category: str = "",
    scraped_description_hashtags: Sequence[str] | None = None,
    scraped_video_tags: Sequence[str] | None = None,
    source_slice_offset_sec: float = 0.0,
    custom_prompt: str | None = None,
    brief_constraints: BriefConstraints | None = None,
    look_preset: str | None = None,
    full_clip: bool = False,
    compute_mode: str = "local_amd",
) -> list[HighlightCandidate]:
    """Stage 3: Dynamic story/scene-complete highlight curation + platform scoring + reaction tail."""
    settings = settings or get_settings()
    dur = max(1.0, total_duration or transcript.duration)
    effective_max = min(SAFE_RENDER_CEILING_SEC, max(9.0, float(max_duration_sec)))
    if brief_constraints is not None:
        if brief_constraints.copyright_music_risk:
            effective_max = min(effective_max, 59.0)
        if brief_constraints.max_duration_sec is not None:
            effective_max = min(effective_max, float(brief_constraints.max_duration_sec))
    cleaned_desc_tags = clean_source_tags(scraped_description_hashtags or [])
    cleaned_vid_tags = clean_source_tags(scraped_video_tags or [])
    prompt_query = (custom_prompt or "").strip()[:300]

    # Low-speech (<40 words/min) visual contact-sheet fallback
    words_per_min = len(transcript.words) / max(0.05, dur / 60.0)
    if words_per_min < 40.0 and source_video is not None and source_video.exists():
        if settings.openrouter_api_key or vlm_transport is not None:
            try:
                visual_cands = await _curate_low_speech_visual(
                    source_video=source_video,
                    total_duration=dur,
                    target_clips=target_clips,
                    energy_timeline=transcript.energy_timeline,
                    settings=settings,
                    vlm_transport=vlm_transport,
                    cost_accumulator=cost_accumulator,
                    max_duration_sec=effective_max,
                    source_channel_name=source_channel_name,
                    source_category=source_category,
                    scraped_description_hashtags=cleaned_desc_tags,
                    scraped_video_tags=cleaned_vid_tags,
                )
                if visual_cands:
                    return visual_cands
            except Exception as exc:
                logger.warning("Low-speech visual contact-sheet fallback failed (%s)", exc)

    if not transcript.words:
        return _fallback_short_video_candidates(
            transcript,
            dur,
            target_clips,
            max_duration_sec=effective_max,
            source_channel_name=source_channel_name,
            source_category=source_category,
            scraped_description_hashtags=cleaned_desc_tags,
            scraped_video_tags=cleaned_vid_tags,
        )

    if not settings.openrouter_api_key and llm_transport is None:
        raise RuntimeError(
            "OPENROUTER_API_KEY is missing in .env; cannot run OpenRouter highlight curation."
        )

    min_sec, mode_max_sec = PACING_BOUNDS.get(pacing_mode, PACING_BOUNDS["auto_complete"])
    max_sec = min(mode_max_sec, effective_max)
    min_sec = min(min_sec, max_sec * 0.75)
    if dur < min_sec * 1.35:
        min_sec = max(2.0, dur * 0.5)
    prompt_max = min(174.0, max_sec)

    windows: list[tuple[float, float]] = []
    if dur <= WINDOW_SECONDS:
        windows.append((0.0, dur))
    else:
        cursor = 0.0
        while cursor < dur:
            w_end = min(dur, cursor + WINDOW_SECONDS)
            windows.append((cursor, w_end))
            if w_end >= dur:
                break
            cursor += WINDOW_STRIDE

    hook_instruction = (
        "Optionally provide ONE <=5.0s reordered_hook segment (punchline moved to t=0) followed by a DISJOINT body segment.\n"
        if enable_hook_reordering
        else "Do NOT reorder segments; output ONE contiguous chronological 'body' segment per candidate.\n"
    )
    script_note = (
        "Write on_screen_hook and thumbnail_text in Romanized Hinglish (Latin letters)."
        if caption_script == "hinglish"
        else "Match the clip's spoken language for on_screen_hook and thumbnail_text."
    )
    source_ctx = (
        f"Source channel: '{source_channel_name or 'Unknown'}', Category: '{source_category or 'General'}'. "
        f"Cleaned description hashtags: {json.dumps(cleaned_desc_tags[:12], ensure_ascii=False)}. "
        f"Cleaned video tags: {json.dumps(cleaned_vid_tags[:12], ensure_ascii=False)}.\n"
    )
    prompt_instruction = (
        f"\nUSER PROMPT SEARCH TARGET (HIGHEST PRIORITY): Find and extract complete-arc clips directly matching "
        f"this English/Hinglish request: \"{prompt_query}\". Prefer exact topic/quote matches over generic highlights. "
        "Set prompt_matched=true if the clip matches the user's request, or prompt_matched=false if returning general fallback highlights.\n"
        if prompt_query
        else ""
    )
    brief_notes: list[str] = []
    if brief_constraints is not None:
        if brief_constraints.target_angles:
            brief_notes.append(f"TARGET ANGLES (prioritize): {', '.join(brief_constraints.target_angles)}")
        if brief_constraints.forbidden_topics:
            brief_notes.append(f"FORBIDDEN TOPICS (never select): {', '.join(brief_constraints.forbidden_topics)}")
        if brief_constraints.copyright_music_risk:
            brief_notes.append("COPYRIGHT MUSIC RISK: strictly keep clips <= 59s.")
    brief_instruction = ("\n" + "\n".join(brief_notes) + "\n") if brief_notes else ""
    system_prompt = (
        "You are an elite viral YouTube Shorts & Instagram Reels editor. Given a timestamped transcript with "
        "[STARTs-ENDs | MM:SS] timestamps, [MM:SS - AUDIO_PEAK], and [MM:SS - YT_MOST_REPLAYED_PEAK] markers, "
        f"extract complete, ultra-engaging atomic story/joke/insight/debate/scene units ({min_sec:.0f}-{prompt_max:.0f}s; "
        "tight high-retention pacing is king: 22-65s clips with fast payoff beat slow 100s+ rambling unless a multi-beat story earns the length; "
        f"completeness ALWAYS overrides duration—NEVER cut mid-sentence or before the punchline/laugh lands, and ALWAYS stay <= {prompt_max:.0f}s and <= 179.5s).\n"
        "RULES:\n"
        "1. Set is_complete_arc=true ONLY if the clip has full standalone context (ALWAYS include the initiating question, premise, or prompt right before the answer—NEVER start cold on a pronoun reply like 'why would I give tips for that?' / 'एक minute, उस चीज़...' without the fan/host question!) AND completes the full setup->escalation->punchline/reaction arc.\n"
        "2. End AFTER the final punchline sentence completes AND allow room for immediate panel/crowd reaction without cutting mid-clause or trailing into an unrelated sentence.\n"
        "3. source_start MUST match the exact STARTs of the first sentence and source_end MUST match the exact ENDs of the final closing sentence (in total SECONDS, NOT MM.SS!).\n"
        "4. Score BOTH platforms 0-100: yt_shorts_score (instant 2s hook, replayability) and "
        "ig_reels_score (comedy/shock/relatability, DM shareability), plus best_platform.\n"
        f"5. Generate ready-to-post metadata ({script_note}):\n"
        "   - on_screen_hook (<=55 chars, max 8-10 words, punchy 3.5s opening banner)\n"
        "   - thumbnail_text (<=24 chars, strictly 2-4 punchy cover words, distinct from yt_shorts_title)\n"
        "   - one_line_caption (<=110 chars, 1 crisp line with 1-2 keywords + arc-tailored share/comment CTA)\n"
        "   - yt_shorts_title (<=85 chars, front-loaded keyword + curiosity hook)\n"
        "   - ig_hashtags (3-5 tags max prioritizing scraped source tags, NEVER #shorts or #youtubeshorts)\n"
        "   - yt_hashtags (3-5 tags max: #Shorts + 2-4 relevant/scraped tags, NEVER #reels or #instareels)\n"
        "   - depth_hero_beats (optional, up to 4 beats totaling ~6-14s per 60s clip: opening hook + 2-3 punchline/number beats; "
        "each text MUST be strictly 1-2 short impactful words matching clip script, clip-relative start_sec/end_sec)\n"
        + hook_instruction
        + source_ctx
        + prompt_instruction
        + brief_instruction
        + "Respond strictly as JSON:\n"
        '{"candidates": [{"source_start": float, "source_end": float, "is_complete_arc": bool, '
        '"arc_type": "joke|story|insight|debate|scene", '
        '"genre": "podcast_talk|educational_explainer|standup_comedy|movie_drama_scene|cartoon_animation|music_video|gaming|vlog_story", '
        '"climax_ts": float, "ending_type": "punchline|takeaway|cliffhanger|reaction", '
        '"protected_pauses": [{"start": float, "end": float, "reason": str}], '
        '"setup_summary": str, "payoff_summary": str, '
        '"segments": [{"source_start": float, "source_end": float, "role": "reordered_hook|body"}], '
        '"hook_title": str, "on_screen_hook": str, "thumbnail_text": str, '
        '"one_line_caption": str, "yt_shorts_title": str, "ig_hashtags": [str], "yt_hashtags": [str], '
        '"social_caption": str, "virality_reason": str, '
        '"yt_shorts_score": int, "ig_reels_score": int, '
        '"best_platform": "youtube_shorts|instagram_reels|both", '
        '"depth_hero_beats": [{"text": str, "start_sec": float, "end_sec": float, "emphasis": "hook|punchline|number"}], '
        '"axes": {"hook_strength": int, "standalone_coherence": int, "emotional_escalation": int, '
        '"information_density_or_payoff": int, "acoustic_energy": int}}]}'
    )

    raw_candidates: list[HighlightCandidate] = []
    for w_idx, (w_start, w_end) in enumerate(windows):
        formatted = format_transcript_with_peaks(
            transcript.words,
            transcript.peak_seconds,
            window_start=w_start,
            window_end=w_end,
            heatmap_peaks=heatmap_peaks,
        )
        if not formatted.strip():
            continue
        user_prompt = (
            f"Pacing mode: {pacing_mode} ({min_sec:.0f}-{prompt_max:.0f}s, hard cap 179.5s). "
            + (f"USER SEARCH QUERY: {prompt_query}. " if prompt_query else "")
            + f"Window {w_idx + 1}/{len(windows)} ({w_start:.1f}s to {w_end:.1f}s of {dur:.1f}s). "
            f"Return up to {max(3, target_clips)} complete-arc clips.\n\nTRANSCRIPT:\n{formatted}"
        )
        payload = await _call_openrouter_chat_json(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model=settings.openrouter_highlight_model,
            fallback_model=settings.openrouter_highlight_fallback_model,
            settings=settings,
            transport=llm_transport,
            cost_accumulator=cost_accumulator,
            reasoning_effort="none",
            max_tokens=3600,
        )

        for cand_idx, item in enumerate(payload.get("candidates", [])):
            # Strictly reject incomplete arcs
            if item.get("is_complete_arc") is False:
                continue

            raw_start = float(item.get("source_start", w_start))
            raw_end = float(item.get("source_end", min(dur, raw_start + 35.0)))

            # Reject candidates truncated right at a multi-window boundary
            if len(windows) > 1 and w_idx < len(windows) - 1 and abs(raw_end - w_end) < 1.5:
                continue

            s_word, e_word = _snap_to_word_boundaries(
                transcript.words,
                raw_start,
                raw_end,
                dur,
                max_clip_duration=effective_max,
            )
            span = e_word - s_word
            item_arc = str(item.get("arc_type", "")).lower()
            has_arc_summaries = bool(
                str(item.get("setup_summary") or "").strip() and str(item.get("payoff_summary") or "").strip()
            )
            min_span_floor = 12.0 if (item_arc == "joke" and has_arc_summaries) else max(10.0, min_sec * 0.7)
            if span < min_span_floor:
                continue

            # Build initial segment list and clamp cumulative segment duration <= effective_max (<=179.5s)
            parsed_segs: list[EDLSegment] = []
            if enable_hook_reordering:
                for seg in item.get("segments") or []:
                    ss, se = _snap_to_word_boundaries(
                        transcript.words,
                        float(seg.get("source_start", s_word)),
                        float(seg.get("source_end", e_word)),
                        dur,
                    )
                    role = seg.get("role", "body")
                    if role not in ("reordered_hook", "body", "outro"):
                        role = "body"
                    if role == "reordered_hook":
                        se = min(se, ss + 5.0)
                    if se > ss + 0.5:
                        parsed_segs.append(EDLSegment(source_start=ss, source_end=se, role=role))

            initial_segs = normalize_disjoint_segments(
                raw_segments=parsed_segs,
                fallback_start=s_word,
                fallback_end=e_word,
                enable_hook_reordering=enable_hook_reordering,
            )
            clamped_segs = clamp_segments_to_duration_ceiling(
                initial_segs,
                words=transcript.words,
                max_duration_sec=effective_max,
                min_duration_sec=min(8.0, min_sec),
            )
            if clamped_segs is None:
                continue

            # Acoustic reaction-tail + pre-roll on the final segment, clamped strictly <= effective_max
            other_dur = sum(s.source_end - s.source_start for s in clamped_segs[:-1])
            last_seg = clamped_segs[-1]
            remaining_ceiling = max(2.0, effective_max - other_dur)
            s_tail, e_tail, pre_roll_sec, tail_sec = apply_pre_roll_and_reaction_tail(
                start_sec=last_seg.source_start,
                end_sec=last_seg.source_end,
                words=transcript.words,
                energy_100ms=transcript.energy_100ms,
                ambient_silence_floor=transcript.ambient_silence_floor,
                total_duration=dur,
                max_clip_duration=remaining_ceiling,
            )
            if len(clamped_segs) == 1:
                edl_segments = [EDLSegment(source_start=s_tail, source_end=e_tail, role=last_seg.role)]
            else:
                edl_segments = normalize_disjoint_segments(
                    raw_segments=[
                        *clamped_segs[:-1],
                        EDLSegment(source_start=s_tail, source_end=e_tail, role=last_seg.role),
                    ],
                    fallback_start=s_tail,
                    fallback_end=e_tail,
                    enable_hook_reordering=enable_hook_reordering,
                )
                edl_segments = clamp_segments_to_duration_ceiling(
                    edl_segments,
                    words=transcript.words,
                    max_duration_sec=effective_max,
                    min_duration_sec=max(8.0, min_sec),
                ) or clamped_segs

            span_final = sum(s.source_end - s.source_start for s in edl_segments)
            if span_final < min_sec and span_final < 8.0:
                continue

            arc_type_raw = str(item.get("arc_type", "insight")).lower()
            arc_type: ArcType = arc_type_raw if arc_type_raw in VALID_ARC_TYPES else "insight"  # type: ignore[assignment]

            axes_raw = item.get("axes") or {}
            acoustic = int(
                axes_raw.get(
                    "acoustic_energy",
                    _compute_acoustic_axis(transcript.energy_timeline, s_tail, e_tail),
                )
            )
            axes = ViralityAxes(
                hook_strength=max(0, min(100, int(axes_raw.get("hook_strength", 80)))),
                standalone_coherence=max(0, min(100, int(axes_raw.get("standalone_coherence", 80)))),
                emotional_escalation=max(0, min(100, int(axes_raw.get("emotional_escalation", 78)))),
                information_density_or_payoff=max(
                    0, min(100, int(axes_raw.get("information_density_or_payoff", 80)))
                ),
                acoustic_energy=max(0, min(100, acoustic)),
            )
            composite = round(
                axes.hook_strength * 0.28
                + axes.standalone_coherence * 0.22
                + axes.emotional_escalation * 0.18
                + axes.information_density_or_payoff * 0.20
                + axes.acoustic_energy * 0.12
            )
            yt_score = max(0, min(100, int(item.get("yt_shorts_score", composite))))
            ig_score = max(0, min(100, int(item.get("ig_reels_score", composite))))
            bp_raw = str(item.get("best_platform", "both"))
            best_platform: BestPlatform = (
                bp_raw if bp_raw in ("youtube_shorts", "instagram_reels", "both") else "both"  # type: ignore[assignment]
            )
            hook_title = str(item.get("hook_title", "Key Moment"))[:80]
            pmeta = build_platform_metadata(
                item=item,
                arc_type=arc_type,
                hook_title=hook_title,
                source_channel_name=source_channel_name,
                source_category=source_category,
                scraped_description_hashtags=cleaned_desc_tags,
                scraped_video_tags=cleaned_vid_tags,
                clip_index=len(raw_candidates) + cand_idx,
            )

            clip_dur_est = sum(seg.source_end - seg.source_start for seg in edl_segments)
            hero_beats = parse_depth_hero_beats(
                item.get("depth_hero_beats"),
                clip_duration=clip_dur_est,
                fallback_hook=pmeta["on_screen_hook"] or hook_title,
                clip_start_sec=edl_segments[0].source_start,
                source_slice_offset_sec=source_slice_offset_sec,
            )

            raw_genre = str(item.get("genre") or "").strip().lower()
            valid_genres = {
                "comedy", "podcast", "educational", "debate", "gaming", "vlog", "explainer", "music",
                "podcast_talk", "educational_explainer", "standup_comedy", "movie_drama_scene",
                "cartoon_animation", "music_video", "vlog_story",
            }
            genre_val = raw_genre if raw_genre in valid_genres else _infer_genre_from_arc(arc_type, source_category)
            raw_end_type = str(item.get("ending_type") or "").strip().lower()
            ending_type_val = raw_end_type if raw_end_type in {"punchline", "takeaway", "cliffhanger", "reaction"} else (
                "punchline" if arc_type == "joke" else "takeaway"
            )
            raw_climax = item.get("climax_ts")
            try:
                climax_val = float(raw_climax) if raw_climax is not None else round(s_tail + (e_tail - s_tail) * 0.78, 3)
            except (TypeError, ValueError):
                climax_val = round(s_tail + (e_tail - s_tail) * 0.78, 3)
            if not (s_tail <= climax_val <= e_tail):
                climax_val = round(s_tail + (e_tail - s_tail) * 0.78, 3)

            prot_pauses: list[TimeRange] = []
            for rp in (item.get("protected_pauses") or []):
                if not isinstance(rp, dict):
                    continue
                try:
                    ps = float(rp.get("start", 0.0))
                    pe = float(rp.get("end", 0.0))
                    if s_tail <= ps < pe <= e_tail and 0.35 <= (pe - ps) <= 1.25:
                        prot_pauses.append(TimeRange(start=round(ps, 3), end=round(pe, 3), reason=str(rp.get("reason") or "comedic_beat")))
                except (TypeError, ValueError):
                    continue
            if not prot_pauses:
                prot_pauses = _detect_protected_pauses_in_span(transcript.words, s_tail, e_tail, climax_ts=climax_val)

            cand_virality_reason = str(item.get("virality_reason", ""))
            if prompt_query and item.get("prompt_matched") is False:
                cand_virality_reason = (
                    f"[Notice: No exact match for '{prompt_query}'; strongest related moment shown] "
                    + cand_virality_reason
                ).strip()
            if brief_constraints is not None and brief_constraints.forbidden_topics:
                span_txt = " ".join(w.word for w in transcript.words if s_tail <= w.start <= e_tail).lower()
                if any(ft.lower() in span_txt for ft in brief_constraints.forbidden_topics if ft.strip()):
                    continue

            raw_candidates.append(
                HighlightCandidate(
                    clip_id="",
                    segments=edl_segments,
                    virality_score=max(0, min(100, round(composite * 0.5 + (yt_score + ig_score) * 0.25))),
                    yt_shorts_score=yt_score,
                    ig_reels_score=ig_score,
                    best_platform=best_platform,
                    virality_reason=cand_virality_reason,
                    virality_axes=axes,
                    arc_type=arc_type,
                    setup_summary=str(item.get("setup_summary", "")),
                    payoff_summary=str(item.get("payoff_summary", "")),
                    hook_title=hook_title,
                    social_caption=str(item.get("social_caption") or pmeta["one_line_caption"]),
                    on_screen_hook=pmeta["on_screen_hook"],
                    thumbnail_text=pmeta["thumbnail_text"],
                    one_line_caption=pmeta["one_line_caption"],
                    yt_shorts_title=pmeta["yt_shorts_title"],
                    ig_hashtags=pmeta["ig_hashtags"],
                    yt_hashtags=pmeta["yt_hashtags"],
                    scraped_tags_used=pmeta["scraped_tags_used"],
                    credit_line=pmeta["credit_line"],
                    source_start=edl_segments[0].source_start,
                    source_end=edl_segments[-1].source_end,
                    depth_hero_beats=hero_beats,
                    genre=genre_val,
                    climax_ts=climax_val,
                    ending_type=ending_type_val,
                    protected_pauses=prot_pauses,
                    boundary_adjustments=BoundaryAdjustments(
                        original_start=s_word,
                        original_end=e_word,
                        pre_roll_sec=pre_roll_sec,
                        reaction_tail_sec=tail_sec,
                        final_start=edl_segments[0].source_start,
                        final_end=edl_segments[-1].source_end,
                    ),
                )
            )

    deduped = _deduplicate_candidates(raw_candidates)
    if not deduped:
        return _fallback_short_video_candidates(
            transcript,
            dur,
            target_clips,
            max_duration_sec=effective_max,
            source_channel_name=source_channel_name,
            source_category=source_category,
            scraped_description_hashtags=cleaned_desc_tags,
            scraped_video_tags=cleaned_vid_tags,
        )

    if len(deduped) > target_clips:
        try:
            rerank_items = [
                {
                    "idx": idx,
                    "start": c.source_start,
                    "end": c.source_end,
                    "arc_type": c.arc_type,
                    "score": c.virality_score,
                    "yt_shorts_score": c.yt_shorts_score,
                    "ig_reels_score": c.ig_reels_score,
                    "hook_title": c.hook_title,
                }
                for idx, c in enumerate(deduped[:25])
            ]
            rerank_resp = await _call_openrouter_chat_json(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            f"Select and order the top {target_clips} most diverse, complete-arc clips. "
                            'Return strictly JSON: {"ordered_indices": [int, ...]}'
                        ),
                    },
                    {"role": "user", "content": json.dumps(rerank_items)},
                ],
                model=settings.openrouter_highlight_model,
                fallback_model=settings.openrouter_highlight_fallback_model,
                settings=settings,
                transport=llm_transport,
                cost_accumulator=cost_accumulator,
                reasoning_effort="none",
                max_tokens=400,
            )
            chosen = [
                deduped[i]
                for i in rerank_resp.get("ordered_indices", [])
                if isinstance(i, int) and 0 <= i < len(deduped)
            ]
            if chosen:
                deduped = chosen
        except Exception as exc:
            logger.warning("Global rerank skipped due to error: %s", exc)

    winners = deduped[:target_clips]
    for idx, cand in enumerate(winners, start=1):
        cand.clip_id = f"clp_{idx:02d}"
        # Re-rotate tags cleanly across final winners so consecutive clips never match identically
        rotated_meta = build_platform_metadata(
            item={
                "on_screen_hook": cand.on_screen_hook,
                "thumbnail_text": cand.thumbnail_text,
                "one_line_caption": cand.one_line_caption,
                "yt_shorts_title": cand.yt_shorts_title,
                "ig_hashtags": cand.ig_hashtags,
                "yt_hashtags": cand.yt_hashtags,
                "setup_summary": cand.setup_summary,
                "social_caption": cand.social_caption,
            },
            arc_type=cand.arc_type,
            hook_title=cand.hook_title,
            source_channel_name=source_channel_name,
            source_category=source_category,
            scraped_description_hashtags=cleaned_desc_tags,
            scraped_video_tags=cleaned_vid_tags,
            clip_index=idx - 1,
        )
        cand.ig_hashtags = rotated_meta["ig_hashtags"]
        cand.yt_hashtags = rotated_meta["yt_hashtags"]
        cand.scraped_tags_used = rotated_meta["scraped_tags_used"]
    return winners


def _fmt_chapter_ts(sec: float) -> str:
    s = max(0, int(round(sec)))
    h = s // 3600
    m = (s % 3600) // 60
    rem = s % 60
    if h > 0:
        return f"{h}:{m:02d}:{rem:02d}"
    return f"{m:02d}:{rem:02d}"


def _build_fallback_episode_pack(
    transcript: TranscriptResult,
    total_duration: float,
    source_title: str = "",
) -> dict[str, Any]:
    dur = max(10.0, float(total_duration or transcript.duration or 120.0))
    n_chapters = min(6, max(3, int(dur // 180) + 2))
    step = dur / n_chapters
    chapters = []
    for idx in range(n_chapters):
        t0 = idx * step
        snippet_words = [
            w.word
            for w in transcript.words
            if t0 <= w.start <= t0 + 25.0
        ][:7]
        title = (" ".join(snippet_words).strip() or f"Part {idx + 1}")[:60]
        chapters.append({"timestamp": _fmt_chapter_ts(t0), "title": title})
    if chapters:
        chapters[0]["timestamp"] = "00:00"
    summary_text = " ".join(w.word for w in transcript.words[:45]).strip()
    title_eff = source_title or "Full Episode Highlights"
    return {
        "youtube_chapters": chapters,
        "show_notes": summary_text or f"Complete discussion and key moments from {title_eff}.",
        "key_takeaways": [
            c["title"] for c in chapters[:4] if c.get("title")
        ] or [title_eff],
        "linkedin_post": f"{title_eff}\n\nKey moments broken down in this session:\n"
        + "\n".join(f"- {c['timestamp']} {c['title']}" for c in chapters[:3]),
        "x_thread": [
            f"1/ Breakdown from {title_eff}:",
            *[f"{i + 2}/ {c['title']} ({c['timestamp']})" for i, c in enumerate(chapters[:3])],
        ],
    }


async def generate_episode_pack(
    *,
    transcript: TranscriptResult,
    total_duration: float,
    source_title: str = "",
    source_channel_name: str = "",
    custom_prompt: str | None = None,
    settings: Settings | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
) -> dict[str, Any]:
    """Run 1 lightweight source-level DeepSeek JSON call for YouTube chapters, show notes, LinkedIn, and X thread."""
    settings = settings or get_settings()
    fallback = _build_fallback_episode_pack(transcript, total_duration, source_title=source_title)
    if not transcript.words or (not settings.openrouter_api_key and llm_transport is None):
        return fallback

    # Sample transcript evenly across the full duration to keep tokens tight on long videos
    words = transcript.words
    stride = max(1, len(words) // 450)
    sampled_lines: list[str] = []
    bucket: list[str] = []
    bucket_t = words[0].start if words else 0.0
    for i in range(0, len(words), stride):
        w = words[i]
        bucket.append(w.word)
        if len(bucket) >= 12 or i + stride >= len(words):
            sampled_lines.append(f"[{_fmt_chapter_ts(bucket_t)}] {' '.join(bucket)}")
            bucket = []
            if i + stride < len(words):
                bucket_t = words[min(len(words) - 1, i + stride)].start

    transcript_digest = "\n".join(sampled_lines)[:6500]
    prompt = (
        f"Title: {source_title or 'Untitled Episode'} | Channel: {source_channel_name or 'Creator'} | Duration: {_fmt_chapter_ts(total_duration)}\n"
        + (f"Creator focus prompt: {custom_prompt}\n" if custom_prompt else "")
        + "Generate a complete creator Episode Pack strictly as JSON:\n"
        '{"youtube_chapters": [{"timestamp": "00:00", "title": "..."}], '
        '"show_notes": "2-3 crisp sentences summarizing the episode.", '
        '"key_takeaways": ["3 to 5 bullet insights"], '
        '"linkedin_post": "Ready-to-publish LinkedIn post with hook + bullets + CTA.", '
        '"x_thread": ["1/ ...", "2/ ...", "3/ ..."]}\n\n'
        f"TRANSCRIPT DIGEST:\n{transcript_digest}"
    )

    try:
        raw = await _call_openrouter_chat_json(
            messages=[
                {"role": "system", "content": "You produce structured creator episode packs strictly as JSON."},
                {"role": "user", "content": prompt},
            ],
            model=settings.openrouter_highlight_model,
            fallback_model=settings.openrouter_highlight_fallback_model,
            settings=settings,
            transport=llm_transport,
            cost_accumulator=cost_accumulator,
            reasoning_effort="none",
            max_tokens=1400,
        )
        chapters = [
            {"timestamp": str(c.get("timestamp", "00:00"))[:12], "title": str(c.get("title", ""))[:90]}
            for c in (raw.get("youtube_chapters") or [])
            if isinstance(c, dict) and str(c.get("title", "")).strip()
        ]
        takeaways = [str(t).strip() for t in (raw.get("key_takeaways") or []) if str(t).strip()][:6]
        x_thread = [str(t).strip() for t in (raw.get("x_thread") or []) if str(t).strip()][:8]
        return {
            "youtube_chapters": chapters or fallback["youtube_chapters"],
            "show_notes": str(raw.get("show_notes") or fallback["show_notes"]).strip(),
            "key_takeaways": takeaways or fallback["key_takeaways"],
            "linkedin_post": str(raw.get("linkedin_post") or fallback["linkedin_post"]).strip(),
            "x_thread": x_thread or fallback["x_thread"],
        }
    except Exception as exc:
        logger.warning("Episode pack LLM call failed (%s); using deterministic fallback", exc)
        return fallback


def format_episode_notes_txt(episode_pack: dict[str, Any], source_title: str = "") -> str:
    """Format episode_pack JSON cleanly into episode_notes.txt for the ZIP export bundle."""
    chapters_str = "\n".join(
        f"{c.get('timestamp', '00:00')} - {c.get('title', '')}"
        for c in (episode_pack.get("youtube_chapters") or [])
    )
    takeaways_str = "\n".join(
        f"- {t}" for t in (episode_pack.get("key_takeaways") or [])
    )
    x_str = "\n\n".join(str(t) for t in (episode_pack.get("x_thread") or []))
    return (
        f"=== EPISODE: {source_title or 'Clipu Source Video'} ===\n\n"
        f"=== YOUTUBE 16:9 CHAPTERS ===\n{chapters_str}\n\n"
        f"=== SHOW NOTES ===\n{episode_pack.get('show_notes', '')}\n\n"
        f"=== KEY TAKEAWAYS ===\n{takeaways_str}\n\n"
        f"=== LINKEDIN POST ===\n{episode_pack.get('linkedin_post', '')}\n\n"
        f"=== X / TWITTER THREAD ===\n{x_str}\n"
    )


@dataclass(frozen=True)
class VfrInspection:
    is_vfr: bool
    r_fps: float
    avg_fps: float
    target_cfr_fps: int


def _parse_rate_ratio(rate_str: str | None) -> float:
    raw = (rate_str or "").strip()
    if not raw or raw == "0/0":
        return 0.0
    if "/" in raw:
        num, den = raw.split("/", 1)
        try:
            n_val = float(num)
            d_val = float(den)
            return n_val / d_val if d_val > 0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(raw)
    except ValueError:
        return 0.0


def inspect_video_vfr_and_cfr_target(video_path: Path) -> VfrInspection:
    """Detect Variable Frame Rate (VFR) or abnormal timebase via ffprobe and pick CFR target (30/60)."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-select_streams",
        "v:0",
        "-show_streams",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    r_fps = 30.0
    avg_fps = 30.0
    if proc.returncode == 0 and proc.stdout:
        try:
            payload = json.loads(proc.stdout)
            v_stream = (payload.get("streams") or [{}])[0]
            r_fps = _parse_rate_ratio(v_stream.get("r_frame_rate"))
            avg_fps = _parse_rate_ratio(v_stream.get("avg_frame_rate"))
        except Exception:
            pass

    if avg_fps <= 0.0 and r_fps > 0.0 and r_fps <= 240.0:
        avg_fps = r_fps
    if r_fps <= 0.0 and avg_fps > 0.0:
        r_fps = avg_fps

    is_vfr = False
    if r_fps > 120.0 or r_fps <= 0.0 or avg_fps <= 0.0:
        is_vfr = True
    elif abs(r_fps - avg_fps) / max(r_fps, avg_fps, 1e-6) > 0.01:
        is_vfr = True
    else:
        # Check early frame duration variance in case header averages mask VFR jitter
        f_cmd = [
            "ffprobe",
            "-v",
            "quiet",
            "-select_streams",
            "v:0",
            "-read_intervals",
            "%+3",
            "-show_entries",
            "frame=pkt_duration_time",
            "-of",
            "csv=p=0",
            str(video_path),
        ]
        f_proc = subprocess.run(f_cmd, capture_output=True, text=True, timeout=15)
        if f_proc.returncode == 0 and f_proc.stdout:
            durs = []
            for ln in f_proc.stdout.splitlines():
                ln_s = ln.strip().rstrip(",")
                if not ln_s or ln_s == "N/A":
                    continue
                try:
                    val = float(ln_s)
                    if val > 0:
                        durs.append(val)
                except ValueError:
                    continue
            if len(durs) >= 5:
                mean_d = sum(durs) / len(durs)
                if mean_d > 0 and ((max(durs) - min(durs)) / mean_d) > 0.15:
                    is_vfr = True

    target_fps = 60 if (avg_fps >= 50.0 and avg_fps <= 240.0) else 30
    return VfrInspection(
        is_vfr=is_vfr,
        r_fps=round(r_fps, 4),
        avg_fps=round(avg_fps, 4),
        target_cfr_fps=target_fps,
    )


def _extract_segment_mp4(
    source_video: Path,
    start_sec: float,
    dur_sec: float,
    out_path: Path,
    has_audio: bool,
    cfr_target_fps: int | None = None,
) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start_sec:.3f}",
        "-t",
        f"{dur_sec:.3f}",
        "-i",
        str(source_video),
    ]
    if not has_audio:
        cmd.extend(["-f", "lavfi", "-t", f"{dur_sec:.3f}", "-i", "anullsrc=r=48000:cl=stereo"])
        cmd.extend(["-map", "0:v:0", "-map", "1:a:0"])
    if cfr_target_fps is not None:
        cmd.extend(["-vf", f"setpts=PTS-STARTPTS,fps={int(cfr_target_fps)}", "-fps_mode", "cfr"])
        if has_audio:
            cmd.extend(["-af", "asetpts=PTS-STARTPTS,aresample=async=1:first_pts=0"])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0 or not out_path.exists():
        raise RuntimeError(f"Failed slicing segment [{start_sec:.2f}+{dur_sec:.2f}]: {proc.stderr.strip()}")


def slice_winning_clips(
    source_video: Path,
    candidates: list[HighlightCandidate],
    transcript: TranscriptResult,
    job_dir: Path,
    has_audio: bool = True,
    models_dir: Path | None = None,
    total_duration: float | None = None,
    max_duration_sec: float = SAFE_RENDER_CEILING_SEC,
    source_slice_offset_sec: float = 0.0,
) -> list[tuple[HighlightCandidate, Path]]:
    """Clip-First Slicing: extract ±5.0s buffer, snap boundaries to scene cuts, enforce <=179.5s, slice ONCE."""
    src_dur = total_duration or transcript.duration or 3600.0
    effective_max = min(SAFE_RENDER_CEILING_SEC, max(10.0, float(max_duration_sec)))
    vfr_info = inspect_video_vfr_and_cfr_target(source_video)
    cfr_fps: int | None = vfr_info.target_cfr_fps if vfr_info.is_vfr else None
    if vfr_info.is_vfr:
        logger.info(
            "VFR source detected: cfr_normalized=True orig_r_fps=%.3f orig_avg_fps=%.3f target_fps=%d",
            vfr_info.r_fps,
            vfr_info.avg_fps,
            vfr_info.target_cfr_fps,
        )
    sliced: list[tuple[HighlightCandidate, Path]] = []

    for cand in candidates:
        clip_dir = job_dir / "clips" / cand.clip_id
        clip_dir.mkdir(parents=True, exist_ok=True)
        out_clip = clip_dir / "source_clip.mp4"

        # Single contiguous clip -> ±5.0s buffer + visual scene-cut snapping
        if len(cand.segments) == 1:
            seg = cand.segments[0]
            buf_start = max(0.0, seg.source_start - BUFFER_SEC)
            buf_end = min(src_dur, seg.source_end + BUFFER_SEC)
            buf_dur = max(1.0, buf_end - buf_start)
            buf_path = clip_dir / "_buffered.mp4"

            _extract_segment_mp4(
                source_video,
                buf_start,
                buf_dur,
                buf_path,
                has_audio,
                cfr_target_fps=cfr_fps,
            )

            # Build buffer-relative words for scene-cut snapping guard
            buf_words = [
                TranscriptWord(
                    word=w.word,
                    start=round(w.start - buf_start, 3),
                    end=round(w.end - buf_start, 3),
                )
                for w in transcript.words
                if w.end >= buf_start and w.start <= buf_end
            ]

            cap = cv2.VideoCapture(str(buf_path))
            buf_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            cap.release()

            rel_s = round(seg.source_start - buf_start, 3)
            rel_e = round(seg.source_end - buf_start, 3)
            snapped_rel_s, snapped_rel_e, snap_s_delta, snap_e_delta = refine_boundaries_to_scenes(
                buffered_clip_path=buf_path,
                rel_start=rel_s,
                rel_end=rel_e,
                buffer_duration=buf_dur,
                words_in_buffer=buf_words,
                fps=buf_fps,
                models_dir=models_dir,
                max_clip_duration=effective_max,
            )

            final_start = round(buf_start + snapped_rel_s, 3)
            final_end = round(min(buf_start + snapped_rel_e, final_start + effective_max), 3)
            cand.segments = [EDLSegment(source_start=final_start, source_end=final_end, role="body")]
            cand.source_start = final_start
            cand.source_end = final_end
            if cand.boundary_adjustments is None:
                cand.boundary_adjustments = BoundaryAdjustments(
                    original_start=seg.source_start,
                    original_end=seg.source_end,
                )
            cand.boundary_adjustments.scene_snap_start_sec = snap_s_delta
            cand.boundary_adjustments.scene_snap_end_sec = snap_e_delta
            cand.boundary_adjustments.final_start = final_start
            cand.boundary_adjustments.final_end = final_end

            # Trim buffered file ONCE into final source_clip.mp4 with reset PTS
            final_dur = min(effective_max, max(0.5, final_end - final_start))
            vf_trim = f"setpts=PTS-STARTPTS,fps={cfr_fps}" if cfr_fps is not None else "setpts=PTS-STARTPTS"
            af_trim = (
                "asetpts=PTS-STARTPTS,aresample=async=1:first_pts=0"
                if (cfr_fps is not None and has_audio)
                else "asetpts=PTS-STARTPTS"
            )
            trim_cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{snapped_rel_s:.3f}",
                "-t",
                f"{final_dur:.3f}",
                "-i",
                str(buf_path),
                "-vf",
                vf_trim,
                *(["-fps_mode", "cfr"] if cfr_fps is not None else []),
                "-af",
                af_trim,
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-movflags",
                "+faststart",
                str(out_clip),
            ]
            proc = subprocess.run(trim_cmd, capture_output=True, text=True, timeout=180)
            buf_path.unlink(missing_ok=True)
            if proc.returncode != 0 or not out_clip.exists():
                raise RuntimeError(f"Failed trimming snapped clip {cand.clip_id}: {proc.stderr.strip()}")

            orig_s = cand.boundary_adjustments.original_start if cand.boundary_adjustments else final_start
            cand.clip_words = [
                TranscriptWord(
                    word=w.word,
                    start=round(max(0.0, w.start - final_start), 3),
                    end=round(min(final_dur, max(0.08, w.end - final_start)), 3),
                    confidence=round(max(0.0, min(1.0, float(getattr(w, "confidence", 1.0)))), 2),
                )
                for w in transcript.words
                if ((w.start + w.end) / 2.0) >= max(final_start, orig_s - 0.04) and w.start <= final_end
            ]
            cand.depth_hero_beats = rebase_hero_beats_to_clip(
                cand.depth_hero_beats,
                clip_start_sec=final_start,
                clip_duration_sec=final_dur,
                source_slice_offset_sec=source_slice_offset_sec,
                fallback_hook=cand.on_screen_hook or cand.hook_title,
                clip_words=cand.clip_words,
            )
            if cand.climax_ts is not None:
                cand.climax_ts = round(max(0.0, min(final_dur, cand.climax_ts - final_start)), 3)
            else:
                cand.climax_ts = round(final_dur * 0.78, 3)
            rebased_pauses: list[TimeRange] = []
            for pp in cand.protected_pauses:
                ps = round(pp.start - final_start, 3)
                pe = round(pp.end - final_start, 3)
                if 0.0 <= ps < pe <= final_dur:
                    rebased_pauses.append(TimeRange(start=ps, end=pe, reason=pp.reason))
            if not rebased_pauses:
                rebased_pauses = _detect_protected_pauses_in_span(cand.clip_words, 0.0, final_dur, climax_ts=cand.climax_ts)
            cand.protected_pauses = rebased_pauses
            sliced.append((cand, out_clip))
            continue

        # Multi-segment disjoint EDL -> clamp <= effective_max, extract each segment ONCE, concat ONCE
        total_edl = sum(s.source_end - s.source_start for s in cand.segments)
        if total_edl > effective_max:
            trimmed = clamp_segments_to_duration_ceiling(
                cand.segments,
                words=transcript.words,
                max_duration_sec=effective_max,
                min_duration_sec=5.0,
            )
            if trimmed is not None:
                cand.segments = trimmed
            else:
                over = total_edl - effective_max
                last = cand.segments[-1]
                new_end = round(max(last.source_start + 0.5, last.source_end - over), 3)
                cand.segments = [
                    *cand.segments[:-1],
                    EDLSegment(source_start=last.source_start, source_end=new_end, role=last.role),
                ]
        seg_files: list[Path] = []
        remapped_words: list[TranscriptWord] = []
        cursor_local = 0.0
        for seg_idx, seg in enumerate(cand.segments):
            seg_dur = max(0.5, seg.source_end - seg.source_start)
            seg_path = clip_dir / f"_seg_{seg_idx:02d}.mp4"
            _extract_segment_mp4(
                source_video,
                seg.source_start,
                seg_dur,
                seg_path,
                has_audio,
                cfr_target_fps=cfr_fps,
            )
            seg_files.append(seg_path)

            for w in transcript.words:
                if w.end >= seg.source_start and w.start <= seg.source_end:
                    local_s = max(0.0, w.start - seg.source_start) + cursor_local
                    local_e = min(seg_dur, w.end - seg.source_start) + cursor_local
                    if local_e <= local_s:
                        local_e = local_s + 0.08
                    remapped_words.append(
                        TranscriptWord(
                            word=w.word,
                            start=round(local_s, 3),
                            end=round(local_e, 3),
                            confidence=round(max(0.0, min(1.0, float(getattr(w, "confidence", 1.0)))), 2),
                        )
                    )
            cursor_local += seg_dur

        concat_txt = clip_dir / "_concat.txt"
        concat_txt.write_text("\n".join(f"file '{p.name}'" for p in seg_files), encoding="utf-8")
        concat_cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt),
            "-c",
            "copy",
            str(out_clip),
        ]
        proc = subprocess.run(concat_cmd, capture_output=True, text=True, timeout=120)
        for sf in seg_files:
            sf.unlink(missing_ok=True)
        concat_txt.unlink(missing_ok=True)
        if proc.returncode != 0 or not out_clip.exists():
            raise RuntimeError(f"Failed concatenating EDL segments for {cand.clip_id}: {proc.stderr}")

        cand.clip_words = remapped_words
        cand.depth_hero_beats = rebase_hero_beats_to_clip(
            cand.depth_hero_beats,
            clip_start_sec=cand.segments[0].source_start if cand.segments else cand.source_start,
            clip_duration_sec=cursor_local,
            source_slice_offset_sec=source_slice_offset_sec,
            fallback_hook=cand.on_screen_hook or cand.hook_title,
            clip_words=cand.clip_words,
        )
        sliced.append((cand, out_clip))

    return sliced
