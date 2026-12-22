"""Agents 3-5: Parallel Structured-JSON Editorial Specialists (RhythmPlanner, CaptionArtDirector, SoundDirector)."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import httpx

from backend.config import Settings, get_settings
from worker.content_policy import (
    ContentPolicy,
    adapt_look_to_policy,
    build_agent_capability_brief,
    get_content_policy,
)
from worker.edl_schema import AudioPlan, BriefConstraints, CaptionBurst, MographCue, SfxCue, TimeRange, VisualBeat
from worker.highlights import _extract_json_payload
from worker.look_presets import LookPresetConfig, resolve_look_preset
from worker.transcribe import TranscriptWord

logger = logging.getLogger(__name__)

# Optional DB hook injected by Checkpoint 6 without creating circular imports in Checkpoints 1-3
_FEW_SHOT_PROVIDER: Callable[[str, str], list[dict[str, Any]]] | None = None


def set_few_shot_provider(fn: Callable[[str, str], list[dict[str, Any]]] | None) -> None:
    global _FEW_SHOT_PROVIDER
    _FEW_SHOT_PROVIDER = fn


def get_few_shot_examples(genre: str, look_preset: str) -> list[dict[str, Any]]:
    """Return top-2 genre-matched positive user edit examples (pluggable for Checkpoint 6 DB)."""
    if _FEW_SHOT_PROVIDER is not None:
        try:
            return list(_FEW_SHOT_PROVIDER(genre, look_preset) or [])[:2]
        except Exception as exc:
            logger.debug("Few-shot provider skipped (%s)", exc)
    return []


@dataclass
class RhythmPlanResult:
    visual_beats: list[VisualBeat] = field(default_factory=list)
    mograph_cues: list[MographCue] = field(default_factory=list)


@dataclass
class CaptionArtResult:
    caption_bursts: list[CaptionBurst] = field(default_factory=list)
    template_arc: dict[str, str] = field(default_factory=dict)


_FILLER_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "that", "this", "with", "from", "your", "have", "they", "what", "when", "just",
    "like", "then", "than", "into", "about", "there", "their", "would", "could", "should", "been",
    "haan", "हां", "hai", "हैं", "है", "toh", "तो", "main", "मैं", "yeh", "यह", "woh", "वह", "kya",
    "क्या", "sirf", "सिर्फ", "सिर्फ़", "na", "ना", "nahi", "नहीं", "acha", "अच्छा", "ab", "अब",
    "ko", "को", "ka", "का", "ki", "की", "ke", "के", "se", "से", "me", "mein", "में", "par", "पर",
    "bhi", "भी", "aur", "और", "ek", "एक", "hi", "ही", "tha", "था", "thi", "थी", "the", "थे",
    "ho", "हो", "hua", "हुआ", "hui", "हुई", "matlab", "मतलब", "mujhe", "मुझे", "mera", "मेरा",
    "lagta", "लगता", "pata", "पता", "kar", "कर", "raha", "रहा", "rahi", "रही", "gaya", "गया",
})


def _clean_token(tok: str) -> str:
    return re.sub(r"[^\w\u0900-\u097F]", "", tok or "").strip()


def _pick_impact_words(words: Sequence[TranscriptWord], start: float, end: float, count: int = 2) -> str:
    span = [w.word.strip() for w in words if w.start >= start and w.end <= end and len(_clean_token(w.word)) >= 3]
    content = [w for w in span if _clean_token(w).lower() not in _FILLER_STOPWORDS]
    if not content:
        all_content = [
            w.word.strip()
            for w in words
            if len(_clean_token(w.word)) >= 4 and _clean_token(w.word).lower() not in _FILLER_STOPWORDS
        ]
        content = all_content or [w.word.strip() for w in words[:6] if w.word.strip()]
    # Prefer numbers / longer non-stopword content tokens
    ranked = sorted(content, key=lambda t: (any(c.isdigit() for c in t), len(_clean_token(t))), reverse=True)
    chosen: list[str] = []
    seen_low: set[str] = set()
    for t in ranked:
        c = _clean_token(t)
        if not c or c.lower() in seen_low:
            continue
        seen_low.add(c.lower())
        chosen.append(c)
        if len(chosen) >= count:
            break
    return " ".join(chosen).upper() or "KEY POINT"


def _pick_quote_phrase(words: Sequence[TranscriptWord], start: float, end: float) -> str:
    """Pick a coherent 4-7 word phrase for blurred_pull_quote fallback instead of 1 filler word."""
    win = [w.word.strip() for w in words if w.start >= start - 0.5 and w.end <= end + 1.0 and w.word.strip()]
    if len(win) < 4:
        # Take longest contiguous run near `start`
        idx0 = next((i for i, w in enumerate(words) if w.start >= start), 0)
        win = [w.word.strip() for w in words[idx0 : idx0 + 6] if w.word.strip()]
    phrase = " ".join(win[:7]).strip()
    if len(phrase.split()) < 3 and len(words) >= 3:
        phrase = " ".join(w.word.strip() for w in words[:6] if w.word.strip())
    return phrase or "Wait for the real twist."


def _pick_card_rows(words: Sequence[TranscriptWord], start: float, end: float, title: str) -> list[str]:
    """Build 3 non-empty 2-4 word rows for UI/card primitives from local transcript context."""
    win = [w.word.strip() for w in words if w.start >= start - 0.5 and w.end <= end + 2.0 and w.word.strip()]
    if len(win) < 6:
        idx0 = next((i for i, w in enumerate(words) if w.start >= start), 0)
        win = [w.word.strip() for w in words[idx0 : idx0 + 9] if w.word.strip()]
    rows: list[str] = []
    for k in range(0, min(len(win), 9), 3):
        chunk = " ".join(win[k : k + 3]).strip()
        if chunk:
            rows.append(chunk)
    defaults = [title.title() if title else "Key Moment", "Core setup", "Watch the payoff"]
    while len(rows) < 3:
        rows.append(defaults[len(rows) % len(defaults)])
    return rows[:3]


_UI_ONLY_PRIMS = frozenset({
    "landing_page_card_dive",
    "frosted_glass_card",
    "typing_search_bar",
    "checklist_and_rolling_numbers",
    "cursor_button_click",
    "trend_line_cutaway",
})


def _effective_allowed_prims(
    look: LookPresetConfig,
    genre: str,
    content_policy: ContentPolicy | None = None,
) -> list[str]:
    policy = content_policy or get_content_policy(genre)
    policy_allowed = list(policy.allowed_mograph_primitives)
    if not policy_allowed:
        return []
    policy_set = set(policy_allowed)
    look_prims = list(look.mograph.allowed_primitives or policy_allowed)
    filtered = [p for p in look_prims if p in policy_set]
    if genre == "music":
        filtered = [p for p in filtered if p not in _UI_ONLY_PRIMS]
    return filtered


def _deterministic_rhythm_plan(
    *,
    words: Sequence[TranscriptWord],
    clip_duration: float,
    look: LookPresetConfig,
    climax_ts: float | None,
    genre: str = "podcast",
    content_policy: ContentPolicy | None = None,
) -> RhythmPlanResult:
    policy = content_policy or get_content_policy(genre)
    eff_look = adapt_look_to_policy(look, policy)
    dur = max(1.0, float(clip_duration))
    accent = eff_look.captions.accent_hex or "#F5C451"
    pid = eff_look.preset_id
    beats: list[VisualBeat] = []
    cues: list[MographCue] = []
    prims = _effective_allowed_prims(eff_look, genre, policy)

    # Movies, cartoons, and domains with 0 allowed mograph primitives get clean reaction punch-ins ONLY
    if not prims:
        t = 2.8 if dur >= 6.0 else 0.8
        step = 4.6
        while t + 0.8 < dur and len(beats) < 8:
            e = round(min(dur - 0.15, t + 1.6), 3)
            beats.append(
                VisualBeat(
                    start=round(t, 3),
                    end=e,
                    beat_type="zoom_punch_in",
                    label="reaction_punch_in",
                    query_or_text=_pick_impact_words(words, t, e, count=2),
                    layer="foreground",
                )
            )
            t += step
        return RhythmPlanResult(visual_beats=beats, mograph_cues=[])

    if pid == "wine" and policy.domain in ("podcast_talk", "educational_explainer", "vlog_story"):
        # 4 repeating ~3-9s beats: frosted phone -> trend line -> gold orb fan -> closing big word
        t = 0.35
        span = max(1.8, min(3.0, dur / 4.2))
        seq = ["frosted_glass_card", "trend_line_cutaway", "gold_orb_card_fan", "behind_head_word"]
        idx = 0
        while t + 0.8 < dur and len(cues) < 8:
            prim = seq[idx % len(seq)]
            e = round(min(dur - 0.15, t + span), 3)
            word_txt = _pick_impact_words(words, t, e, count=2)
            params: dict[str, Any] = {"text": word_txt, "accent_hex": accent}
            layer = "behind_head"
            if prim == "frosted_glass_card":
                params["variant"] = "wine_phone"
                params["rows"] = [word_txt, "Core takeaway", "Watch closely"]
            elif prim == "trend_line_cutaway":
                params["direction"] = "up"
                layer = "interstitial"
            elif prim == "gold_orb_card_fan":
                params["cards"] = [word_txt.split()[0], "PROOF", "CLIMAX", "SHIFT"]
            else:
                params["style"] = "heavy_close_impact"
            cues.append(MographCue(id=f"mg_{len(cues)+1:03d}", primitive=prim, layer=layer, start=round(t, 3), end=e, params=params))  # type: ignore[arg-type]
            beats.append(VisualBeat(start=round(t, 3), end=e, beat_type="depth_hero" if layer == "behind_head" else "mograph", label=prim, query_or_text=word_txt, layer=layer))  # type: ignore[arg-type]
            t = e + 0.25
            idx += 1
        return RhythmPlanResult(visual_beats=beats, mograph_cues=cues)

    if pid == "eclipse":
        # Continuous shot: giant cobalt marquee behind-head words + top sticker chips
        t = 0.35
        while t + 1.0 < dur and len(cues) < 6:
            e = round(min(dur - 0.15, t + 2.6), 3)
            word_txt = _pick_impact_words(words, t, e, count=2)
            cues.append(MographCue(id=f"mg_{len(cues)+1:03d}", primitive="behind_head_word", layer="behind_head", start=round(t, 3), end=e, params={"text": word_txt, "style": "cobalt_slam_marquee_drift", "accent_hex": accent}))
            if len(cues) % 2 == 1:
                cues.append(MographCue(id=f"mg_{len(cues)+1:03d}", primitive="sticker_icon_chip", layer="foreground", start=round(t, 3), end=e, params={"text": word_txt, "accent_hex": accent}))
            beats.append(VisualBeat(start=round(t, 3), end=e, beat_type="depth_hero", label="eclipse_slam", query_or_text=word_txt, layer="behind_head"))
            t = e + 0.5
        return RhythmPlanResult(visual_beats=beats, mograph_cues=cues)

    if pid == "billboard":
        t = 0.3
        seq = ["behind_head_word", "checklist_and_rolling_numbers", "chat_phone_avatar_card"]
        idx = 0
        while t + 1.0 < dur and len(cues) < 6:
            prim = seq[idx % len(seq)]
            e = round(min(dur - 0.15, t + 2.4), 3)
            word_txt = _pick_impact_words(words, t, e, count=2)
            layer = "behind_head" if prim == "behind_head_word" else "foreground"
            cues.append(MographCue(id=f"mg_{len(cues)+1:03d}", primitive=prim, layer=layer, start=round(t, 3), end=e, params={"text": word_txt, "style": "neon_translucent_blink", "accent_hex": accent, "target_number": 100}))  # type: ignore[arg-type]
            beats.append(VisualBeat(start=round(t, 3), end=e, beat_type="depth_hero" if layer == "behind_head" else "mograph", label=prim, query_or_text=word_txt, layer=layer))  # type: ignore[arg-type]
            t = e + 0.35
            idx += 1
        return RhythmPlanResult(visual_beats=beats, mograph_cues=cues)

    if pid == "spiral":
        t = 0.3
        seq = ["behind_head_ambient_gfx", "frosted_glass_card", "typing_search_bar", "cursor_button_click"]
        idx = 0
        while t + 0.9 < dur and len(cues) < 6:
            prim = seq[idx % len(seq)]
            e = round(min(dur - 0.15, t + 2.2), 3)
            word_txt = _pick_impact_words(words, t, e, count=2)
            params = {"text": word_txt, "accent_hex": accent}
            layer = "behind_head"
            if prim == "behind_head_ambient_gfx":
                params["subtype"] = "spiral_ribbon"
            elif prim == "frosted_glass_card":
                params["variant"] = "spiral_cutaway"
                layer = "interstitial"
            elif prim == "cursor_button_click":
                layer = "foreground"
            cues.append(MographCue(id=f"mg_{len(cues)+1:03d}", primitive=prim, layer=layer, start=round(t, 3), end=e, params=params))  # type: ignore[arg-type]
            beats.append(VisualBeat(start=round(t, 3), end=e, beat_type="depth_hero" if layer == "behind_head" else "mograph", label=prim, query_or_text=word_txt, layer=layer))  # type: ignore[arg-type]
            t = e + 0.3
            idx += 1
        return RhythmPlanResult(visual_beats=beats, mograph_cues=cues)

    # Aurora signature OrionEdits flow: behind_head_word -> rings -> floating pull quote -> flow_comparison -> 3D card -> orb title card
    if pid == "aurora" and policy.domain in ("podcast_talk", "educational_explainer", "vlog_story"):
        seq = [
            "behind_head_word",
            "behind_head_ambient_gfx",
            "blurred_pull_quote",
            "frosted_glass_card",
            "landing_page_card_dive",
            "blurred_pull_quote",
        ]
        cadence = max(3.0, float(look.mograph.beat_cadence_sec or 4.2))
        t = 0.4
        idx = 0
        while t + 1.0 < dur and len(cues) < 6:
            prim = seq[idx % len(seq)]
            e = round(min(dur - 0.2, t + 2.6), 3)
            word_txt = _pick_impact_words(words, t, e, count=2)
            c_params: dict[str, Any] = {"text": word_txt, "style": look.mograph.behind_head_style, "accent_hex": accent}
            layer = "behind_head" if prim in ("behind_head_word", "behind_head_ambient_gfx") else "interstitial"
            if prim == "blurred_pull_quote":
                q_phrase = _pick_quote_phrase(words, t, e)
                c_params["text"] = q_phrase
                if idx % len(seq) == 5:
                    c_params["variant"] = "aurora_title_card"
            elif prim == "frosted_glass_card":
                c_params["variant"] = "flow_comparison"
                c_params["title"] = word_txt
                rows = _pick_card_rows(words, t, e, word_txt)
                c_params["rows"] = rows
                c_params["label_a"] = "SETUP"
                c_params["text_a"] = rows[0] if rows else word_txt
                c_params["label_b"] = "PAYOFF"
                c_params["text_b"] = rows[1] if len(rows) > 1 else word_txt
            elif prim == "landing_page_card_dive":
                c_params["title"] = word_txt
                c_params["badge"] = "KEY MOMENT"
                c_params["rows"] = _pick_card_rows(words, t, e, word_txt)
            cues.append(MographCue(id=f"mg_{len(cues)+1:03d}", primitive=prim, layer=layer, start=round(t, 3), end=e, params=c_params))  # type: ignore[arg-type]
            beats.append(VisualBeat(start=round(t, 3), end=e, beat_type="depth_hero" if layer == "behind_head" else "mograph", label=prim, query_or_text=word_txt, layer=layer))  # type: ignore[arg-type]
            t += cadence
            idx += 1
        return RhythmPlanResult(visual_beats=beats, mograph_cues=cues)

    # Policy-filtered default rhythm grid (3-5s pattern interrupts; capped on standup/music)
    cadence = max(2.8, float(eff_look.mograph.beat_cadence_sec or 4.0))
    t = 0.4
    idx = 0
    max_cues = 3 if policy.domain in ("music_video", "standup_comedy") else 6
    if policy.max_behind_head_words > 0 and max_cues > policy.max_behind_head_words and all(p == "behind_head_word" for p in prims):
        max_cues = policy.max_behind_head_words
    while t + 1.0 < dur and len(cues) < max_cues:
        prim = prims[idx % len(prims)]
        e = round(min(dur - 0.2, t + 2.5), 3)
        word_txt = _pick_impact_words(words, t, e, count=2)
        layer = "behind_head" if prim in ("behind_head_word", "behind_head_ambient_gfx") else (
            "interstitial" if prim in ("blurred_pull_quote", "landing_page_card_dive", "trend_line_cutaway") else "foreground"
        )
        c_params: dict[str, Any] = {"text": word_txt, "style": look.mograph.behind_head_style, "accent_hex": accent}
        if prim == "blurred_pull_quote":
            c_params["text"] = _pick_quote_phrase(words, t, e)
        elif prim in ("landing_page_card_dive", "frosted_glass_card"):
            c_params["title"] = word_txt
            c_params["rows"] = _pick_card_rows(words, t, e, word_txt)
        cues.append(
            MographCue(
                id=f"mg_{len(cues)+1:03d}",
                primitive=prim,  # type: ignore[arg-type]
                layer=layer,  # type: ignore[arg-type]
                start=round(t, 3),
                end=e,
                params=c_params,
            )
        )
        beats.append(
            VisualBeat(
                start=round(t, 3),
                end=e,
                beat_type="depth_hero" if layer == "behind_head" else "mograph",
                label=prim,
                query_or_text=word_txt,
                layer=layer,  # type: ignore[arg-type]
            )
        )
        t += cadence
        idx += 1
    _ = climax_ts
    return RhythmPlanResult(visual_beats=beats, mograph_cues=cues)


def _resolve_constrained_template_arc(
    arc: dict[str, Any] | None,
    *,
    look: LookPresetConfig,
    template_mode: str = "auto",
    template_id: str = "auto",
    preferred_template_ids: Sequence[str] = (),
) -> dict[str, str]:
    """Honor Single Style and Multi-Pick Auto template constraints while keeping full Director flow."""
    mode = (template_mode or "auto").strip().lower()
    tid = (template_id or "auto").strip()
    pref = [str(t).strip() for t in (preferred_template_ids or ()) if str(t).strip() and str(t).strip() != "auto"]
    fb = look.captions.template_id_fallback or "hormozi_punch"
    if mode == "single" and tid and tid != "auto":
        return {"hook": tid, "body": tid, "climax": tid}
    if mode == "auto_preferred" and pref:
        raw_arc = arc or {}
        hook_t = str(raw_arc.get("hook") or "")
        body_t = str(raw_arc.get("body") or "")
        climax_t = str(raw_arc.get("climax") or "")
        return {
            "hook": hook_t if hook_t in pref else pref[0],
            "body": body_t if body_t in pref else pref[min(1, len(pref) - 1)],
            "climax": climax_t if climax_t in pref else pref[-1],
        }
    raw_arc = arc or {}
    return {
        "hook": str(raw_arc.get("hook") or fb),
        "body": str(raw_arc.get("body") or fb),
        "climax": str(raw_arc.get("climax") or "shamani_serif"),
    }


def _deterministic_caption_art(
    *,
    words: Sequence[TranscriptWord],
    clip_duration: float,
    look: LookPresetConfig,
    template_mode: str = "auto",
    template_id: str = "auto",
    preferred_template_ids: Sequence[str] = (),
) -> CaptionArtResult:
    w_per_burst = max(2, min(4, int(look.captions.words_per_burst or 3)))
    bursts: list[CaptionBurst] = []
    n = len(words)
    i = 0
    total_power_budget = max(1, int(n * 0.20))
    power_used = 0
    last_emoji_t = -10.0

    while i < n:
        chunk = list(words[i : i + w_per_burst])
        i += w_per_burst
        if not chunk:
            continue
        s = round(max(0.0, float(chunk[0].start)), 3)
        e = round(max(s + 0.15, float(chunk[-1].end)), 3)
        txt = " ".join(w.word.strip() for w in chunk if w.word.strip())
        p_words: list[str] = []
        if power_used < total_power_budget:
            best = max(chunk, key=lambda w: len(w.word.strip()))
            tok = re.sub(r"[^\w\u0900-\u097F]", "", best.word.strip())
            if len(tok) >= 4:
                p_words.append(tok)
                power_used += 1
        role: str = "hook" if s < 3.5 else ("climax" if s > clip_duration * 0.72 else "body")
        em = None
        if s - last_emoji_t >= 8.0 and any(k in txt.lower() for k in ("fire", "money", "crazy", "secret", "win", "warning")):
            em = "fire"
            last_emoji_t = s
        bursts.append(CaptionBurst(id=f"cb_{len(bursts)+1:03d}", start=s, end=e, text=txt, power_words=p_words, emoji=em, role=role))  # type: ignore[arg-type]

    return CaptionArtResult(
        caption_bursts=bursts,
        template_arc=_resolve_constrained_template_arc(
            None,
            look=look,
            template_mode=template_mode,
            template_id=template_id,
            preferred_template_ids=preferred_template_ids,
        ),
    )


def _deterministic_sound_plan(
    *,
    clip_duration: float,
    look: LookPresetConfig,
    climax_ts: float | None,
    mograph_cues: Sequence[MographCue],
    teaser_seam_sec: float | None,
    music_bed_requested: str = "auto",
    genre: str = "podcast",
    content_policy: ContentPolicy | None = None,
) -> AudioPlan:
    policy = content_policy or get_content_policy(genre)
    if not policy.allow_synthetic_music_bed:
        mood = "none"
    else:
        mood = (
            music_bed_requested
            if music_bed_requested in ("none", "auto", "lofi_podcast", "tech_minimal", "cinematic_tension")
            else (look.audio_pace.default_music_mood or "lofi_podcast")
        )
        if mood == "auto":
            mood = look.audio_pace.default_music_mood or "lofi_podcast"

    vacuums: list[TimeRange] = []
    if policy.allow_audio_vacuum and look.audio_pace.enable_audio_vacuum and climax_ts is not None and clip_duration >= 6.0 and mood != "none":
        vs = round(max(0.5, min(clip_duration - 1.5, float(climax_ts) - 0.3)), 3)
        ve = round(min(clip_duration - 0.1, vs + 1.5), 3)
        if ve - vs >= 1.2:
            vacuums.append(TimeRange(start=vs, end=ve, reason="climax_punchline_vacuum"))

    sfx: list[SfxCue] = []
    if policy.sfx_policy != "none":
        if teaser_seam_sec is not None and 0.4 <= teaser_seam_sec < clip_duration - 0.3 and policy.allow_teaser_swap:
            sfx.append(SfxCue(time_sec=round(teaser_seam_sec, 3), sfx_key="whoosh_soft", reason="teaser_seam"))
        for cue in mograph_cues:
            if cue.start >= 0.4 and cue.start < clip_duration - 0.3:
                sfx.append(SfxCue(time_sec=round(cue.start, 3), sfx_key="whoosh_soft" if cue.layer == "behind_head" else "pop_crisp", reason=cue.primitive))
        if policy.sfx_policy == "sparse_comedy":
            sfx = sfx[:1]
    return AudioPlan(music_mood=mood, audio_vacuums=vacuums, sfx_cues=sfx)  # type: ignore[arg-type]


async def _call_specialist_json(
    *,
    system_prompt: str,
    user_prompt: str,
    settings: Settings,
    llm_transport: httpx.AsyncBaseTransport | None,
    cost_accumulator: list[float] | None,
    max_tokens: int = 850,
) -> dict[str, Any]:
    model = settings.openrouter_llm_model or settings.openrouter_highlight_model
    url = f"{settings.openrouter_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key or 'test-key'}",
        "Content-Type": "application/json",
    }
    client_kwargs: dict[str, Any] = {}
    if llm_transport is not None:
        client_kwargs["transport"] = llm_transport
    async with httpx.AsyncClient(**client_kwargs) as client:
        resp = await client.post(
            url,
            headers=headers,
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.2,
                "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
                "reasoning": {"effort": "none"},
            },
            timeout=18.0,
        )
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage")
        if cost_accumulator is not None and isinstance(usage, dict) and usage.get("cost") is not None:
            cost_accumulator.append(float(usage["cost"]))
        return _extract_json_payload(data["choices"][0]["message"]["content"])


async def run_rhythm_planner(
    *,
    words: Sequence[TranscriptWord],
    clip_duration: float,
    look: LookPresetConfig,
    genre: str,
    climax_ts: float | None,
    brief_constraints: BriefConstraints | None = None,
    content_policy: ContentPolicy | None = None,
    settings: Settings | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
) -> RhythmPlanResult:
    settings = settings or get_settings()
    policy = content_policy or get_content_policy(genre)
    eff_look = adapt_look_to_policy(look, policy)
    fb = _deterministic_rhythm_plan(
        words=words,
        clip_duration=clip_duration,
        look=eff_look,
        climax_ts=climax_ts,
        genre=genre,
        content_policy=policy,
    )
    if not words or (not (settings.openrouter_api_key or "").strip() and llm_transport is None):
        return fb

    examples = get_few_shot_examples(genre, eff_look.preset_id)
    ex_str = f"\nPositive creator edits: {json.dumps(examples, ensure_ascii=False)[:900]}" if examples else ""
    digest = " ".join(f"[{w.start:.1f}]{w.word}" for w in words[:220])[:3600]
    allowed = _effective_allowed_prims(eff_look, genre, policy)
    cap_brief = build_agent_capability_brief(policy, eff_look, agent_role="rhythm")
    prompt = (
        f"{cap_brief}\n"
        f"Look: {eff_look.preset_id} | Duration: {clip_duration:.1f}s | Allowed primitives: {allowed}\n"
        f"Climax: {climax_ts or 0.0:.1f}s | Accent: {eff_look.captions.accent_hex}{ex_str}\n"
        "Plan 3-6 visual pattern interrupts (3-5s spacing) obeying the domain's allowed capabilities above:\n"
        "- If Allowed primitives is empty (e.g., movie_drama_scene / cartoon_animation), output mograph_cues=[] and ONLY subtle zoom_punch_in beats on key reaction moments.\n"
        "- Never repeat the same behind_head_word text; pick impactful nouns/numbers (never 'हां','तो','है','मैं').\n"
        "- Only use landing_page_card_dive / frosted_glass_card / flow_comparison / aurora_title_card when explicitly listed in Effective Mograph Primitives.\n"
        'JSON: {"mograph_cues": [{"id": str, "primitive": str, "layer": "behind_head|foreground|interstitial", "start": float, "end": float, "params": {"text": str, "rows": [str]}}], '
        '"visual_beats": [{"start": float, "end": float, "beat_type": "depth_hero|broll|zoom_punch_in|mograph", "label": str, "query_or_text": str, "layer": "behind_head|foreground|interstitial"}]}\n'
        f"TRANSCRIPT:\n{digest}"
    )
    try:
        raw = await _call_specialist_json(
            system_prompt="You are RhythmPlanner, a viral short-form motion-graphics director. Output compact valid JSON only.",
            user_prompt=prompt,
            settings=settings,
            llm_transport=llm_transport,
            cost_accumulator=cost_accumulator,
            max_tokens=1800,
        )
        valid_cues: list[MographCue] = []
        allowed_set = set(allowed)
        for idx, item in enumerate(raw.get("mograph_cues") or []):
            if not isinstance(item, dict):
                continue
            prim = str(item.get("primitive") or "")
            if prim not in allowed_set:
                continue
            s = max(0.0, float(item.get("start", 0.0)))
            e = min(clip_duration, float(item.get("end", s + 2.0)))
            if e <= s + 0.3:
                continue
            params = dict(item.get("params") or {})
            params.setdefault("accent_hex", look.captions.accent_hex)
            raw_layer = str(item.get("layer") or "behind_head")
            if prim in ("blurred_pull_quote", "landing_page_card_dive", "trend_line_cutaway"):
                eff_layer = "interstitial"
            elif prim == "frosted_glass_card" and str(params.get("variant") or "") in ("flow_comparison", "spiral_cutaway"):
                eff_layer = "interstitial"
            elif prim in ("behind_head_word", "behind_head_ambient_gfx"):
                eff_layer = "behind_head"
            elif raw_layer in ("behind_head", "foreground", "interstitial"):
                eff_layer = raw_layer
            else:
                eff_layer = "behind_head"
            valid_cues.append(
                MographCue(
                    id=str(item.get("id") or f"mg_{idx+1:03d}"),
                    primitive=prim,  # type: ignore[arg-type]
                    layer=eff_layer,  # type: ignore[arg-type]
                    start=round(s, 3),
                    end=round(e, 3),
                    params=params,
                )
            )
        valid_beats: list[VisualBeat] = []
        for b in raw.get("visual_beats") or []:
            if not isinstance(b, dict):
                continue
            s = max(0.0, float(b.get("start", 0.0)))
            e = min(clip_duration, float(b.get("end", s + 2.0)))
            if e <= s + 0.3:
                continue
            bt = b.get("beat_type") if b.get("beat_type") in ("depth_hero", "broll", "zoom_punch_in", "caption_card", "mograph") else "mograph"
            valid_beats.append(
                VisualBeat(
                    start=round(s, 3),
                    end=round(e, 3),
                    beat_type=bt,  # type: ignore[arg-type]
                    label=str(b.get("label") or ""),
                    query_or_text=str(b.get("query_or_text") or ""),
                    layer=b.get("layer") if b.get("layer") in ("behind_head", "foreground", "interstitial") else "foreground",  # type: ignore[arg-type]
                )
            )
        if valid_cues or valid_beats:
            return RhythmPlanResult(visual_beats=valid_beats or fb.visual_beats, mograph_cues=valid_cues if allowed_set else [])
    except Exception as exc:
        logger.warning("Agent 3 RhythmPlanner failed (%s); using deterministic fallback", exc)
    _ = brief_constraints
    return fb


async def run_caption_art_director(
    *,
    words: Sequence[TranscriptWord],
    clip_duration: float,
    look: LookPresetConfig,
    genre: str,
    content_policy: ContentPolicy | None = None,
    template_mode: str = "auto",
    template_id: str = "auto",
    preferred_template_ids: Sequence[str] = (),
    settings: Settings | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
) -> CaptionArtResult:
    settings = settings or get_settings()
    policy = content_policy or get_content_policy(genre)
    fb = _deterministic_caption_art(
        words=words,
        clip_duration=clip_duration,
        look=look,
        template_mode=template_mode,
        template_id=template_id,
        preferred_template_ids=preferred_template_ids,
    )
    if not words or (not (settings.openrouter_api_key or "").strip() and llm_transport is None):
        return fb

    cap_brief = build_agent_capability_brief(policy, look, agent_role="caption")
    tpl_constraint_note = ""
    if (template_mode or "").strip().lower() == "single" and template_id not in ("", "auto"):
        tpl_constraint_note = f" | Locked template_id: {template_id} (keep template_arc strictly '{template_id}')"
    elif (template_mode or "").strip().lower() == "auto_preferred" and preferred_template_ids:
        tpl_constraint_note = f" | Allowed templates for template_arc: {list(preferred_template_ids)}"

    async def _run_caption_chunk(chunk_words: Sequence[TranscriptWord], chunk_offset_idx: int) -> tuple[list[CaptionBurst], dict[str, str]]:
        digest = " ".join(f"[{w.start:.2f}]{w.word}" for w in chunk_words)[:3200]
        prompt = (
            f"{cap_brief}\n"
            f"Look: {look.preset_id} ({look.captions.style_family}) | Words per burst: {look.captions.words_per_burst}{tpl_constraint_note}\n"
            "Group all these words into 2-4 word bursts preserving Hindi/Hinglish text verbatim. Pick <=20% power_words"
            + (" and ZERO emojis.\n" if policy.domain in ("movie_drama_scene", "music_video") else " and sparse emojis (<=1 per 8s).\n")
            + 'JSON: {"caption_bursts": [{"start": float, "end": float, "text": str, "power_words": [str], "emoji": str|null, "role": "hook|body|climax"}], '
            '"template_arc": {"hook": str, "body": str, "climax": str}}\n'
            f"WORDS:\n{digest}"
        )
        raw = await _call_specialist_json(
            system_prompt="You are CaptionArtDirector. Output compact valid JSON only without extra whitespace.",
            user_prompt=prompt,
            settings=settings,
            llm_transport=llm_transport,
            cost_accumulator=cost_accumulator,
            max_tokens=2800,
        )
        chunk_bursts: list[CaptionBurst] = []
        for idx, b in enumerate(raw.get("caption_bursts") or []):
            if not isinstance(b, dict) or not str(b.get("text") or "").strip():
                continue
            s = max(0.0, float(b.get("start", 0.0)))
            e = min(clip_duration + 0.1, max(s + 0.15, float(b.get("end", s + 1.0))))
            role = b.get("role") if b.get("role") in ("hook", "body", "climax") else "body"
            chunk_bursts.append(
                CaptionBurst(
                    id=f"cb_{chunk_offset_idx + idx + 1:03d}",
                    start=round(s, 3),
                    end=round(e, 3),
                    text=str(b.get("text")).strip(),
                    power_words=[str(pw) for pw in (b.get("power_words") or []) if str(pw).strip()][:2],
                    emoji=str(b.get("emoji")).strip() if b.get("emoji") else None,
                    role=role,  # type: ignore[arg-type]
                )
            )
        arc = raw.get("template_arc") if isinstance(raw.get("template_arc"), dict) else {}
        return chunk_bursts, {str(k): str(v) for k, v in arc.items()}

    try:
        chunk_size = 95
        word_chunks = [list(words[i : i + chunk_size]) for i in range(0, len(words), chunk_size)]
        chunk_results = await asyncio.gather(
            *(_run_caption_chunk(cw, idx * chunk_size) for idx, cw in enumerate(word_chunks))
        )
        bursts: list[CaptionBurst] = []
        merged_arc: dict[str, str] = dict(fb.template_arc)
        for ch_bursts, ch_arc in chunk_results:
            bursts.extend(ch_bursts)
            if ch_arc:
                merged_arc = ch_arc
        # Re-number cleanly
        bursts = [
            cb.model_copy(update={"id": f"cb_{i+1:03d}"})
            for i, cb in enumerate(sorted(bursts, key=lambda x: (x.start, x.end)))
        ]
        if bursts:
            constrained_arc = _resolve_constrained_template_arc(
                merged_arc,
                look=look,
                template_mode=template_mode,
                template_id=template_id,
                preferred_template_ids=preferred_template_ids,
            )
            return CaptionArtResult(caption_bursts=bursts, template_arc=constrained_arc)
    except Exception as exc:
        logger.warning("Agent 4 CaptionArtDirector failed (%s); using deterministic fallback", exc)
    return fb


async def run_sound_director(
    *,
    words: Sequence[TranscriptWord],
    clip_duration: float,
    look: LookPresetConfig,
    genre: str,
    climax_ts: float | None,
    mograph_cues: Sequence[MographCue] = (),
    teaser_seam_sec: float | None = None,
    music_bed_requested: str = "auto",
    content_policy: ContentPolicy | None = None,
    settings: Settings | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
) -> AudioPlan:
    settings = settings or get_settings()
    policy = content_policy or get_content_policy(genre)
    fb = _deterministic_sound_plan(
        clip_duration=clip_duration,
        look=look,
        climax_ts=climax_ts,
        mograph_cues=mograph_cues,
        teaser_seam_sec=teaser_seam_sec,
        music_bed_requested=music_bed_requested,
        genre=genre,
        content_policy=policy,
    )
    if not words or (not (settings.openrouter_api_key or "").strip() and llm_transport is None):
        return fb
    if not policy.allow_synthetic_music_bed and policy.sfx_policy == "none":
        return fb

    digest = " ".join(f"[{w.start:.1f}]{w.word}" for w in words[:120])[:1800]
    cap_brief = build_agent_capability_brief(policy, look, agent_role="sound")
    prompt = (
        f"{cap_brief}\n"
        f"Look: {look.preset_id} | Duration: {clip_duration:.1f}s | Climax: {climax_ts or 0.0:.1f}s\n"
        "Select music_mood (none|lofi_podcast|tech_minimal|cinematic_tension), audio_vacuums, and sfx_cues (riser_hook|whoosh_soft|pop_crisp|subtle_hit) obeying domain policy.\n"
        'JSON: {"music_mood": str, "audio_vacuums": [{"start": float, "end": float, "reason": str}], "sfx_cues": [{"time_sec": float, "sfx_key": str, "reason": str}]}\n'
        f"WORDS:\n{digest}"
    )
    try:
        raw = await _call_specialist_json(
            system_prompt="You are SoundDirector. Output strict JSON.",
            user_prompt=prompt,
            settings=settings,
            llm_transport=llm_transport,
            cost_accumulator=cost_accumulator,
            max_tokens=500,
        )
        mood = str(raw.get("music_mood") or fb.music_mood)
        if mood not in ("none", "auto", "lofi_podcast", "tech_minimal", "cinematic_tension"):
            mood = fb.music_mood
        if music_bed_requested == "none" or not policy.allow_synthetic_music_bed:
            mood = "none"
        vacuums: list[TimeRange] = []
        if policy.allow_audio_vacuum and mood != "none":
            for v in raw.get("audio_vacuums") or []:
                if not isinstance(v, dict):
                    continue
                vs = max(0.0, float(v.get("start", 0.0)))
                ve = min(clip_duration, float(v.get("end", vs + 1.4)))
                if 1.0 <= (ve - vs) <= 2.4:
                    vacuums.append(TimeRange(start=round(vs, 3), end=round(ve, 3), reason=str(v.get("reason") or "punchline_drop")))
        sfx: list[SfxCue] = []
        if policy.sfx_policy != "none":
            for sc in raw.get("sfx_cues") or []:
                if not isinstance(sc, dict):
                    continue
                t = max(0.0, min(clip_duration - 0.1, float(sc.get("time_sec", 0.0))))
                key = str(sc.get("sfx_key") or "pop_crisp")
                if key not in ("riser_hook", "whoosh_soft", "pop_crisp", "subtle_hit"):
                    key = "pop_crisp"
                sfx.append(SfxCue(time_sec=round(t, 3), sfx_key=key, reason=str(sc.get("reason") or "")))  # type: ignore[arg-type]
            if policy.sfx_policy == "sparse_comedy":
                sfx = sfx[:1]
        return AudioPlan(music_mood=mood, audio_vacuums=vacuums or fb.audio_vacuums, sfx_cues=sfx if policy.sfx_policy != "none" else [])  # type: ignore[arg-type]
    except Exception as exc:
        logger.warning("Agent 5 SoundDirector failed (%s); using deterministic fallback", exc)
    return fb


async def run_parallel_specialists(
    *,
    words: Sequence[TranscriptWord],
    clip_duration: float,
    look: LookPresetConfig,
    genre: str,
    climax_ts: float | None,
    teaser_seam_sec: float | None = None,
    music_bed_requested: str = "auto",
    brief_constraints: BriefConstraints | None = None,
    content_policy: ContentPolicy | None = None,
    template_mode: str = "auto",
    template_id: str = "auto",
    preferred_template_ids: Sequence[str] = (),
    settings: Settings | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
) -> tuple[RhythmPlanResult, CaptionArtResult, AudioPlan]:
    """Execute Agents 3, 4, and 5 concurrently via asyncio.gather inside Branch A."""
    policy = content_policy or get_content_policy(genre)
    rhythm_task = run_rhythm_planner(
        words=words,
        clip_duration=clip_duration,
        look=look,
        genre=genre,
        climax_ts=climax_ts,
        brief_constraints=brief_constraints,
        content_policy=policy,
        settings=settings,
        llm_transport=llm_transport,
        cost_accumulator=cost_accumulator,
    )
    caption_task = run_caption_art_director(
        words=words,
        clip_duration=clip_duration,
        look=look,
        genre=genre,
        content_policy=policy,
        template_mode=template_mode,
        template_id=template_id,
        preferred_template_ids=preferred_template_ids,
        settings=settings,
        llm_transport=llm_transport,
        cost_accumulator=cost_accumulator,
    )
    sound_task = run_sound_director(
        words=words,
        clip_duration=clip_duration,
        look=look,
        genre=genre,
        climax_ts=climax_ts,
        teaser_seam_sec=teaser_seam_sec,
        music_bed_requested=music_bed_requested,
        content_policy=policy,
        settings=settings,
        llm_transport=llm_transport,
        cost_accumulator=cost_accumulator,
    )
    rhythm_res, cap_res, sound_res = await asyncio.gather(rhythm_task, caption_task, sound_task)
    return rhythm_res, cap_res, sound_res
