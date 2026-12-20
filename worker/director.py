"""Two-Layer AI Auto Director (Multi-Template Plan-Then-Execute) for Clipu."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Sequence

import httpx

from backend.config import Settings, get_settings
from worker.manifest import (
    CaptionWord,
    ClipManifest,
    DepthHeroBeat,
    DirectorDepthBeat,
    DirectorForegroundSegment,
    TemplateDirectorPlan,
)
from worker.templates.registry import DEFAULT_TEMPLATE_ID, TEMPLATE_IDS, get_template

logger = logging.getLogger(__name__)

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def _extract_json_dict(raw_content: str) -> dict[str, Any]:
    text = (raw_content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        parsed = json.loads(m.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("LLM response did not contain a valid JSON object")


def _sentence_boundaries_from_words(words: Sequence[CaptionWord]) -> list[float]:
    """Collect clean sentence/clause timestamps (supports Hindi danda ।)."""
    cuts: list[float] = []
    for idx, w in enumerate(words):
        txt = (w.word or "").strip()
        if txt.endswith((".", "?", "!", "।")) and idx + 1 < len(words):
            cuts.append(round((w.end + words[idx + 1].start) / 2.0, 3))
    return cuts


def _snap_to_boundary(target: float, boundaries: Sequence[float], max_delta: float = 1.2) -> float:
    if not boundaries:
        return round(target, 3)
    nearest = min(boundaries, key=lambda b: abs(b - target))
    if abs(nearest - target) <= max_delta:
        return round(nearest, 3)
    return round(target, 3)


def _trim_hero_text(text: str) -> str:
    tokens = [t.strip() for t in (text or "").split() if t.strip()]
    return " ".join(tokens[:2])


def _pick_role_templates(
    *,
    allowed: list[str],
    language: str,
    caption_script: str,
    arc_type: str,
    source_category: str,
) -> tuple[str, str, str]:
    """Choose complementary (hook_tpl, body_tpl, climax_tpl) strictly from `allowed`."""
    non_depth = [tid for tid in allowed if not get_template(tid).style.has_depth_hero]
    pool = non_depth or allowed
    is_desi = (
        language in ("hi", "hinglish")
        or caption_script == "hinglish"
        or "podcast" in source_category.lower()
        or "comedy" in source_category.lower()
    )

    def _first_in(prefs: Sequence[str], fallback: str) -> str:
        for p in prefs:
            if p in pool:
                return p
        return fallback

    if is_desi:
        body_tpl = _first_in(["desi_podcast_pill", "ali_clean", "iman_editorial", "hormozi_punch"], pool[0])
        climax_tpl = _first_in(
            ["shamani_serif", "beast_pop", "hormozi_box", "hormozi_punch"],
            pool[-1],
        )
        hook_tpl = _first_in(
            ["hormozi_punch", "hormozi_box", "devin_glow", body_tpl],
            body_tpl,
        )
    elif arc_type in ("joke", "scene"):
        body_tpl = _first_in(["hormozi_punch", "desi_podcast_pill", "ali_clean"], pool[0])
        climax_tpl = _first_in(["beast_pop", "hormozi_box", "shamani_serif", "devin_glow"], pool[-1])
        hook_tpl = _first_in(["hormozi_box", "hormozi_punch", "beast_pop"], body_tpl)
    else:
        body_tpl = _first_in(["ali_clean", "iman_editorial", "desi_podcast_pill", "hormozi_punch"], pool[0])
        climax_tpl = _first_in(["shamani_serif", "hormozi_punch", "devin_glow", "hormozi_box"], pool[-1])
        hook_tpl = _first_in(["hormozi_punch", "devin_glow", "hormozi_box", body_tpl], body_tpl)

    # If user picked >=2 templates in auto_preferred, ensure climax differs from body when possible
    if climax_tpl == body_tpl and len(pool) > 1:
        climax_tpl = next((t for t in pool if t != body_tpl), body_tpl)
    return hook_tpl, body_tpl, climax_tpl


def _build_deterministic_fallback_plan(
    *,
    transcript_words: Sequence[CaptionWord],
    clip_metadata: dict[str, Any],
    shot_cuts: Sequence[float],
    has_headroom_portrait: bool,
    layout_type: str,
    allowed_template_ids: list[str],
    mode: str,
    clip_dur: float,
    depth_mode: str = "selective_burst",
) -> TemplateDirectorPlan:
    language = str(clip_metadata.get("language") or "en").lower()
    caption_script = str(clip_metadata.get("caption_script") or "original").lower()
    arc_type = str(clip_metadata.get("arc_type") or "insight").lower()
    source_category = str(clip_metadata.get("source_category") or "").lower()

    allowed_depth = [tid for tid in allowed_template_ids if get_template(tid).style.has_depth_hero]
    depth_eligible = bool(allowed_depth and has_headroom_portrait and layout_type != "SPLIT")

    hook_tpl, body_tpl, climax_tpl = _pick_role_templates(
        allowed=allowed_template_ids,
        language=language,
        caption_script=caption_script,
        arc_type=arc_type,
        source_category=source_category,
    )

    boundaries = sorted(set(list(shot_cuts or []) + _sentence_boundaries_from_words(transcript_words)))
    fg_segments: list[DirectorForegroundSegment] = []

    if clip_dur < 6.0 or len(allowed_template_ids) == 1:
        fg_segments.append(
            DirectorForegroundSegment(
                start_sec=0.0,
                end_sec=round(clip_dur, 3),
                template_id=body_tpl,
                role="body",
                reason="Unified style for short clip span",
            )
        )
    else:
        hook_end = _snap_to_boundary(min(3.6, clip_dur * 0.22), boundaries, max_delta=1.0)
        hook_end = max(1.5, min(clip_dur - 2.5, hook_end))
        climax_start = _snap_to_boundary(max(hook_end + 1.5, clip_dur * 0.72), boundaries, max_delta=1.5)
        climax_start = max(hook_end + 1.0, min(clip_dur - 1.2, climax_start))

        first_fg_tpl = allowed_depth[0] if depth_eligible else hook_tpl
        fg_segments.append(
            DirectorForegroundSegment(
                start_sec=0.0,
                end_sec=round(hook_end, 3),
                template_id=first_fg_tpl,
                variant="monument" if first_fg_tpl == "monument_kumar_depth" else None,
                role="hook",
                reason="Opening retention hook framing",
            )
        )
        fg_segments.append(
            DirectorForegroundSegment(
                start_sec=round(hook_end, 3),
                end_sec=round(climax_start, 3),
                template_id=body_tpl,
                variant="monument" if body_tpl == "monument_kumar_depth" else None,
                role="body",
                reason="Readable setup and storytelling pace",
            )
        )
        fg_segments.append(
            DirectorForegroundSegment(
                start_sec=round(climax_start, 3),
                end_sec=round(clip_dur, 3),
                template_id=climax_tpl,
                variant="kumar" if climax_tpl == "monument_kumar_depth" else None,
                role="climax",
                reason="High-contrast punchline/takeaway reveal",
            )
        )

    depth_beats: list[DirectorDepthBeat] = []
    if depth_eligible:
        d_tpl = allowed_depth[0]
        d_var = "monument" if d_tpl == "monument_kumar_depth" else None
        raw_hook = str(clip_metadata.get("on_screen_hook") or "").strip()
        if not raw_hook and transcript_words:
            emph = [w.word for w in transcript_words if w.emphasis]
            raw_hook = " ".join(emph[:2]) if emph else " ".join(w.word for w in transcript_words[:2])
        hero_txt = _trim_hero_text(raw_hook)
        if hero_txt and clip_dur >= 1.2:
            b_start = round(min(0.4, max(0.0, clip_dur * 0.05)), 3)
            b_end = round(min(clip_dur - 0.25, max(b_start + 0.8, 3.1)), 3)
            depth_beats.append(
                DirectorDepthBeat(
                    text=hero_txt,
                    start_sec=b_start,
                    end_sec=b_end,
                    template_id=d_tpl,
                    variant=d_var,
                    emphasis="hook",
                )
            )
        # Optional payoff depth beat for longer clips
        if clip_dur >= 18.0 and len(transcript_words) >= 6:
            tail_words = [w for w in transcript_words if w.start >= clip_dur * 0.65]
            emph_tail = [w for w in tail_words if w.emphasis] or tail_words
            if emph_tail:
                w0 = emph_tail[0]
                p_txt = _trim_hero_text(" ".join(w.word for w in emph_tail[:2]))
                p_start = round(max((depth_beats[-1].end_sec + 0.5) if depth_beats else 0.4, w0.start), 3)
                p_end = round(min(clip_dur - 0.25, p_start + 2.4), 3)
                if p_txt and p_end - p_start >= 0.6:
                    depth_beats.append(
                        DirectorDepthBeat(
                            text=p_txt,
                            start_sec=p_start,
                            end_sec=p_end,
                            template_id=d_tpl,
                            variant=d_var,
                            emphasis="punchline",
                        )
                    )

    cat_label = f"{language}_{arc_type}"
    return TemplateDirectorPlan(
        schema_version="1.0",
        mode=mode if mode in ("auto", "auto_preferred", "single") else "auto",  # type: ignore[arg-type]
        detected_category=cat_label,
        detected_tone="setup_to_punchline" if arc_type in ("joke", "story") else "insightful_conversational",
        reasoning_summary=(
            f"Balanced {body_tpl} baseline for clear pacing with {climax_tpl} on the payoff"
            + (f" and {allowed_depth[0]} behind-speaker bursts." if depth_beats else ".")
        ),
        body_template_id=body_tpl,
        foreground_segments=fg_segments,
        depth_beats=depth_beats,
    )


def _clean_truncate_text(text: str, max_chars: int = 320) -> str:
    """Truncate summary on clean sentence or word boundary without mid-word cutoffs."""
    cleaned = " ".join(str(text or "").split()).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    window = cleaned[:max_chars]
    # Prefer ending on a complete sentence when at least 45% of budget is used
    best_sent = -1
    for sep in (".", "!", "?", "।"):
        idx = window.rfind(sep)
        if idx >= int(max_chars * 0.45) and idx > best_sent:
            best_sent = idx
    if best_sent >= 0:
        return window[: best_sent + 1].strip()
    last_space = window.rfind(" ")
    if last_space > 0:
        trimmed = window[:last_space].rstrip(" ,;:-—–")
        if trimmed:
            return trimmed + "." if not trimmed.endswith((".", "!", "?", "।")) else trimmed
    return window.rstrip()


def _validate_and_repair_plan(
    raw_plan: dict[str, Any],
    *,
    fallback: TemplateDirectorPlan,
    allowed_template_ids: list[str],
    has_headroom_portrait: bool,
    layout_type: str,
    mode: str,
    clip_dur: float,
    depth_mode: str = "selective_burst",
) -> TemplateDirectorPlan:
    allowed_set = set(allowed_template_ids)
    allowed_depth = [tid for tid in allowed_template_ids if get_template(tid).style.has_depth_hero]
    depth_eligible = bool(allowed_depth and has_headroom_portrait and layout_type != "SPLIT")

    body_tpl = str(raw_plan.get("body_template_id") or "").strip()
    if body_tpl not in allowed_set:
        body_tpl = fallback.body_template_id

    raw_segs = raw_plan.get("foreground_segments") or []
    cleaned_segs: list[DirectorForegroundSegment] = []
    if isinstance(raw_segs, list):
        for seg in raw_segs:
            if not isinstance(seg, dict):
                continue
            try:
                s0 = max(0.0, min(clip_dur, float(seg.get("start_sec", 0.0))))
                s1 = max(0.0, min(clip_dur, float(seg.get("end_sec", 0.0))))
            except (TypeError, ValueError):
                continue
            if s1 - s0 < 0.25:
                continue
            tid = str(seg.get("template_id") or "").strip()
            if tid not in allowed_set:
                tid = body_tpl
            variant = seg.get("variant")
            if tid != "monument_kumar_depth":
                variant = None
            elif variant not in ("monument", "kumar"):
                variant = "monument"
            cleaned_segs.append(
                DirectorForegroundSegment(
                    start_sec=round(s0, 3),
                    end_sec=round(s1, 3),
                    template_id=tid,
                    variant=variant,
                    role=str(seg.get("role") or "body")[:32],
                    reason=str(seg.get("reason") or "")[:180],
                )
            )

    # Make foreground_segments strictly contiguous covering [0.0, clip_dur]
    if not cleaned_segs:
        cleaned_segs = list(fallback.foreground_segments)
    else:
        cleaned_segs.sort(key=lambda s: (s.start_sec, s.end_sec))
        repaired: list[DirectorForegroundSegment] = []
        cursor = 0.0
        for idx, seg in enumerate(cleaned_segs):
            start_s = cursor
            end_s = clip_dur if idx == len(cleaned_segs) - 1 else max(start_s, min(clip_dur, seg.end_sec))
            if end_s - start_s < 0.35:
                if idx == len(cleaned_segs) - 1 and repaired:
                    last = repaired[-1]
                    repaired[-1] = DirectorForegroundSegment(
                        start_sec=last.start_sec,
                        end_sec=round(clip_dur, 3),
                        template_id=last.template_id,
                        variant=last.variant,
                        role=last.role,
                        reason=last.reason,
                    )
                continue
            if repaired and repaired[-1].template_id == seg.template_id and repaired[-1].variant == seg.variant:
                prev = repaired[-1]
                repaired[-1] = DirectorForegroundSegment(
                    start_sec=prev.start_sec,
                    end_sec=round(end_s, 3),
                    template_id=prev.template_id,
                    variant=prev.variant,
                    role=prev.role,
                    reason=prev.reason,
                )
            else:
                repaired.append(
                    DirectorForegroundSegment(
                        start_sec=round(start_s, 3),
                        end_sec=round(end_s, 3),
                        template_id=seg.template_id,
                        variant=seg.variant,
                        role=seg.role,
                        reason=seg.reason,
                    )
                )
            cursor = end_s
        if repaired and repaired[-1].end_sec < clip_dur - 0.05:
            last = repaired[-1]
            repaired[-1] = DirectorForegroundSegment(
                start_sec=last.start_sec,
                end_sec=round(clip_dur, 3),
                template_id=last.template_id,
                variant=last.variant,
                role=last.role,
                reason=last.reason,
            )
        cleaned_segs = repaired or list(fallback.foreground_segments)

    # Validate & repair depth_beats
    cleaned_beats: list[DirectorDepthBeat] = []
    if depth_eligible:
        raw_beats = raw_plan.get("depth_beats") or []
        max_beats = 4
        max_total_depth_sec = clip_dur if depth_mode == "full_clip" else max(14.0, (clip_dur / 60.0) * 14.0)
        total_depth_sec = 0.0
        last_end = 0.0
        if isinstance(raw_beats, list):
            for b in raw_beats:
                if not isinstance(b, dict):
                    continue
                txt = _trim_hero_text(str(b.get("text") or ""))
                if not txt:
                    continue
                try:
                    bs = max(0.25, float(b.get("start_sec", 0.0)))
                    be = min(clip_dur - 0.25, float(b.get("end_sec", 0.0)))
                except (TypeError, ValueError):
                    continue
                bs = max(bs, last_end + 0.15) if last_end > 0 else bs
                if be - bs < 0.35:
                    continue
                dt = be - bs
                if depth_mode != "full_clip" and total_depth_sec + dt > max_total_depth_sec:
                    continue
                d_tid = str(b.get("template_id") or "").strip()
                if d_tid not in allowed_depth:
                    d_tid = allowed_depth[0]
                d_var = b.get("variant")
                if d_tid != "monument_kumar_depth":
                    d_var = None
                elif d_var not in ("monument", "kumar"):
                    d_var = "monument"
                emph = str(b.get("emphasis") or "hook").strip().lower()
                if emph not in ("hook", "punchline", "number"):
                    emph = "hook"
                cleaned_beats.append(
                    DirectorDepthBeat(
                        text=txt,
                        start_sec=round(bs, 3),
                        end_sec=round(be, 3),
                        template_id=d_tid,
                        variant=d_var,
                        emphasis=emph,  # type: ignore[arg-type]
                    )
                )
                last_end = be
                total_depth_sec += dt
                if len(cleaned_beats) >= max_beats:
                    break
        if not cleaned_beats and fallback.depth_beats:
            cleaned_beats = list(fallback.depth_beats)

    return TemplateDirectorPlan(
        schema_version="1.0",
        mode=mode if mode in ("auto", "auto_preferred", "single") else "auto",  # type: ignore[arg-type]
        detected_category=str(raw_plan.get("detected_category") or fallback.detected_category)[:64],
        detected_tone=str(raw_plan.get("detected_tone") or fallback.detected_tone)[:64],
        reasoning_summary=_clean_truncate_text(
            str(raw_plan.get("reasoning_summary") or fallback.reasoning_summary),
            max_chars=320,
        ),
        body_template_id=body_tpl,
        foreground_segments=cleaned_segs,
        depth_beats=cleaned_beats,
    )


async def plan_clip_templates(
    *,
    transcript_words: Sequence[CaptionWord],
    clip_metadata: dict[str, Any],
    shot_cuts: Sequence[float],
    has_headroom_portrait: bool,
    layout_type: str,
    allowed_template_ids: Sequence[str],
    mode: str = "auto",
    settings: Settings | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
    depth_mode: str = "selective_burst",
) -> TemplateDirectorPlan:
    """Plan a cohesive multi-template two-layer timeline using DeepSeek V4.1 Flash with safe deterministic fallback."""
    settings = settings or get_settings()
    allowed = [tid for tid in allowed_template_ids if tid in TEMPLATE_IDS]
    if not allowed:
        allowed = [DEFAULT_TEMPLATE_ID]

    clip_dur = float(clip_metadata.get("duration_sec") or 0.0)
    if clip_dur <= 0.0 and transcript_words:
        clip_dur = float(transcript_words[-1].end)
    clip_dur = max(1.0, clip_dur)

    fallback = _build_deterministic_fallback_plan(
        transcript_words=transcript_words,
        clip_metadata=clip_metadata,
        shot_cuts=shot_cuts,
        has_headroom_portrait=has_headroom_portrait,
        layout_type=layout_type,
        allowed_template_ids=allowed,
        mode=mode,
        clip_dur=clip_dur,
        depth_mode=depth_mode,
    )

    if len(allowed) == 1 and not get_template(allowed[0]).style.has_depth_hero:
        return fallback

    if not settings.openrouter_api_key and llm_transport is None:
        return fallback

    catalog_lines = []
    for tid in allowed:
        t = get_template(tid)
        catalog_lines.append(
            f"- {tid} ({t.name}): tier={t.tier}, depth_hero={t.style.has_depth_hero}, role={t.director_role or t.tagline}"
        )

    allowed_depth = [tid for tid in allowed if get_template(tid).style.has_depth_hero]
    depth_allowed_now = bool(allowed_depth and has_headroom_portrait and layout_type != "SPLIT")

    words_compact = " ".join(
        f"[{w.start:.1f}]{w.word}" if (i == 0 or i % 6 == 0 or w.word.endswith((".", "?", "!", "।"))) else w.word
        for i, w in enumerate(transcript_words[:220])
    )

    prompt = (
        "You are Clipu's AI Auto Director. Plan a cohesive 2-3 template motion-typography timeline for one vertical 9:16 clip.\n"
        f"Mode: {mode}\n"
        f"Clip Duration: {clip_dur:.2f}s | Layout: {layout_type} | Portrait Headroom Eligible: {has_headroom_portrait}\n"
        f"Language: {clip_metadata.get('language', 'en')} | Script: {clip_metadata.get('caption_script', 'original')} | "
        f"Arc: {clip_metadata.get('arc_type', 'insight')} | Category: {clip_metadata.get('source_category', '')}\n"
        f"Hook: {clip_metadata.get('on_screen_hook', '')}\n"
        f"Shot Cuts (sec): {list(shot_cuts)}\n"
        f"Allowed Templates (STRICTLY pick ONLY from these IDs):\n" + "\n".join(catalog_lines) + "\n\n"
        "Strict Two-Layer Rules:\n"
        "1. foreground_segments MUST cover 0.0 to Clip Duration contiguously (no gaps, no overlaps), snapping switches to sentence/shot boundaries, using 2-3 complementary styles max.\n"
        "2. Never switch templates mid-sentence.\n"
        f"3. depth_beats: {'EMPTY [] REQUIRED (not eligible)' if not depth_allowed_now else f'Include 1-3 short 1-2 word hero beats (max ~14s total) from {allowed_depth}. For monument_kumar_depth set variant to monument or kumar.'}\n"
        "4. Match beat text script to clip script (if Devanagari use Devanagari; if hinglish use Romanized Hinglish).\n"
        f"Transcript: {words_compact}\n\n"
        "Respond strictly as JSON matching:\n"
        '{"schema_version":"1.0","mode":"' + mode + '","detected_category":"...","detected_tone":"...",'
        '"reasoning_summary":"...","body_template_id":"<id>","foreground_segments":[{"start_sec":0.0,"end_sec":3.4,"template_id":"<id>","variant":null,"role":"hook","reason":"..."}],'
        '"depth_beats":[{"text":"...","start_sec":0.4,"end_sec":3.0,"template_id":"eclipse_depth","variant":null,"emphasis":"hook"}]}'
    )

    url = f"{settings.openrouter_base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.openrouter_api_key}",
        "Content-Type": "application/json",
    }
    body: dict[str, Any] = {
        "model": settings.openrouter_highlight_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 900,
        "response_format": {"type": "json_object"},
        "reasoning": {"effort": "none"},
    }
    client_kwargs: dict[str, Any] = {}
    if llm_transport is not None:
        client_kwargs["transport"] = llm_transport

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
            raw_plan = _extract_json_dict(content)
            return _validate_and_repair_plan(
                raw_plan,
                fallback=fallback,
                allowed_template_ids=allowed,
                has_headroom_portrait=has_headroom_portrait,
                layout_type=layout_type,
                mode=mode,
                clip_dur=clip_dur,
                depth_mode=depth_mode,
            )
    except Exception as exc:
        logger.warning("Auto Director LLM plan failed (%s); using deterministic fallback plan", exc)
        return fallback


async def apply_director_plan_to_manifest(
    *,
    manifest: ClipManifest,
    mode: str,
    allowed_template_ids: Sequence[str],
    settings: Settings | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    cost_accumulator: list[float] | None = None,
) -> TemplateDirectorPlan:
    """Plan and attach a Two-Layer Director Plan onto an existing ClipManifest."""
    clip_dur = max([s.end for s in manifest.shots], default=0.0)
    if clip_dur <= 0.0 and manifest.captions.words:
        clip_dur = float(manifest.captions.words[-1].end)
    shot_cuts = [round(s.start, 3) for s in manifest.shots[1:]]
    primary_layout = manifest.shots[0].layout if manifest.shots else "TRACK"

    plan = await plan_clip_templates(
        transcript_words=manifest.captions.words,
        clip_metadata={
            "language": manifest.language,
            "caption_script": manifest.captions.script,
            "arc_type": manifest.arc_type,
            "setup_summary": manifest.setup_summary,
            "payoff_summary": manifest.payoff_summary,
            "on_screen_hook": manifest.on_screen_hook or manifest.hook_title,
            "virality_reason": manifest.virality_reason,
            "duration_sec": clip_dur,
        },
        shot_cuts=shot_cuts,
        has_headroom_portrait=manifest.has_headroom_portrait,
        layout_type=primary_layout,
        allowed_template_ids=allowed_template_ids,
        mode=mode,
        settings=settings,
        llm_transport=llm_transport,
        cost_accumulator=cost_accumulator,
        depth_mode=manifest.depth_mode,
    )

    manifest.captions.template_mode = mode  # type: ignore[assignment]
    manifest.captions.template_plan = plan
    manifest.captions.template_id = plan.body_template_id
    if plan.depth_beats:
        manifest.depth_hero_beats = [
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
    else:
        # In Free Auto or non-portrait Auto, ensure no leftover depth beats trigger matting
        manifest.depth_hero_beats = []
    return plan
