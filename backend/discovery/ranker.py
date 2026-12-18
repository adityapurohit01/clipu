"""Pre-filters, hard no-repeat deduplication, velocity/outlier scoring, DeepSeek filter & diversity."""

from __future__ import annotations

import difflib
import json
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

import httpx

from backend.config import Settings, get_settings
from backend.discovery.types import RawVideoCandidate

logger = logging.getLogger(__name__)

COMPILATION_RE = re.compile(r"(best moments|compilation|highlights|#\w*shorts)", re.IGNORECASE)
NON_ALNUM_RE = re.compile(r"[^a-z0-9\u0900-\u097f\s]+")

BLOCKED_STATUSES = {"QUEUED", "PROCESSING", "COMPLETED", "SKIPPED"}


def normalize_title(title: str) -> str:
    lowered = title.lower().strip()
    cleaned = NON_ALNUM_RE.sub(" ", lowered)
    return " ".join(cleaned.split())


def passes_prefilters(cand: RawVideoCandidate, max_age_hours: float = 48.0) -> tuple[bool, str]:
    """Hard-reject Shorts (<180s or #shorts), Music (categoryId=10), live streams, and compilations."""
    if cand.duration_sec > 0 and cand.duration_sec < 180:
        return False, "short_under_180s"
    if cand.category_id == "10":
        return False, "music_category_10"
    if cand.live_broadcast_content in ("live", "unavailable"):
        return False, "ongoing_livestream_or_unavailable"
    if COMPILATION_RE.search(cand.title) or any("#shorts" in t.lower() for t in cand.tags):
        return False, "compilation_or_shorts_tag"
    if cand.age_hours() > max_age_hours:
        return False, "older_than_48h"
    return True, "ok"


def filter_non_duplicates(
    candidates: Sequence[RawVideoCandidate],
    existing_records: Sequence[Any],
    now: datetime | None = None,
) -> list[RawVideoCandidate]:
    """Enforce zero repeats: reject processed youtube_video_ids & 14-day near-duplicate titles."""
    ref_now = now or datetime.now(timezone.utc)
    cutoff_14d = ref_now - timedelta(days=14)

    blocked_ids: set[str] = set()
    recent_channel_titles: dict[str, list[str]] = {}

    for rec in existing_records:
        vid_id = getattr(rec, "youtube_video_id", "")
        status = getattr(rec, "status", "")
        ch_id = getattr(rec, "channel_id", "")
        norm_t = getattr(rec, "normalized_title", "") or normalize_title(getattr(rec, "title", ""))
        disc_at = getattr(rec, "discovered_at", None)

        if status in BLOCKED_STATUSES and vid_id:
            blocked_ids.add(vid_id)

        if ch_id and norm_t and disc_at is not None:
            dt = disc_at if disc_at.tzinfo else disc_at.replace(tzinfo=timezone.utc)
            if dt >= cutoff_14d and status in BLOCKED_STATUSES:
                recent_channel_titles.setdefault(ch_id, []).append(norm_t)

    kept: list[RawVideoCandidate] = []
    seen_batch_ids: set[str] = set()
    seen_batch_titles: dict[str, list[str]] = {}

    for cand in candidates:
        if cand.youtube_video_id in blocked_ids or cand.youtube_video_id in seen_batch_ids:
            continue

        cand_norm = normalize_title(cand.title)
        is_near_dup = False
        for prev_norm in recent_channel_titles.get(cand.channel_id, []) + seen_batch_titles.get(
            cand.channel_id, []
        ):
            if difflib.SequenceMatcher(None, cand_norm, prev_norm).ratio() >= 0.85:
                is_near_dup = True
                break
        if is_near_dup:
            continue

        seen_batch_ids.add(cand.youtube_video_id)
        seen_batch_titles.setdefault(cand.channel_id, []).append(cand_norm)
        kept.append(cand)

    return kept


def compute_trend_score(cand: RawVideoCandidate, now: datetime | None = None) -> float:
    """Compute velocity * clamped outlier multiplier * engagement boost."""
    age_h = max(cand.age_hours(now), 1.0)
    views = max(cand.view_count, 0)
    velocity = views / age_h

    raw_outlier = views / max(cand.channel_median_views, 10000)
    outlier = max(0.5, min(4.0, raw_outlier))

    engagement_ratio = (cand.like_count + 3 * cand.comment_count) / max(views, 1)
    engagement_mult = 1.0 + 10.0 * engagement_ratio

    score = velocity * outlier * engagement_mult
    cand.velocity_per_hr = round(velocity, 2)
    cand.outlier_multiplier = round(outlier, 2)
    cand.trend_score = round(score, 2)
    return cand.trend_score


def select_diverse_top_n(
    ranked: Sequence[RawVideoCandidate],
    limit: int = 5,
    enabled_categories: Sequence[str] | None = None,
) -> list[RawVideoCandidate]:
    """Enforce max 1 video per channel_id per day and round-robin diversity across categories."""
    cats = list(enabled_categories or ["comedy", "vlog", "gaming_stream", "podcast"])
    buckets: dict[str, list[RawVideoCandidate]] = {c: [] for c in cats}
    other_bucket: list[RawVideoCandidate] = []

    for cand in sorted(ranked, key=lambda c: c.trend_score, reverse=True):
        if cand.category in buckets:
            buckets[cand.category].append(cand)
        else:
            other_bucket.append(cand)

    selected: list[RawVideoCandidate] = []
    used_channels: set[str] = set()

    # Round-robin across enabled categories first
    while len(selected) < limit:
        progressed = False
        for cat in cats:
            if len(selected) >= limit:
                break
            queue = buckets[cat]
            while queue:
                cand = queue.pop(0)
                if cand.channel_id in used_channels:
                    continue
                used_channels.add(cand.channel_id)
                selected.append(cand)
                progressed = True
                break
        if not progressed:
            break

    # Fill any remaining slots up to limit respecting 1 video per channel_id
    if len(selected) < limit:
        leftovers = sorted(
            [c for q in buckets.values() for c in q] + other_bucket,
            key=lambda c: c.trend_score,
            reverse=True,
        )
        for cand in leftovers:
            if len(selected) >= limit:
                break
            if cand.channel_id in used_channels:
                continue
            used_channels.add(cand.channel_id)
            selected.append(cand)

    return selected


async def llm_filter_and_pick_top_n(
    top_candidates: Sequence[RawVideoCandidate],
    limit: int = 5,
    enabled_categories: Sequence[str] | None = None,
    settings: Settings | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
) -> list[RawVideoCandidate]:
    """Send top 15 candidates to deepseek/deepseek-v4.1-flash to reject trailers/announcements & pick Top N."""
    if not top_candidates:
        return []

    settings = settings or get_settings()
    top_15 = list(sorted(top_candidates, key=lambda c: c.trend_score, reverse=True)[:15])

    if not settings.openrouter_api_key and llm_transport is None:
        return select_diverse_top_n(top_15, limit=limit, enabled_categories=enabled_categories)

    summary_items = [
        {
            "youtube_video_id": c.youtube_video_id,
            "title": c.title,
            "channel": c.channel_name,
            "category": c.category,
            "duration_min": round(c.duration_sec / 60.0, 1),
            "trend_score": c.trend_score,
            "outlier_x": c.outlier_multiplier,
        }
        for c in top_15
    ]

    prompt = (
        "You are a viral short-form video curator selecting long-form YouTube videos to clip into Shorts/Reels. "
        "Reject trailers, product announcements, teasers, or unclippable music/promo announcements. "
        f"Keep the best clippable comedy, vlog, gaming stream, and podcast videos for up to {limit} picks "
        "(respecting category diversity and max 1 video per channel).\n"
        "Respond strictly as JSON:\n"
        '{"selected": [{"youtube_video_id": str, "keep": bool, "reason": str}]}'
    )

    kwargs: dict[str, Any] = {}
    if llm_transport is not None:
        kwargs["transport"] = llm_transport

    try:
        async with httpx.AsyncClient(**kwargs) as client:
            resp = await client.post(
                f"{settings.openrouter_base_url.rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {settings.openrouter_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": settings.openrouter_highlight_model,
                    "messages": [
                        {"role": "system", "content": prompt},
                        {"role": "user", "content": json.dumps(summary_items)},
                    ],
                    "temperature": 0.1,
                    "max_tokens": 700,
                    "response_format": {"type": "json_object"},
                    "reasoning": {"effort": "none"},
                },
                timeout=45.0,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"].get("content") or "{}"
            parsed = json.loads(content)
            decisions = {
                str(item.get("youtube_video_id")): item
                for item in parsed.get("selected", [])
                if item.get("youtube_video_id")
            }

            filtered: list[RawVideoCandidate] = []
            for cand in top_15:
                dec = decisions.get(cand.youtube_video_id)
                if dec is None:
                    filtered.append(cand)
                    continue
                if dec.get("keep", True):
                    cand.llm_clippability_reason = str(dec.get("reason", ""))
                    filtered.append(cand)

            if filtered:
                return select_diverse_top_n(
                    filtered, limit=limit, enabled_categories=enabled_categories
                )
    except Exception as exc:
        logger.warning("Autopilot LLM clippability check failed (%s); using heuristic ranking", exc)

    return select_diverse_top_n(top_15, limit=limit, enabled_categories=enabled_categories)
