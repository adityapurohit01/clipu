"""Quota-efficient YouTube Data API v3 discovery & 50-ID batch enrichment (with yt-dlp fallback)."""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from backend.discovery.types import RawVideoCandidate

logger = logging.getLogger(__name__)

YT_API_BASE = "https://www.googleapis.com/youtube/v3"

# At most 4 daily search.list calls for breaking comedy/vlog/podcast hits
DEFAULT_SEARCH_QUERIES: list[tuple[str, str, str]] = [
    ("comedy", "IN", "standup comedy OR comedy show OR Samay Raina OR Zakir Khan"),
    ("vlog", "IN", "daily vlog OR travel vlog India"),
    ("podcast", "IN", "podcast interview Hindi OR BeerBiceps OR Raj Shamani"),
    ("podcast", "US", "podcast interview highlights OR comedy podcast"),
]


def parse_iso8601_duration(iso_str: str | None) -> int:
    """Parse YouTube ISO 8601 duration like 'PT1H12M34S' or 'PT4M15S' into integer seconds."""
    if not iso_str:
        return 0
    m = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", iso_str.strip())
    if not m:
        return 0
    h = int(m.group(1) or 0)
    mins = int(m.group(2) or 0)
    secs = int(m.group(3) or 0)
    return h * 3600 + mins * 60 + secs


def _parse_yt_datetime(raw: str | None) -> datetime:
    if not raw:
        return datetime.now(timezone.utc)
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return datetime.now(timezone.utc)


async def fetch_gaming_most_popular(
    api_key: str,
    regions: list[str],
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[RawVideoCandidate]:
    """Fetch trending Gaming videos via videos.list(chart=mostPopular, videoCategoryId=20)."""
    if not api_key:
        return []
    kwargs: dict[str, Any] = {}
    if transport is not None:
        kwargs["transport"] = transport

    out: list[RawVideoCandidate] = []
    async with httpx.AsyncClient(**kwargs) as client:
        for reg in regions:
            reg_code = "US" if reg.upper() == "GLOBAL" else reg.upper()
            try:
                resp = await client.get(
                    f"{YT_API_BASE}/videos",
                    params={
                        "part": "snippet,contentDetails,statistics,liveStreamingDetails",
                        "chart": "mostPopular",
                        "videoCategoryId": "20",
                        "regionCode": reg_code,
                        "maxResults": 15,
                        "key": api_key,
                    },
                    timeout=15.0,
                )
                if resp.status_code != 200:
                    logger.warning("mostPopular Gaming failed (%s): %s", reg_code, resp.status_code)
                    continue
                for item in resp.json().get("items") or []:
                    cand = _item_to_candidate(item, category="gaming_stream")
                    if cand:
                        out.append(cand)
            except Exception as exc:
                logger.warning("Gaming mostPopular error (%s): %s", reg_code, exc)
    return out


async def fetch_breaking_search_hits(
    api_key: str,
    enabled_categories: list[str],
    enabled_regions: list[str],
    max_daily_queries: int = 4,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[tuple[str, str]]:
    """Run up to max_daily_queries (<=4) search.list calls for breaking hits, returning [(video_id, category)]."""
    if not api_key:
        return []

    hard_cap = min(4, max(0, max_daily_queries))
    published_after = (datetime.now(timezone.utc) - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%SZ")

    planned: list[tuple[str, str, str]] = []
    for cat, reg, query in DEFAULT_SEARCH_QUERIES:
        if cat in enabled_categories and (reg in enabled_regions or "GLOBAL" in enabled_regions):
            planned.append((cat, reg, query))
        if len(planned) >= hard_cap:
            break

    if not planned:
        return []

    kwargs: dict[str, Any] = {}
    if transport is not None:
        kwargs["transport"] = transport

    found: list[tuple[str, str]] = []
    async with httpx.AsyncClient(**kwargs) as client:
        for cat, reg, query in planned[:hard_cap]:
            try:
                resp = await client.get(
                    f"{YT_API_BASE}/search",
                    params={
                        "part": "id",
                        "type": "video",
                        "order": "viewCount",
                        "publishedAfter": published_after,
                        "regionCode": "US" if reg == "GLOBAL" else reg,
                        "q": query,
                        "maxResults": 10,
                        "key": api_key,
                    },
                    timeout=15.0,
                )
                if resp.status_code != 200:
                    logger.warning("search.list failed (%s): %s", query, resp.status_code)
                    continue
                for item in resp.json().get("items") or []:
                    vid = (item.get("id") or {}).get("videoId")
                    if vid:
                        found.append((vid, cat))
            except Exception as exc:
                logger.warning("search.list error (%s): %s", query, exc)
    return found


def _item_to_candidate(
    item: dict[str, Any],
    category: str = "comedy",
    existing: RawVideoCandidate | None = None,
) -> RawVideoCandidate | None:
    vid = str(item.get("id", ""))
    if not vid:
        return None
    snippet = item.get("snippet") or {}
    details = item.get("contentDetails") or {}
    stats = item.get("statistics") or {}
    live_details = item.get("liveStreamingDetails")

    thumbs = snippet.get("thumbnails") or {}
    thumb_url = (
        (thumbs.get("high") or thumbs.get("medium") or thumbs.get("default") or {}).get("url")
        or (existing.thumbnail_url if existing else f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg")
    )

    live_state = str(snippet.get("liveBroadcastContent", "none"))
    if live_state == "none" and isinstance(live_details, dict):
        if live_details.get("actualStartTime") and not live_details.get("actualEndTime"):
            live_state = "live"

    return RawVideoCandidate(
        youtube_video_id=vid,
        channel_id=str(snippet.get("channelId") or (existing.channel_id if existing else "")),
        channel_name=str(snippet.get("channelTitle") or (existing.channel_name if existing else "")),
        category=existing.category if existing else category,
        title=str(snippet.get("title") or (existing.title if existing else "")),
        published_at=_parse_yt_datetime(snippet.get("publishedAt"))
        if snippet.get("publishedAt")
        else (existing.published_at if existing else datetime.now(timezone.utc)),
        thumbnail_url=thumb_url,
        duration_sec=parse_iso8601_duration(details.get("duration")),
        view_count=int(stats.get("viewCount") or (existing.view_count if existing else 0)),
        like_count=int(stats.get("likeCount") or 0),
        comment_count=int(stats.get("commentCount") or 0),
        category_id=str(snippet.get("categoryId") or ""),
        live_broadcast_content=live_state,
        tags=list(snippet.get("tags") or []),
        language_mode=existing.language_mode if existing else "auto_cheap",
        channel_median_views=existing.channel_median_views if existing else 50000,
    )


async def enrich_videos_batch(
    candidates: list[RawVideoCandidate],
    api_key: str = "",
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[RawVideoCandidate]:
    """Batch-enrich candidates up to 50 IDs per videos.list call (1 quota unit), with yt-dlp fallback."""
    if not candidates:
        return []

    by_id: dict[str, RawVideoCandidate] = {c.youtube_video_id: c for c in candidates}

    if api_key:
        kwargs: dict[str, Any] = {}
        if transport is not None:
            kwargs["transport"] = transport

        ids = list(by_id.keys())
        enriched: list[RawVideoCandidate] = []
        async with httpx.AsyncClient(**kwargs) as client:
            for start_idx in range(0, len(ids), 50):
                batch_ids = ids[start_idx : start_idx + 50]
                try:
                    resp = await client.get(
                        f"{YT_API_BASE}/videos",
                        params={
                            "part": "snippet,contentDetails,statistics,liveStreamingDetails",
                            "id": ",".join(batch_ids),
                            "key": api_key,
                        },
                        timeout=20.0,
                    )
                    if resp.status_code != 200:
                        logger.warning("videos.list batch failed: HTTP %d", resp.status_code)
                        for vid in batch_ids:
                            enriched.append(by_id[vid])
                        continue
                    returned_ids: set[str] = set()
                    for item in resp.json().get("items") or []:
                        vid = str(item.get("id", ""))
                        if vid in by_id:
                            cand = _item_to_candidate(item, existing=by_id[vid])
                            if cand:
                                enriched.append(cand)
                                returned_ids.add(vid)
                    for vid in batch_ids:
                        if vid not in returned_ids:
                            enriched.append(by_id[vid])
                except Exception as exc:
                    logger.warning("videos.list batch error: %s", exc)
                    for vid in batch_ids:
                        enriched.append(by_id[vid])
        return enriched

    # Zero-API-key fallback: enrich via yt-dlp extract_info(download=False)
    return await asyncio.to_thread(_enrich_via_ytdlp, list(by_id.values()))


def _enrich_one_via_ytdlp(cand: RawVideoCandidate, ydl_opts: dict[str, Any]) -> tuple[RawVideoCandidate, str | None]:
    import yt_dlp
    from backend.utils.ytdlp_config import (
        format_ytdlp_actionable_error,
        is_ytdlp_bot_or_runtime_error,
    )

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(
                f"https://www.youtube.com/watch?v={cand.youtube_video_id}",
                download=False,
            )
            if info:
                cand.duration_sec = int(info.get("duration") or cand.duration_sec or 0)
                cand.view_count = int(info.get("view_count") or cand.view_count or 0)
                cand.like_count = int(info.get("like_count") or cand.like_count or 0)
                cand.comment_count = int(info.get("comment_count") or cand.comment_count or 0)
                cand.live_broadcast_content = "live" if info.get("is_live") else "none"
                cats = info.get("categories") or []
                if cats and any("music" in str(c).lower() for c in cats):
                    cand.category_id = "10"
                cand.tags = list(info.get("tags") or [])
        return cand, None
    except Exception as exc:
        err_str = str(exc)
        if is_ytdlp_bot_or_runtime_error(err_str):
            return cand, format_ytdlp_actionable_error(err_str)
        low = err_str.lower()
        if "confirm your age" in low or "members-only" in low or "private video" in low or "unavailable" in low:
            cand.live_broadcast_content = "unavailable"
        logger.debug("yt-dlp metadata enrich skipped for %s: %s", cand.youtube_video_id, exc)
        return cand, None


def _enrich_via_ytdlp(candidates: list[RawVideoCandidate]) -> list[RawVideoCandidate]:
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from backend.utils.ytdlp_config import build_ytdlp_opts

    try:
        import yt_dlp  # noqa: F401
    except ImportError:
        return candidates

    ydl_opts = build_ytdlp_opts(
        base_opts={
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "socket_timeout": 6,
            "retries": 1,
            "extract_flat": False,
            "extractor_args": {
                "youtube": {"skip": ["dash", "hls", "translated_subs"]},
            },
        }
    )
    ydl_opts["sleep_interval_requests"] = 0

    if not candidates:
        return []

    first_cand, bot_err = _enrich_one_via_ytdlp(candidates[0], ydl_opts)
    if bot_err:
        logger.warning("Aborting yt-dlp discovery enrich immediately on bot/runtime guard: %s", bot_err)
        return candidates
    if len(candidates) == 1:
        return [first_cand]

    ordered: list[RawVideoCandidate | None] = [None] * len(candidates)
    ordered[0] = first_cand
    with ThreadPoolExecutor(max_workers=5) as pool:
        future_map = {
            pool.submit(_enrich_one_via_ytdlp, cand, ydl_opts): idx
            for idx, cand in enumerate(candidates[1:], start=1)
        }
        bot_aborted = False
        for fut in as_completed(future_map):
            idx = future_map[fut]
            cand, bot_err = fut.result()
            ordered[idx] = cand
            if bot_err and not bot_aborted:
                bot_aborted = True
                logger.warning("Aborting yt-dlp discovery enrich immediately on bot/runtime guard: %s", bot_err)
                for f in future_map:
                    f.cancel()
                break

    return [ordered[i] if ordered[i] is not None else candidates[i] for i in range(len(candidates))]
