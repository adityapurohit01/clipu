"""Zero-quota YouTube RSS Atom feed fetcher & channel handle/URL resolver."""

from __future__ import annotations

import asyncio
import logging
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from backend.discovery.types import RawVideoCandidate

logger = logging.getLogger(__name__)

ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "yt": "http://www.youtube.com/xml/schemas/2015",
    "media": "http://search.yahoo.com/mrss/",
}


def parse_youtube_rss_xml(
    xml_text: str,
    channel_id: str,
    channel_name: str,
    category: str,
    language_mode: str = "auto_cheap",
    channel_median_views: int = 50000,
    max_age_hours: float = 48.0,
    now: datetime | None = None,
) -> list[RawVideoCandidate]:
    """Parse YouTube channel Atom RSS XML into RawVideoCandidates within max_age_hours."""
    root = ET.fromstring(xml_text)
    ref_now = now or datetime.now(timezone.utc)
    cutoff = ref_now - timedelta(hours=max_age_hours)
    candidates: list[RawVideoCandidate] = []

    feed_title_el = root.find("atom:title", ATOM_NS)
    resolved_ch_name = (
        feed_title_el.text.strip()
        if feed_title_el is not None and feed_title_el.text
        else channel_name
    )

    for entry in root.findall("atom:entry", ATOM_NS):
        vid_el = entry.find("yt:videoId", ATOM_NS)
        ch_el = entry.find("yt:channelId", ATOM_NS)
        title_el = entry.find("atom:title", ATOM_NS)
        pub_el = entry.find("atom:published", ATOM_NS)
        if vid_el is None or not vid_el.text or title_el is None or not title_el.text:
            continue

        vid_id = vid_el.text.strip()
        ch_id = ch_el.text.strip() if (ch_el is not None and ch_el.text) else channel_id
        title = title_el.text.strip()

        published_at = ref_now
        if pub_el is not None and pub_el.text:
            try:
                published_at = datetime.fromisoformat(pub_el.text.strip().replace("Z", "+00:00"))
                if published_at.tzinfo is None:
                    published_at = published_at.replace(tzinfo=timezone.utc)
            except ValueError:
                published_at = ref_now

        if published_at < cutoff:
            continue

        thumb_url = f"https://i.ytimg.com/vi/{vid_id}/hqdefault.jpg"
        views = 0
        media_group = entry.find("media:group", ATOM_NS)
        if media_group is not None:
            thumb_el = media_group.find("media:thumbnail", ATOM_NS)
            if thumb_el is not None and thumb_el.attrib.get("url"):
                thumb_url = thumb_el.attrib["url"]
            comm_el = media_group.find("media:community", ATOM_NS)
            if comm_el is not None:
                stats_el = comm_el.find("media:statistics", ATOM_NS)
                if stats_el is not None and stats_el.attrib.get("views"):
                    try:
                        views = int(stats_el.attrib["views"])
                    except ValueError:
                        views = 0

        candidates.append(
            RawVideoCandidate(
                youtube_video_id=vid_id,
                channel_id=ch_id,
                channel_name=resolved_ch_name,
                category=category,
                title=title,
                published_at=published_at,
                thumbnail_url=thumb_url,
                view_count=views,
                language_mode=language_mode,
                channel_median_views=channel_median_views,
            )
        )
    return candidates


async def fetch_channel_rss(
    client: httpx.AsyncClient,
    channel: Any,
    semaphore: asyncio.Semaphore,
    max_age_hours: float = 48.0,
) -> list[RawVideoCandidate]:
    url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel.channel_id}"
    async with semaphore:
        try:
            resp = await client.get(url, timeout=15.0)
            if resp.status_code != 200:
                logger.warning("RSS HTTP %d for %s (%s)", resp.status_code, channel.name, channel.channel_id)
                return []
            return parse_youtube_rss_xml(
                xml_text=resp.text,
                channel_id=channel.channel_id,
                channel_name=channel.name,
                category=channel.category,
                language_mode=channel.language_mode,
                channel_median_views=channel.median_views,
                max_age_hours=max_age_hours,
            )
        except Exception as exc:
            logger.warning("RSS fetch failed for %s: %s", channel.channel_id, exc)
            return []


async def fetch_all_watched_channels_rss(
    channels: list[Any],
    max_age_hours: float = 48.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[RawVideoCandidate]:
    """Fetch YouTube RSS feeds concurrently for all enabled watched channels (zero API quota)."""
    enabled = [c for c in channels if getattr(c, "enabled", True)]
    if not enabled:
        return []

    sem = asyncio.Semaphore(6)
    kwargs: dict[str, Any] = {"follow_redirects": True}
    if transport is not None:
        kwargs["transport"] = transport

    async with httpx.AsyncClient(**kwargs) as client:
        batches = await asyncio.gather(
            *(fetch_channel_rss(client, ch, sem, max_age_hours=max_age_hours) for ch in enabled)
        )

    out: list[RawVideoCandidate] = []
    for batch in batches:
        out.extend(batch)
    return out


async def resolve_youtube_channel(
    handle_or_url: str,
    youtube_api_key: str = "",
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[str, str]:
    """Resolve a UC... ID, @handle, or YouTube channel URL into (channel_id, channel_name)."""
    raw = handle_or_url.strip()
    if re.fullmatch(r"UC[a-zA-Z0-9_-]{20,}", raw):
        return raw, raw

    m_uc = re.search(r"youtube\.com/channel/(UC[a-zA-Z0-9_-]{20,})", raw)
    if m_uc:
        return m_uc.group(1), m_uc.group(1)

    handle = raw
    m_handle = re.search(r"youtube\.com/(@[a-zA-Z0-9_.-]+)", raw)
    if m_handle:
        handle = m_handle.group(1)
    elif not raw.startswith("@") and not raw.startswith("http"):
        handle = f"@{raw}"

    kwargs: dict[str, Any] = {"follow_redirects": True}
    if transport is not None:
        kwargs["transport"] = transport

    # 1. Try YouTube Data API v3 channels.list(forHandle=...) if key configured
    if youtube_api_key and handle.startswith("@"):
        try:
            async with httpx.AsyncClient(**kwargs) as client:
                resp = await client.get(
                    "https://www.googleapis.com/youtube/v3/channels",
                    params={"part": "snippet", "forHandle": handle.lstrip("@"), "key": youtube_api_key},
                    timeout=15.0,
                )
                if resp.status_code == 200:
                    items = resp.json().get("items") or []
                    if items:
                        return items[0]["id"], items[0]["snippet"]["title"]
        except Exception as exc:
            logger.warning("YouTube API handle resolution failed (%s)", exc)

    # 2. Scrape channel page HTML meta tags (zero quota)
    page_url = raw if raw.startswith("http") else f"https://www.youtube.com/{handle}"
    try:
        async with httpx.AsyncClient(**kwargs) as client:
            resp = await client.get(
                page_url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
                timeout=15.0,
            )
            if resp.status_code == 200:
                html = resp.text
                cid_match = re.search(r'"externalId"\s*:\s*"(UC[a-zA-Z0-9_-]{20,})"', html)
                if not cid_match:
                    cid_match = re.search(r'itemprop="identifier"\s+content="(UC[a-zA-Z0-9_-]{20,})"', html)
                if not cid_match:
                    cid_match = re.search(r'channel_id=(UC[a-zA-Z0-9_-]{20,})', html)
                title_match = re.search(r'<meta\s+property="og:title"\s+content="([^"]+)"', html)
                if cid_match:
                    cid = cid_match.group(1)
                    name = title_match.group(1) if title_match else handle
                    return cid, name
    except Exception as exc:
        logger.warning("Channel HTML resolution failed (%s)", exc)

    raise ValueError(f"Could not resolve YouTube channel ID from: {handle_or_url}")
