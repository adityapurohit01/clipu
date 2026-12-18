"""APScheduler daily Autopilot service & scan orchestrator."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

import httpx
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from sqlalchemy import select

from backend.config import get_settings
from backend.database import JobRecord, get_session_factory
from backend.discovery.rss_fetcher import fetch_all_watched_channels_rss
from backend.discovery.ranker import (
    compute_trend_score,
    filter_non_duplicates,
    llm_filter_and_pick_top_n,
    normalize_title,
    passes_prefilters,
)
from backend.discovery.types import RawVideoCandidate
from backend.discovery.youtube_api import (
    enrich_videos_batch,
    fetch_breaking_search_hits,
    fetch_gaming_most_popular,
)
from backend.job_runner import get_job_runner
from backend.models.base import DEV_USER_ID
from backend.models.discovery import (
    AutopilotConfigRecord,
    DiscoveredVideoRecord,
    WatchedChannelRecord,
)

logger = logging.getLogger(__name__)


async def queue_discovered_video_into_clipforge(
    video: DiscoveredVideoRecord,
    language_mode: str = "auto_cheap",
) -> str:
    """Create a ClipForge JobRecord for a discovered video and enqueue it sequentially."""
    factory = get_session_factory()
    job_id = f"job_ap_{uuid.uuid4().hex[:8]}"
    yt_url = f"https://www.youtube.com/watch?v={video.youtube_video_id}"

    async with factory() as session:
        job = JobRecord(
            id=job_id,
            user_id=DEV_USER_ID,
            source_type="url",
            source_value=yt_url,
            original_filename=f"[Autopilot] {video.title[:180]}",
            target_clips=5,
            pacing_mode="auto_complete",
            stt_mode=language_mode or "auto_cheap",
            caption_preset="hormozi_yellow",
            caption_script="original",
            enable_hook_reordering=False,
            enable_silence_trimming=False,
        )
        session.add(job)
        db_vid = await session.get(DiscoveredVideoRecord, video.id)
        if db_vid:
            db_vid.status = "QUEUED"
            db_vid.clipforge_job_id = job_id
        await session.commit()

    await get_job_runner().enqueue(job_id)
    return job_id


class AutopilotService:
    """Manages APScheduler daily discovery cron & on-demand scans."""

    JOB_KEY = "clipforge_daily_autopilot"

    def __init__(self) -> None:
        self._scheduler = AsyncIOScheduler()
        self._started = False
        self._bg_scan_task: asyncio.Task[Any] | None = None
        self._bg_scan_stage: str = ""
        self._bg_scan_error: str | None = None
        self._bg_scan_result: dict[str, Any] | None = None
        self._bg_scan_updated_at: datetime | None = None

    def get_background_dry_run_status(self) -> dict[str, Any]:
        scanning = self._bg_scan_task is not None and not self._bg_scan_task.done()
        return {
            "scanning": scanning,
            "progress_msg": self._bg_scan_stage if scanning else "",
            "error": self._bg_scan_error,
            "updated_at": self._bg_scan_updated_at,
            "result": self._bg_scan_result,
        }

    def dismiss_background_dry_run_result(self) -> None:
        if self._bg_scan_task is None or self._bg_scan_task.done():
            self._bg_scan_stage = ""
            self._bg_scan_result = None
            self._bg_scan_error = None
            self._bg_scan_updated_at = None

    def start_background_dry_run_scan(self) -> dict[str, Any]:
        if self._bg_scan_task is not None and not self._bg_scan_task.done():
            return self.get_background_dry_run_status()

        self._bg_scan_error = None
        self._bg_scan_stage = "Fetching YouTube channel feeds…"

        async def _runner() -> None:
            try:
                summary = await self.run_discovery_scan(dry_run=True)
                self._bg_scan_result = summary
                self._bg_scan_stage = ""
                self._bg_scan_updated_at = datetime.now(timezone.utc)
            except Exception as exc:
                logger.exception("Background trending discovery scan failed: %s", exc)
                self._bg_scan_error = str(exc) or "Trending YouTube scan failed"
                self._bg_scan_stage = ""
                self._bg_scan_updated_at = datetime.now(timezone.utc)

        self._bg_scan_task = asyncio.create_task(_runner())
        return self.get_background_dry_run_status()

    async def start(self) -> None:
        if not get_settings().is_personal_autopilot_enabled:
            logger.info("Personal Autopilot disabled (ENABLE_PERSONAL_AUTOPILOT=false); APScheduler cron not registered.")
            return
        if self._started:
            return
        self._scheduler.start()
        self._started = True
        await self.sync_schedule_from_db()

    async def stop(self) -> None:
        if self._started:
            self._scheduler.shutdown(wait=False)
            self._started = False

    async def sync_schedule_from_db(self) -> None:
        existing = self._scheduler.get_job(self.JOB_KEY) if self._started else None
        if not get_settings().is_personal_autopilot_enabled:
            if existing:
                existing.remove()
            return
        factory = get_session_factory()
        async with factory() as session:
            cfg = await session.get(AutopilotConfigRecord, 1)
            if cfg is None:
                cfg = AutopilotConfigRecord(id=1)
                session.add(cfg)
                await session.commit()
            enabled = cfg.autopilot_enabled
            hour = cfg.schedule_hour
            minute = cfg.schedule_minute

        existing = self._scheduler.get_job(self.JOB_KEY)
        if existing:
            existing.remove()

        if enabled:
            self._scheduler.add_job(
                self.run_discovery_scan,
                trigger=CronTrigger(hour=hour, minute=minute),
                id=self.JOB_KEY,
                replace_existing=True,
                kwargs={"dry_run": None},
            )
            logger.info("Autopilot daily cron scheduled at %02d:%02d local time", hour, minute)
        else:
            logger.info("Autopilot daily cron disabled")

    async def run_discovery_scan(
        self,
        dry_run: bool | None = None,
        rss_transport: httpx.AsyncBaseTransport | None = None,
        yt_transport: httpx.AsyncBaseTransport | None = None,
        llm_transport: httpx.AsyncBaseTransport | None = None,
    ) -> dict[str, Any]:
        """Run hybrid RSS + YouTube API discovery, dedup, score, LLM filter, and optionally queue Top N."""
        settings = get_settings()
        factory = get_session_factory()

        async with factory() as session:
            cfg = await session.get(AutopilotConfigRecord, 1)
            if cfg is None:
                cfg = AutopilotConfigRecord(id=1)
                session.add(cfg)
                await session.commit()

            enabled_cats: list[str] = json.loads(cfg.enabled_categories_json or "[]")
            enabled_regs: list[str] = json.loads(cfg.enabled_regions_json or "[]")
            daily_limit = max(1, min(15, cfg.daily_limit))
            should_auto_queue = cfg.auto_queue if dry_run is None else (not dry_run)

            all_channels = (await session.execute(select(WatchedChannelRecord))).scalars().all()
            channels = [
                ch
                for ch in all_channels
                if ch.enabled
                and (not enabled_cats or ch.category in enabled_cats)
                and (not enabled_regs or ch.region in enabled_regs or ch.region == "GLOBAL")
            ]
            channel_lang_map = {ch.channel_id: ch.language_mode for ch in all_channels}
            existing_videos = (await session.execute(select(DiscoveredVideoRecord))).scalars().all()

        # 1. Zero-quota RSS fetch (48h for automated daily cron; 7d window for on-demand Top 5 picker so all categories stay rich)
        self._bg_scan_stage = f"Fetching RSS feeds from {len(channels)} channels…"
        effective_max_age_hours = 168.0 if (not should_auto_queue and yt_transport is None and rss_transport is None) else 48.0
        rss_cands = await fetch_all_watched_channels_rss(
            channels,
            max_age_hours=effective_max_age_hours,
            transport=rss_transport,
        )

        # 2. Quota-efficient YouTube Data API v3 discovery (if YOUTUBE_API_KEY configured)
        merged_by_id: dict[str, RawVideoCandidate] = {c.youtube_video_id: c for c in rss_cands}
        if settings.youtube_api_key or yt_transport is not None:
            if not enabled_cats or "gaming_stream" in enabled_cats:
                gaming_hits = await fetch_gaming_most_popular(
                    settings.youtube_api_key,
                    enabled_regs or ["IN", "US"],
                    transport=yt_transport,
                )
                for g in gaming_hits:
                    merged_by_id.setdefault(g.youtube_video_id, g)

            search_hits = await fetch_breaking_search_hits(
                settings.youtube_api_key,
                enabled_cats or ["comedy", "vlog", "podcast"],
                enabled_regs or ["IN", "US"],
                max_daily_queries=4,
                transport=yt_transport,
            )
            for vid_id, cat in search_hits:
                if vid_id not in merged_by_id:
                    merged_by_id[vid_id] = RawVideoCandidate(
                        youtube_video_id=vid_id,
                        channel_id="",
                        channel_name="",
                        category=cat,
                        title="",
                        published_at=datetime.now(timezone.utc),
                    )

        # 3. Pre-trim obvious Shorts/duplicates before slow yt-dlp fallback when no YouTube Data API key is configured
        to_enrich = list(merged_by_id.values())
        if not settings.youtube_api_key and yt_transport is None and len(to_enrich) > 15:
            prelim_ok: list[RawVideoCandidate] = []
            for cand in to_enrich:
                if enabled_cats and cand.category not in enabled_cats:
                    continue
                ok, _ = passes_prefilters(cand, max_age_hours=effective_max_age_hours)
                if ok:
                    compute_trend_score(cand)
                    prelim_ok.append(cand)
            prelim_ok = filter_non_duplicates(prelim_ok, existing_videos)
            # Round-robin across categories & cap max 2/channel so Shorts-heavy channels never crowd out others
            by_cat: dict[str, list[RawVideoCandidate]] = {}
            for cand in sorted(prelim_ok, key=lambda c: c.trend_score, reverse=True):
                by_cat.setdefault(cand.category, []).append(cand)
            per_ch_counts: dict[str, int] = {}
            capped: list[RawVideoCandidate] = []
            cat_keys = list(by_cat.keys())
            while cat_keys and len(capped) < 20:
                next_keys: list[str] = []
                for cat in cat_keys:
                    bucket = by_cat[cat]
                    picked_one = False
                    while bucket and not picked_one:
                        cand = bucket.pop(0)
                        if per_ch_counts.get(cand.channel_id, 0) >= 2:
                            continue
                        per_ch_counts[cand.channel_id] = per_ch_counts.get(cand.channel_id, 0) + 1
                        capped.append(cand)
                        picked_one = True
                    if bucket and len(capped) < 20:
                        next_keys.append(cat)
                cat_keys = next_keys
            to_enrich = capped

        self._bg_scan_stage = f"Checking metadata & durations for {len(to_enrich)} candidates…"
        enriched = await enrich_videos_batch(
            to_enrich,
            api_key=settings.youtube_api_key,
            transport=yt_transport,
        )

        # 4. Pre-filters (Shorts, Music, Live, Compilations)
        prefiltered: list[RawVideoCandidate] = []
        for cand in enriched:
            if enabled_cats and cand.category not in enabled_cats:
                continue
            ok, _reason = passes_prefilters(cand, max_age_hours=effective_max_age_hours)
            if ok:
                compute_trend_score(cand)
                prefiltered.append(cand)

        # 5. Hard No-Repeat Deduplication (ID + 14-day near-duplicate title check)
        fresh = filter_non_duplicates(prefiltered, existing_videos)

        # 6. DeepSeek v4.1-flash clippability filter + max 1/channel/day + category diversity
        self._bg_scan_stage = f"Ranking Top {daily_limit} clippable picks with AI…"
        winners = await llm_filter_and_pick_top_n(
            fresh,
            limit=daily_limit,
            enabled_categories=enabled_cats,
            settings=settings,
            llm_transport=llm_transport,
        )

        # 7. Persist into discovered_videos & enqueue if should_auto_queue
        saved_records: list[DiscoveredVideoRecord] = []
        async with factory() as session:
            cfg = await session.get(AutopilotConfigRecord, 1)
            if cfg:
                cfg.last_scan_at = datetime.now(timezone.utc)

            for w in winners:
                existing = (
                    await session.execute(
                        select(DiscoveredVideoRecord).where(
                            DiscoveredVideoRecord.youtube_video_id == w.youtube_video_id
                        )
                    )
                ).scalar_one_or_none()

                if existing is not None:
                    # Update candidate stats without duplicating row or overriding processed status
                    if existing.status == "CANDIDATE":
                        existing.view_count = w.view_count
                        existing.like_count = w.like_count
                        existing.comment_count = w.comment_count
                        existing.velocity_per_hr = w.velocity_per_hr
                        existing.outlier_multiplier = w.outlier_multiplier
                        existing.trend_score = w.trend_score
                        existing.llm_clippability_reason = w.llm_clippability_reason
                    saved_records.append(existing)
                    continue

                rec = DiscoveredVideoRecord(
                    youtube_video_id=w.youtube_video_id,
                    channel_id=w.channel_id,
                    channel_name=w.channel_name,
                    category=w.category,
                    title=w.title,
                    normalized_title=normalize_title(w.title),
                    thumbnail_url=w.thumbnail_url,
                    published_at=w.published_at,
                    duration_sec=w.duration_sec,
                    view_count=w.view_count,
                    like_count=w.like_count,
                    comment_count=w.comment_count,
                    velocity_per_hr=w.velocity_per_hr,
                    outlier_multiplier=w.outlier_multiplier,
                    trend_score=w.trend_score,
                    llm_clippability_reason=w.llm_clippability_reason,
                    status="CANDIDATE",
                )
                session.add(rec)
                saved_records.append(rec)
            await session.commit()
            for rec in saved_records:
                await session.refresh(rec)

        queued_job_ids: list[str] = []
        if should_auto_queue:
            for rec in saved_records:
                if rec.status == "CANDIDATE":
                    lang_mode = channel_lang_map.get(rec.channel_id, "auto_cheap")
                    jid = await queue_discovered_video_into_clipforge(rec, language_mode=lang_mode)
                    queued_job_ids.append(jid)

        return {
            "dry_run": not should_auto_queue,
            "total_scanned": len(enriched),
            "after_prefilters": len(prefiltered),
            "after_dedup": len(fresh),
            "selected_count": len(saved_records),
            "queued_job_ids": queued_job_ids,
            "picks": saved_records,
        }


_autopilot_instance: AutopilotService | None = None


def get_autopilot_service() -> AutopilotService:
    global _autopilot_instance
    if _autopilot_instance is None:
        _autopilot_instance = AutopilotService()
    return _autopilot_instance
