"""FastAPI routes for the Daily Trending Autopilot Discovery Engine."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.auth.supabase_auth import get_current_user
from backend.config import get_settings
from backend.database import get_db_session
from backend.discovery.rss_fetcher import resolve_youtube_channel
from backend.discovery.scheduler import (
    get_autopilot_service,
    queue_discovered_video_into_clipforge,
)
from backend.models.discovery import (
    AutopilotConfigRecord,
    DiscoveredVideoRecord,
    WatchedChannelRecord,
)


def _require_legacy_autopilot() -> None:
    if not get_settings().is_personal_autopilot_enabled:
        raise HTTPException(
            status_code=404,
            detail="Personal Autopilot is disabled (ENABLE_PERSONAL_AUTOPILOT=false).",
        )


autopilot_router = APIRouter(
    prefix="/api/autopilot",
    tags=["autopilot"],
    dependencies=[Depends(_require_legacy_autopilot), Depends(get_current_user)],
)

discovery_router = APIRouter(
    prefix="/api/discovery",
    tags=["discovery"],
    dependencies=[Depends(get_current_user)],
)


class ChannelCreateRequest(BaseModel):
    handle_or_url: str = Field(min_length=2)
    name: Optional[str] = None
    category: str = "comedy"
    region: str = "IN"
    language_mode: str = "auto_cheap"
    median_views: int = Field(default=50000, ge=1000)


class ChannelToggleRequest(BaseModel):
    enabled: bool


class ChannelResponse(BaseModel):
    id: int
    channel_id: str
    name: str
    category: str
    region: str
    language_mode: str
    median_views: int
    enabled: bool


class AutopilotConfigResponse(BaseModel):
    autopilot_enabled: bool
    schedule_hour: int
    schedule_minute: int
    daily_limit: int
    auto_queue: bool
    enabled_categories: list[str]
    enabled_regions: list[str]
    last_scan_at: Optional[datetime] = None


class AutopilotConfigUpdateRequest(BaseModel):
    autopilot_enabled: Optional[bool] = None
    schedule_hour: Optional[int] = Field(default=None, ge=0, le=23)
    schedule_minute: Optional[int] = Field(default=None, ge=0, le=59)
    daily_limit: Optional[int] = Field(default=None, ge=1, le=15)
    auto_queue: Optional[bool] = None
    enabled_categories: Optional[list[str]] = None
    enabled_regions: Optional[list[str]] = None


class ScanRequest(BaseModel):
    dry_run: Optional[bool] = None


class DiscoveredVideoResponse(BaseModel):
    id: int
    youtube_video_id: str
    channel_id: str
    channel_name: str
    category: str
    title: str
    thumbnail_url: str
    published_at: datetime
    duration_sec: int
    view_count: int
    like_count: int
    comment_count: int
    velocity_per_hr: float
    outlier_multiplier: float
    trend_score: float
    llm_clippability_reason: str
    status: str
    clipforge_job_id: Optional[str] = None
    discovered_at: datetime
    processed_at: Optional[datetime] = None


class ScanResponse(BaseModel):
    dry_run: bool
    total_scanned: int
    after_prefilters: int
    after_dedup: int
    selected_count: int
    queued_job_ids: list[str]
    picks: list[DiscoveredVideoResponse]


def _vid_to_res(v: DiscoveredVideoRecord) -> DiscoveredVideoResponse:
    return DiscoveredVideoResponse(
        id=v.id,
        youtube_video_id=v.youtube_video_id,
        channel_id=v.channel_id,
        channel_name=v.channel_name,
        category=v.category,
        title=v.title,
        thumbnail_url=v.thumbnail_url,
        published_at=v.published_at,
        duration_sec=v.duration_sec,
        view_count=v.view_count,
        like_count=v.like_count,
        comment_count=v.comment_count,
        velocity_per_hr=v.velocity_per_hr,
        outlier_multiplier=v.outlier_multiplier,
        trend_score=v.trend_score,
        llm_clippability_reason=v.llm_clippability_reason,
        status=v.status,
        clipforge_job_id=v.clipforge_job_id,
        discovered_at=v.discovered_at,
        processed_at=v.processed_at,
    )


def _cfg_to_res(cfg: AutopilotConfigRecord) -> AutopilotConfigResponse:
    return AutopilotConfigResponse(
        autopilot_enabled=cfg.autopilot_enabled,
        schedule_hour=cfg.schedule_hour,
        schedule_minute=cfg.schedule_minute,
        daily_limit=cfg.daily_limit,
        auto_queue=cfg.auto_queue,
        enabled_categories=json.loads(cfg.enabled_categories_json or "[]"),
        enabled_regions=json.loads(cfg.enabled_regions_json or "[]"),
        last_scan_at=cfg.last_scan_at,
    )


@autopilot_router.get("/channels", response_model=list[ChannelResponse])
async def list_watched_channels(session: AsyncSession = Depends(get_db_session)) -> list[ChannelResponse]:
    rows = (
        await session.execute(select(WatchedChannelRecord).order_by(WatchedChannelRecord.id.asc()))
    ).scalars().all()
    return [
        ChannelResponse(
            id=r.id,
            channel_id=r.channel_id,
            name=r.name,
            category=r.category,
            region=r.region,
            language_mode=r.language_mode,
            median_views=r.median_views,
            enabled=r.enabled,
        )
        for r in rows
    ]


@autopilot_router.post("/channels", response_model=ChannelResponse)
async def add_watched_channel(
    payload: ChannelCreateRequest,
    session: AsyncSession = Depends(get_db_session),
) -> ChannelResponse:
    settings = get_settings()
    try:
        ch_id, resolved_name = await resolve_youtube_channel(
            payload.handle_or_url, youtube_api_key=settings.youtube_api_key
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    existing = (
        await session.execute(select(WatchedChannelRecord).where(WatchedChannelRecord.channel_id == ch_id))
    ).scalar_one_or_none()
    if existing:
        raise HTTPException(status_code=409, detail=f"Channel {ch_id} is already watched")

    ch = WatchedChannelRecord(
        channel_id=ch_id,
        name=(payload.name or resolved_name).strip(),
        category=payload.category,
        region=payload.region,
        language_mode=payload.language_mode,
        median_views=payload.median_views,
        enabled=True,
    )
    session.add(ch)
    await session.commit()
    await session.refresh(ch)
    return ChannelResponse(
        id=ch.id,
        channel_id=ch.channel_id,
        name=ch.name,
        category=ch.category,
        region=ch.region,
        language_mode=ch.language_mode,
        median_views=ch.median_views,
        enabled=ch.enabled,
    )


@autopilot_router.patch("/channels/{channel_db_id}", response_model=ChannelResponse)
async def toggle_watched_channel(
    channel_db_id: int,
    payload: ChannelToggleRequest,
    session: AsyncSession = Depends(get_db_session),
) -> ChannelResponse:
    ch = await session.get(WatchedChannelRecord, channel_db_id)
    if not ch:
        raise HTTPException(status_code=404, detail="Watched channel not found")
    ch.enabled = payload.enabled
    await session.commit()
    await session.refresh(ch)
    return ChannelResponse(
        id=ch.id,
        channel_id=ch.channel_id,
        name=ch.name,
        category=ch.category,
        region=ch.region,
        language_mode=ch.language_mode,
        median_views=ch.median_views,
        enabled=ch.enabled,
    )


@autopilot_router.delete("/channels/{channel_db_id}")
async def delete_watched_channel(
    channel_db_id: int,
    session: AsyncSession = Depends(get_db_session),
) -> dict[str, str]:
    ch = await session.get(WatchedChannelRecord, channel_db_id)
    if not ch:
        raise HTTPException(status_code=404, detail="Watched channel not found")
    await session.delete(ch)
    await session.commit()
    return {"deleted": str(channel_db_id)}


@autopilot_router.get("/config", response_model=AutopilotConfigResponse)
async def get_autopilot_config(session: AsyncSession = Depends(get_db_session)) -> AutopilotConfigResponse:
    cfg = await session.get(AutopilotConfigRecord, 1)
    if cfg is None:
        cfg = AutopilotConfigRecord(id=1)
        session.add(cfg)
        await session.commit()
        await session.refresh(cfg)
    return _cfg_to_res(cfg)


@autopilot_router.patch("/config", response_model=AutopilotConfigResponse)
async def update_autopilot_config(
    payload: AutopilotConfigUpdateRequest,
    session: AsyncSession = Depends(get_db_session),
) -> AutopilotConfigResponse:
    cfg = await session.get(AutopilotConfigRecord, 1)
    if cfg is None:
        cfg = AutopilotConfigRecord(id=1)
        session.add(cfg)

    if payload.autopilot_enabled is not None:
        cfg.autopilot_enabled = payload.autopilot_enabled
    if payload.schedule_hour is not None:
        cfg.schedule_hour = payload.schedule_hour
    if payload.schedule_minute is not None:
        cfg.schedule_minute = payload.schedule_minute
    if payload.daily_limit is not None:
        cfg.daily_limit = payload.daily_limit
    if payload.auto_queue is not None:
        cfg.auto_queue = payload.auto_queue
    if payload.enabled_categories is not None:
        cfg.enabled_categories_json = json.dumps(payload.enabled_categories)
    if payload.enabled_regions is not None:
        cfg.enabled_regions_json = json.dumps(payload.enabled_regions)

    await session.commit()
    await session.refresh(cfg)
    await get_autopilot_service().sync_schedule_from_db()
    return _cfg_to_res(cfg)


@autopilot_router.post("/scan", response_model=ScanResponse)
async def trigger_autopilot_scan(
    payload: Optional[ScanRequest] = None,
    dry_run: Optional[bool] = Query(default=None),
) -> ScanResponse:
    effective_dry_run = dry_run if dry_run is not None else (payload.dry_run if payload else None)
    summary = await get_autopilot_service().run_discovery_scan(dry_run=effective_dry_run)
    return ScanResponse(
        dry_run=summary["dry_run"],
        total_scanned=summary["total_scanned"],
        after_prefilters=summary["after_prefilters"],
        after_dedup=summary["after_dedup"],
        selected_count=summary["selected_count"],
        queued_job_ids=summary["queued_job_ids"],
        picks=[_vid_to_res(v) for v in summary["picks"]],
    )


@autopilot_router.get("/history", response_model=list[DiscoveredVideoResponse])
async def get_autopilot_history(
    status: Optional[str] = Query(default=None),
    session: AsyncSession = Depends(get_db_session),
) -> list[DiscoveredVideoResponse]:
    stmt = select(DiscoveredVideoRecord).order_by(DiscoveredVideoRecord.discovered_at.desc())
    if status and status.upper() != "ALL":
        stmt = stmt.where(DiscoveredVideoRecord.status == status.upper())
    rows = (await session.execute(stmt)).scalars().all()
    return [_vid_to_res(r) for r in rows]


@autopilot_router.post("/history/{youtube_video_id}/skip", response_model=DiscoveredVideoResponse)
async def skip_discovered_video(
    youtube_video_id: str,
    session: AsyncSession = Depends(get_db_session),
) -> DiscoveredVideoResponse:
    vid = (
        await session.execute(
            select(DiscoveredVideoRecord).where(
                DiscoveredVideoRecord.youtube_video_id == youtube_video_id
            )
        )
    ).scalar_one_or_none()
    if not vid:
        raise HTTPException(status_code=404, detail="Discovered video not found")
    vid.status = "SKIPPED"
    await session.commit()
    await session.refresh(vid)
    return _vid_to_res(vid)


@autopilot_router.post("/history/{youtube_video_id}/queue", response_model=DiscoveredVideoResponse)
async def force_queue_discovered_video(
    youtube_video_id: str,
    session: AsyncSession = Depends(get_db_session),
) -> DiscoveredVideoResponse:
    vid = (
        await session.execute(
            select(DiscoveredVideoRecord).where(
                DiscoveredVideoRecord.youtube_video_id == youtube_video_id
            )
        )
    ).scalar_one_or_none()
    if not vid:
        raise HTTPException(status_code=404, detail="Discovered video not found")

    ch = (
        await session.execute(
            select(WatchedChannelRecord).where(WatchedChannelRecord.channel_id == vid.channel_id)
        )
    ).scalar_one_or_none()
    lang_mode = ch.language_mode if ch else "auto_cheap"
    await queue_discovered_video_into_clipforge(vid, language_mode=lang_mode)
    await session.refresh(vid)
    return _vid_to_res(vid)


class TrendingTop5StatusResponse(BaseModel):
    scanning: bool
    progress_msg: str = ""
    error: Optional[str] = None
    updated_at: Optional[datetime] = None
    result: Optional[ScanResponse] = None


def _status_to_res(st: dict) -> TrendingTop5StatusResponse:
    raw = st.get("result")
    scan_res = (
        ScanResponse(
            dry_run=True,
            total_scanned=raw["total_scanned"],
            after_prefilters=raw["after_prefilters"],
            after_dedup=raw["after_dedup"],
            selected_count=raw["selected_count"],
            queued_job_ids=[],
            picks=[_vid_to_res(v) for v in raw["picks"]],
        )
        if raw
        else None
    )
    return TrendingTop5StatusResponse(
        scanning=bool(st.get("scanning")),
        progress_msg=str(st.get("progress_msg") or ""),
        error=st.get("error"),
        updated_at=st.get("updated_at"),
        result=scan_res,
    )


@discovery_router.post("/trending-top5", response_model=TrendingTop5StatusResponse)
async def fetch_trending_top5_youtube_videos() -> TrendingTop5StatusResponse:
    """Start (or join) detached dry-run discovery scan for Top 5 trending YouTube videos."""
    st = get_autopilot_service().start_background_dry_run_scan()
    return _status_to_res(st)


@discovery_router.get("/trending-top5", response_model=TrendingTop5StatusResponse)
async def get_trending_top5_status() -> TrendingTop5StatusResponse:
    """Poll status and latest picks of the detached Top 5 trending discovery scan."""
    st = get_autopilot_service().get_background_dry_run_status()
    return _status_to_res(st)


@discovery_router.delete("/trending-top5")
async def dismiss_trending_top5_result() -> dict[str, bool]:
    """Dismiss cached trending picks from the dashboard panel."""
    get_autopilot_service().dismiss_background_dry_run_result()
    return {"ok": True}
