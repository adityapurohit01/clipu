"""Background APScheduler service for 6-hour Windows-safe raw-media disk cleanup."""

from __future__ import annotations

import asyncio
import logging

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.interval import IntervalTrigger
from sqlalchemy import select

from backend.config import get_settings
from backend.database import JobRecord, get_session_factory
from backend.storage.cleanup import sweep_expired_job_assets
from worker.cleanup import sweep_expired_raw_media

logger = logging.getLogger(__name__)


async def run_scheduled_cleanup_sweep(force_completed: bool = False) -> dict[str, int]:
    """Query DB statuses and run Windows-safe raw-media sweep across storage_dir."""
    settings = get_settings()
    factory = get_session_factory()
    async with factory() as session:
        rows = (await session.execute(select(JobRecord.id, JobRecord.status))).all()
    status_lookup = {str(r[0]): str(r[1]).upper() for r in rows}

    return await asyncio.to_thread(
        sweep_expired_raw_media,
        settings.storage_dir,
        settings.raw_media_ttl_hours,
        status_lookup,
        force_completed,
    )


class CleanupSchedulerService:
    """Runs APScheduler sweeps: 6h raw-media cleanup + daily expired job asset deletion."""

    JOB_KEY = "clipforge_raw_media_cleanup_6h"
    EXPIRY_JOB_KEY = "clipu_daily_asset_expiry"

    def __init__(self) -> None:
        self._scheduler = AsyncIOScheduler()
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        settings = get_settings()
        self._scheduler.start()
        self._started = True
        if settings.auto_cleanup_raw_media:
            self._scheduler.add_job(
                self._run_sweep_job,
                trigger=IntervalTrigger(hours=6),
                id=self.JOB_KEY,
                replace_existing=True,
            )
            logger.info(
                "Started CleanupSchedulerService (6h sweep, ttl=%dh)",
                settings.raw_media_ttl_hours,
            )
        self._scheduler.add_job(
            self._run_expiry_job,
            trigger=IntervalTrigger(hours=24),
            id=self.EXPIRY_JOB_KEY,
            replace_existing=True,
        )

    async def stop(self) -> None:
        if self._started:
            self._scheduler.shutdown(wait=False)
            self._started = False

    async def _run_sweep_job(self) -> None:
        settings = get_settings()
        if not settings.auto_cleanup_raw_media:
            return
        res = await run_scheduled_cleanup_sweep(force_completed=False)
        logger.info("Scheduled 6h cleanup sweep result: %s", res)

    async def _run_expiry_job(self) -> None:
        res = await sweep_expired_job_assets()
        if res.get("expired_jobs_count"):
            logger.info("Daily expired job asset cleanup result: %s", res)


_cleanup_scheduler: CleanupSchedulerService | None = None


def get_cleanup_scheduler() -> CleanupSchedulerService:
    global _cleanup_scheduler
    if _cleanup_scheduler is None:
        _cleanup_scheduler = CleanupSchedulerService()
    return _cleanup_scheduler
