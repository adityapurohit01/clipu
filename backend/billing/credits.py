"""Atomic credit engine (`1 credit = 1 min`), tier limits, pre-flight probing, & orphan recovery."""

from __future__ import annotations

import asyncio
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy import func, select, update

from backend.config import Settings, get_settings
from backend.database import JobRecord, get_session_factory
from backend.models.saas import CreditTransactionRecord, UserRecord
from backend.utils.ytdlp_config import (
    build_ytdlp_opts,
    format_ytdlp_actionable_error,
    is_ytdlp_bot_or_runtime_error,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TierLimits:
    max_minutes: int
    max_active_jobs: int
    watermark: bool
    retention_days: int


def get_tier_limits(plan_tier: str) -> TierLimits:
    """Enforce Free vs Paid tier duration, concurrency, watermark, and asset TTL."""
    tier = (plan_tier or "free").strip().lower()
    if tier == "free":
        return TierLimits(
            max_minutes=15,
            max_active_jobs=1,
            watermark=True,
            retention_days=7,
        )
    return TierLimits(
        max_minutes=120,
        max_active_jobs=2,
        watermark=False,
        retention_days=30,
    )


def calculate_credit_cost(duration_sec: float) -> int:
    """1 credit = 1 minute of source video, rounded up, minimum 1 credit."""
    dur = max(0.1, float(duration_sec or 0.0))
    return max(1, int(math.ceil(dur / 60.0)))


def compute_job_expiry(plan_tier: str) -> datetime:
    limits = get_tier_limits(plan_tier)
    return datetime.now(timezone.utc) + timedelta(days=limits.retention_days)


def _sync_probe_youtube_url(url: str, settings: Settings) -> dict[str, Any]:
    import yt_dlp

    ydl_opts = build_ytdlp_opts(
        settings=settings,
        base_opts={
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "skip_download": True,
        },
    )
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)
    if not info:
        raise ValueError("Video unavailable or returned empty metadata.")
    return dict(info)


async def inspect_youtube_url(url: str, settings: Settings | None = None) -> dict[str, Any]:
    """Run yt-dlp metadata pre-flight with timeout; reject live streams and unavailable videos."""
    cfg = settings or get_settings()
    try:
        info = await asyncio.wait_for(
            asyncio.to_thread(_sync_probe_youtube_url, url, cfg),
            timeout=25.0,
        )
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Timed out fetching video metadata from URL. Please try again.",
        ) from exc
    except Exception as exc:
        err_str = str(exc)
        if is_ytdlp_bot_or_runtime_error(err_str):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=format_ytdlp_actionable_error(err_str),
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Video unavailable or invalid URL: {err_str}",
        ) from exc

    if bool(info.get("is_live")) or str(info.get("live_status") or "").lower() == "is_live":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Active live streams are not supported. Wait until the VOD finishes processing.",
        )

    duration = float(info.get("duration") or 0.0)
    if duration <= 0.0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Could not determine video duration from URL (video may be private or a premiere).",
        )

    return {
        "duration_sec": duration,
        "title": str(info.get("title") or "").strip(),
        "channel": str(info.get("channel") or info.get("uploader") or "").strip(),
    }


async def count_user_active_jobs(user_id: str) -> int:
    factory = get_session_factory()
    async with factory() as session:
        cnt = (
            await session.execute(
                select(func.count(JobRecord.id)).where(
                    JobRecord.user_id == user_id,
                    JobRecord.status.in_(("queued", "processing")),
                )
            )
        ).scalar_one()
        return int(cnt or 0)


async def reserve_job_credits(
    user_id: str,
    job_id: str,
    cost: int,
    metadata: dict[str, Any] | None = None,
) -> int:
    """Atomically deduct credits via conditional UPDATE and write a `job_debit` ledger row."""
    if cost <= 0:
        cost = 1
    factory = get_session_factory()
    async with factory() as session:
        stmt = (
            update(UserRecord)
            .where(UserRecord.id == user_id, UserRecord.credit_balance >= cost)
            .values(credit_balance=UserRecord.credit_balance - cost)
        )
        res = await session.execute(stmt)
        if (res.rowcount or 0) == 0:
            await session.rollback()
            raise HTTPException(
                status_code=status.HTTP_402_PAYMENT_REQUIRED,
                detail=f"Insufficient credits ({cost} credits required). Please purchase a credit pack to continue.",
            )

        session.add(
            CreditTransactionRecord(
                user_id=user_id,
                delta=-cost,
                reason="job_debit",
                job_id=job_id,
                metadata_json=metadata or {},
            )
        )
        await session.commit()

        user = await session.get(UserRecord, user_id)
        return int(user.credit_balance) if user else 0


async def refund_job_credits(
    job_id: str,
    note: str = "Automatic refund on job failure",
) -> bool:
    """Idempotently refund reserved credits for a job, strictly guarded by credits_refunded == False."""
    factory = get_session_factory()
    async with factory() as session:
        job = await session.get(JobRecord, job_id)
        if job is None or job.credits_reserved <= 0 or job.credits_refunded:
            return False

        claim_stmt = (
            update(JobRecord)
            .where(
                JobRecord.id == job_id,
                JobRecord.credits_refunded.is_(False),
                JobRecord.credits_reserved > 0,
            )
            .values(credits_refunded=True)
        )
        claim_res = await session.execute(claim_stmt)
        if (claim_res.rowcount or 0) == 0:
            await session.rollback()
            return False

        refund_amt = int(job.credits_reserved)
        await session.execute(
            update(UserRecord)
            .where(UserRecord.id == job.user_id)
            .values(credit_balance=UserRecord.credit_balance + refund_amt)
        )
        session.add(
            CreditTransactionRecord(
                user_id=job.user_id,
                delta=refund_amt,
                reason="job_refund",
                job_id=job_id,
                metadata_json={"note": note},
            )
        )
        await session.commit()
        logger.info("Refunded %d credits for job %s (%s)", refund_amt, job_id, note)
        return True


async def recover_orphaned_jobs() -> list[str]:
    """On FastAPI startup, mark interrupted QUEUED/PROCESSING jobs FAILED & refund credits."""
    factory = get_session_factory()
    async with factory() as session:
        orphans = (
            await session.execute(
                select(JobRecord).where(JobRecord.status.in_(("queued", "processing")))
            )
        ).scalars().all()
        orphan_ids: list[str] = []
        for job in orphans:
            job.status = "failed"
            job.stage = "failed"
            job.progress = 100
            job.message = "Interrupted by server restart"
            job.error = "Interrupted by server restart"
            orphan_ids.append(job.id)
        await session.commit()

    for jid in orphan_ids:
        await refund_job_credits(jid, note="Interrupted by server restart")
    if orphan_ids:
        logger.warning("Recovered and refunded %d orphaned jobs: %s", len(orphan_ids), orphan_ids)
    return orphan_ids
