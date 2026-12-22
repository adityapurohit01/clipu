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


NLE_UPGRADE_CREDITS = 5


@dataclass(frozen=True)
class TierLimits:
    max_minutes: int
    max_active_jobs: int
    watermark: bool
    retention_days: int


@dataclass(frozen=True)
class JobPricingQuote:
    multiplier: float
    estimated_credits: int
    tier_eligible: bool
    ineligible_code: str = ""
    ineligible_reason: str = ""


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


def calculate_credit_cost(duration_sec: float, multiplier: float = 1.0) -> int:
    """Compute credits from duration (1 credit/min * multiplier, rounded up, min 1)."""
    dur = max(0.1, float(duration_sec or 0.0))
    duration_min = dur / 60.0
    return max(1, int(math.ceil(round(duration_min * float(multiplier), 6))))


def compute_job_pricing(
    *,
    plan_tier: str,
    duration_sec: float,
    template_id: str | None = None,
    template_mode: str = "single",
    preferred_template_ids: list[str] | tuple[str, ...] | None = None,
    has_depth_in_plan: bool = False,
    depth_mode: str = "selective_burst",
    include_nle_kit: bool = False,
    look_preset: str = "classic",
    script_only: bool = False,
) -> JobPricingQuote:
    """Authoritative server-side multiplier & tier eligibility calculation."""
    from worker.templates import get_template

    eff_look = (look_preset or "classic").strip().lower()
    if script_only and eff_look in ("explainer", "retro", "vox_collage"):
        fixed = 4 if eff_look == "vox_collage" else 2
        return JobPricingQuote(
            multiplier=1.0,
            estimated_credits=fixed,
            tier_eligible=True,
        )

    tier = (plan_tier or "free").strip().lower()
    eff_mode = (template_mode or "single").strip().lower()
    if eff_mode == "auto":
        # Free Auto restricts planner pool to the 8 free templates (1.0x, zero depth matting);
        # Paid Auto unlocks all 10 templates at 1.0x (or 1.5x/2.0x for Pro full_clip/NLE).
        is_depth_template = bool(has_depth_in_plan and tier == "free")
    elif eff_mode == "auto_preferred":
        is_depth_template = bool(
            has_depth_in_plan
            or any(get_template(tid).style.has_depth_hero for tid in (preferred_template_ids or []))
        )
    else:
        tpl = get_template(template_id)
        is_depth_template = bool(tpl.style.has_depth_hero or has_depth_in_plan)
    d_mode = (depth_mode or "selective_burst").strip().lower()

    tier_eligible = True
    ineligible_code = ""
    ineligible_reason = ""
    multiplier = 1.0

    if include_nle_kit:
        multiplier = 2.0
        if tier != "pro":
            tier_eligible = False
            ineligible_code = "BATCH_NLE_REQUIRES_PRO"
            ineligible_reason = (
                "Batch Pro NLE Kits require the Pro plan (or upgrade individual clips for +5 credits)."
            )
    elif d_mode == "full_clip":
        multiplier = 1.5
        if tier != "pro":
            tier_eligible = False
            ineligible_code = "FULL_DEPTH_REQUIRES_PRO"
            ineligible_reason = "Full-Clip Continuous Depth Mode requires the Pro plan."
    elif is_depth_template:
        multiplier = 1.0
        if tier == "free":
            tier_eligible = False
            ineligible_code = "DEPTH_REQUIRES_PAID"
            ineligible_reason = (
                "Full 1080p Depth behind-speaker export requires a Starter, Creator, or Pro pack. "
                "Preview 1 frame free before upgrading!"
            )

    est_credits = calculate_credit_cost(duration_sec, multiplier=multiplier)
    return JobPricingQuote(
        multiplier=multiplier,
        estimated_credits=est_credits,
        tier_eligible=tier_eligible,
        ineligible_code=ineligible_code,
        ineligible_reason=ineligible_reason,
    )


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


async def debit_clip_nle_credits(
    user_id: str,
    job_id: str,
    clip_id: str,
    cost: int = NLE_UPGRADE_CREDITS,
) -> int:
    """Atomically deduct +5 credits for on-demand Pro NLE Round-Trip Kit generation."""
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
                detail={
                    "code": "INSUFFICIENT_CREDITS",
                    "message": f"Insufficient credits ({cost} credits required for Pro NLE Kit).",
                },
            )
        session.add(
            CreditTransactionRecord(
                user_id=user_id,
                delta=-cost,
                reason="nle_kit_debit",
                job_id=job_id,
                metadata_json={"clip_id": clip_id},
            )
        )
        await session.commit()
        user = await session.get(UserRecord, user_id)
        return int(user.credit_balance) if user else 0


async def refund_clip_nle_credits(
    user_id: str,
    job_id: str,
    clip_id: str,
    cost: int = NLE_UPGRADE_CREDITS,
    note: str = "Automatic refund on NLE matte generation failure",
) -> None:
    """Atomically refund NLE upgrade credits if matte or clean-plate generation fails."""
    factory = get_session_factory()
    async with factory() as session:
        await session.execute(
            update(UserRecord)
            .where(UserRecord.id == user_id)
            .values(credit_balance=UserRecord.credit_balance + cost)
        )
        session.add(
            CreditTransactionRecord(
                user_id=user_id,
                delta=cost,
                reason="nle_kit_refund",
                job_id=job_id,
                metadata_json={"clip_id": clip_id, "note": note},
            )
        )
        await session.commit()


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
