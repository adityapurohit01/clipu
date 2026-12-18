"""FastAPI routes for multi-tenant job estimation, credit-guarded creation, progress, and clip editor."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import ValidationError
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.api.downloads import clip_to_summary, resolve_tenant_clip_and_job
from backend.auth.supabase_auth import get_current_user
from backend.billing.credits import (
    calculate_credit_cost,
    compute_job_expiry,
    count_user_active_jobs,
    get_tier_limits,
    inspect_youtube_url,
)
from backend.config import HARD_MAX_CLIP_DURATION_SEC, MAX_UPLOAD_BYTES, get_settings
from backend.database import ClipRecord, JobRecord, get_db_session
from backend.job_runner import get_job_runner, run_selective_rerender
from backend.models.saas import CreditTransactionRecord, UserRecord
from backend.scheduler import run_scheduled_cleanup_sweep
from backend.schemas import (
    CleanupRequest,
    CleanupResponse,
    ClipSummary,
    CreateUrlJobRequest,
    EstimateResponse,
    EstimateUrlRequest,
    JobResponse,
    PresignUploadRequest,
    PresignUploadResponse,
    RerenderResponse,
    SystemHealthResponse,
    ThumbnailResponse,
    ThumbnailUpdateRequest,
    UpdateManifestRequest,
)
from backend.storage.manager import R2StorageBackend, get_storage_backend
from backend.system.health import get_system_health
from worker.compute_adapter import get_compute_profile
from worker.ingest import IngestionError, probe_media, probe_media_url
from worker.manifest import ClipManifest
from worker.thumbnail import regenerate_thumbnail_from_manifest

router = APIRouter(prefix="/api", tags=["clipu"])

UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming chunks


def _job_to_response(job: JobRecord, include_manifests: bool = False) -> JobResponse:
    meta = json.loads(job.source_metadata_json) if job.source_metadata_json else None
    expired = bool(getattr(job, "assets_expired", False))
    return JobResponse(
        id=job.id,
        user_id=getattr(job, "user_id", ""),
        source_type=job.source_type,
        source_value=job.source_value,
        original_filename=job.original_filename,
        status=job.status,
        stage=job.stage,
        progress=job.progress,
        message=job.message,
        error=job.error,
        target_clips=job.target_clips,
        max_duration_sec=getattr(job, "max_duration_sec", HARD_MAX_CLIP_DURATION_SEC),
        pacing_mode=job.pacing_mode,
        stt_mode=job.stt_mode,
        caption_preset=job.caption_preset,
        caption_script=job.caption_script,
        show_hook_banner=getattr(job, "show_hook_banner", True),
        enable_hook_reordering=job.enable_hook_reordering,
        enable_silence_trimming=job.enable_silence_trimming,
        openrouter_cost_usd=round(job.openrouter_cost_usd, 6),
        credits_reserved=int(getattr(job, "credits_reserved", 0)),
        credits_refunded=bool(getattr(job, "credits_refunded", False)),
        is_watermarked=bool(getattr(job, "is_watermarked", True)),
        source_duration_sec=float(getattr(job, "source_duration_sec", 0.0)),
        expires_at=getattr(job, "expires_at", None),
        assets_expired=expired,
        source_metadata=meta,
        created_at=job.created_at,
        updated_at=job.updated_at,
        clips=[clip_to_summary(c, include_manifest=include_manifests, assets_expired=expired) for c in job.clips],
    )


@router.get("/health")
async def health() -> dict[str, str]:
    settings = get_settings()
    profile = get_compute_profile(settings.compute_mode)
    return {
        "status": "ok",
        "app_name": settings.app_name,
        "compute_mode": profile.mode,
        "encoder": profile.encoder.codec,
        "openrouter_configured": "yes" if bool(settings.openrouter_api_key) else "no",
    }


@router.get("/system/health", response_model=SystemHealthResponse)
async def system_health() -> SystemHealthResponse:
    return SystemHealthResponse.model_validate(get_system_health())


@router.post("/system/cleanup", response_model=CleanupResponse)
async def system_cleanup(
    payload: Optional[CleanupRequest] = Body(default=None),
    _current_user: UserRecord = Depends(get_current_user),
) -> CleanupResponse:
    force = payload.force_completed if payload is not None else True
    res = await run_scheduled_cleanup_sweep(force_completed=force)
    return CleanupResponse.model_validate(res)


async def _stream_upload_to_disk(file: UploadFile, dest: Path, max_bytes: int) -> None:
    limit = min(MAX_UPLOAD_BYTES, max(1, int(max_bytes)))
    written = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(dest, "wb") as out_f:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                written += len(chunk)
                if written > limit:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"Uploaded video exceeds max allowed size ({limit // (1024 * 1024)} MB).",
                    )
                out_f.write(chunk)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    finally:
        await file.close()


def _check_content_length_413(request: Request, max_bytes: int) -> None:
    raw_len = request.headers.get("content-length")
    if not raw_len:
        return
    try:
        content_len = int(raw_len)
    except ValueError:
        return
    if content_len > min(MAX_UPLOAD_BYTES, max(1, int(max_bytes))):
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Request payload exceeds 2 GB maximum upload limit.",
        )


@router.post("/uploads/presign", response_model=PresignUploadResponse)
async def presign_r2_upload(
    payload: PresignUploadRequest,
    current_user: UserRecord = Depends(get_current_user),
) -> PresignUploadResponse:
    """Issue a short-lived presigned R2 PUT URL so large uploads bypass FastAPI RAM."""
    settings = get_settings()
    if payload.file_size_bytes is not None and payload.file_size_bytes > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="File size exceeds 2 GB maximum upload limit.",
        )
    storage = get_storage_backend(settings)
    if not isinstance(storage, R2StorageBackend):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Presigned uploads require STORAGE_BACKEND=r2.",
        )
    safe_name = Path(payload.filename).name or "upload.mp4"
    object_key = f"uploads/{current_user.id}/{uuid.uuid4().hex[:10]}_{safe_name}"
    put_url = storage.create_presigned_upload_url(
        object_key=object_key,
        content_type=payload.content_type,
        expires_in=900,
    )
    return PresignUploadResponse(
        upload_url=put_url,
        object_key=object_key,
        expires_in=900,
        method="PUT",
        headers={"Content-Type": payload.content_type},
    )


async def _probe_r2_upload_duration(
    object_key: str,
    current_user: UserRecord,
    settings,
) -> float:
    expected_prefix = f"uploads/{current_user.id}/"
    if not object_key.startswith(expected_prefix) or ".." in object_key:
        raise HTTPException(status_code=403, detail="Unauthorized R2 object key.")
    storage = get_storage_backend(settings)
    if not isinstance(storage, R2StorageBackend):
        raise HTTPException(status_code=400, detail="R2 object jobs require STORAGE_BACKEND=r2.")
    signed_get = storage.get_signed_url(object_key, "upload", "video", expires_in=600, disposition="inline")
    try:
        meta = await asyncio.to_thread(probe_media_url, signed_get)
        return float(meta.duration)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not inspect uploaded R2 video: {exc}") from exc


@router.post("/jobs/estimate", response_model=EstimateResponse)
async def estimate_job(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    url: Optional[str] = Form(default=None),
    current_user: UserRecord = Depends(get_current_user),
) -> EstimateResponse:
    """Pre-flight credit & tier estimate for either YouTube URL or uploaded MP4/MOV."""
    settings = get_settings()
    limits = get_tier_limits(current_user.plan_tier)
    source_title = ""
    duration_sec = 0.0

    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        try:
            body = EstimateUrlRequest.model_validate(await request.json())
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        info = await inspect_youtube_url(body.url.strip(), settings=settings)
        duration_sec = float(info["duration_sec"])
        source_title = str(info.get("title") or "")
    elif file is not None:
        _check_content_length_413(request, settings.max_upload_bytes)
        safe_suffix = Path(file.filename or "probe.mp4").suffix or ".mp4"
        fd, tmp_name = tempfile.mkstemp(prefix="clipu_est_", suffix=safe_suffix)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            await _stream_upload_to_disk(file, tmp_path, max_bytes=settings.max_upload_bytes)
            meta = await asyncio.to_thread(probe_media, tmp_path)
            duration_sec = float(meta.duration)
            source_title = Path(file.filename or "upload.mp4").name
        except IngestionError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid media file: {exc}") from exc
        finally:
            tmp_path.unlink(missing_ok=True)
    elif url and url.strip():
        info = await inspect_youtube_url(url.strip(), settings=settings)
        duration_sec = float(info["duration_sec"])
        source_title = str(info.get("title") or "")
    else:
        raise HTTPException(status_code=422, detail="Provide either a video file or a url")

    est_credits = calculate_credit_cost(duration_sec)
    exceeds = duration_sec > (limits.max_minutes * 60.0 + 1.0)
    return EstimateResponse(
        duration_sec=round(duration_sec, 2),
        estimated_credits=est_credits,
        user_credit_balance=current_user.credit_balance,
        can_afford=current_user.credit_balance >= est_credits,
        will_watermark=limits.watermark,
        max_allowed_minutes=limits.max_minutes,
        plan_tier=current_user.plan_tier,
        exceeds_tier_limit=exceeds,
        source_title=source_title,
    )


async def _atomic_create_and_debit_job(
    session: AsyncSession,
    current_user: UserRecord,
    job_id: str,
    source_type: str,
    source_value: str,
    original_filename: str,
    target_clips: int,
    max_duration_sec: float,
    pacing_mode: str,
    stt_mode: str,
    caption_preset: str,
    caption_script: str,
    show_hook_banner: bool,
    enable_hook_reordering: bool,
    enable_silence_trimming: bool,
    source_duration_sec: float,
) -> JobRecord:
    """Enforce tier limits, active job caps, & atomic conditional credit deduction in one transaction."""
    limits = get_tier_limits(current_user.plan_tier)
    if source_duration_sec > (limits.max_minutes * 60.0 + 1.0):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Video duration ({source_duration_sec / 60.0:.1f} min) exceeds your "
                f"{current_user.plan_tier} plan cap of {limits.max_minutes} minutes."
            ),
        )

    active_count = await count_user_active_jobs(current_user.id)
    if active_count >= limits.max_active_jobs:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=(
                f"Active job limit reached ({limits.max_active_jobs} concurrent jobs for "
                f"{current_user.plan_tier} plan). Wait for current jobs to finish or upgrade."
            ),
        )

    cost = calculate_credit_cost(source_duration_sec)
    upd = await session.execute(
        update(UserRecord)
        .where(UserRecord.id == current_user.id, UserRecord.credit_balance >= cost)
        .values(credit_balance=UserRecord.credit_balance - cost)
    )
    if (upd.rowcount or 0) == 0:
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_402_PAYMENT_REQUIRED,
            detail=f"Insufficient credits ({cost} required). Purchase a credit pack to continue.",
        )

    job = JobRecord(
        id=job_id,
        user_id=current_user.id,
        source_type=source_type,
        source_value=source_value,
        original_filename=original_filename,
        target_clips=max(1, min(20, target_clips)),
        max_duration_sec=float(max_duration_sec),
        pacing_mode=pacing_mode,
        stt_mode=stt_mode,
        caption_preset=caption_preset,
        caption_script=caption_script,
        show_hook_banner=show_hook_banner,
        enable_hook_reordering=enable_hook_reordering,
        enable_silence_trimming=enable_silence_trimming,
        credits_reserved=cost,
        credits_refunded=False,
        is_watermarked=limits.watermark,
        source_duration_sec=float(source_duration_sec),
        expires_at=compute_job_expiry(current_user.plan_tier),
        assets_expired=False,
    )
    session.add(job)
    await session.flush()
    session.add(
        CreditTransactionRecord(
            user_id=current_user.id,
            delta=-cost,
            reason="job_debit",
            job_id=job_id,
            metadata_json={"source_type": source_type, "duration_sec": round(source_duration_sec, 2)},
        )
    )
    await session.commit()
    await session.refresh(job, attribute_names=["clips"])
    return job


@router.post("/jobs", response_model=JobResponse)
async def create_unified_job(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    url: Optional[str] = Form(default=None),
    target_clips: int = Form(default=6),
    max_duration_sec: float = Form(default=HARD_MAX_CLIP_DURATION_SEC),
    pacing_mode: str = Form(default="auto_complete"),
    stt_mode: str = Form(default="auto_cheap"),
    caption_preset: str = Form(default="hormozi_yellow"),
    caption_script: str = Form(default="original"),
    show_hook_banner: bool = Form(default=True),
    enable_hook_reordering: bool = Form(default=False),
    enable_silence_trimming: bool = Form(default=False),
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> JobResponse:
    """Unified POST /api/jobs supporting multipart uploads and JSON/form URLs with atomic credits."""
    settings = get_settings()
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        try:
            body = CreateUrlJobRequest.model_validate(await request.json())
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        return await create_url_job(body, current_user=current_user, session=session)

    if max_duration_sec > HARD_MAX_CLIP_DURATION_SEC or max_duration_sec < 10.0:
        raise HTTPException(
            status_code=422,
            detail=f"max_duration_sec must be between 10 and {HARD_MAX_CLIP_DURATION_SEC:.0f} seconds",
        )

    job_id = f"job_{uuid.uuid4().hex[:10]}"
    if file is not None:
        _check_content_length_413(request, settings.max_upload_bytes)
        safe_name = Path(file.filename or "upload.mp4").name
        upload_path = settings.uploads_dir / f"{job_id}_{safe_name}"
        await _stream_upload_to_disk(file, upload_path, max_bytes=settings.max_upload_bytes)
        try:
            meta = await asyncio.to_thread(probe_media, upload_path)
            src_dur = float(meta.duration)
        except Exception as exc:
            upload_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"Invalid video upload: {exc}") from exc

        try:
            job = await _atomic_create_and_debit_job(
                session=session,
                current_user=current_user,
                job_id=job_id,
                source_type="upload",
                source_value=str(upload_path),
                original_filename=safe_name,
                target_clips=target_clips,
                max_duration_sec=max_duration_sec,
                pacing_mode=pacing_mode,
                stt_mode=stt_mode,
                caption_preset=caption_preset,
                caption_script=caption_script,
                show_hook_banner=show_hook_banner,
                enable_hook_reordering=enable_hook_reordering,
                enable_silence_trimming=enable_silence_trimming,
                source_duration_sec=src_dur,
            )
        except Exception:
            upload_path.unlink(missing_ok=True)
            raise
    elif url and url.strip():
        clean_url = url.strip()
        info = await inspect_youtube_url(clean_url, settings=settings)
        job = await _atomic_create_and_debit_job(
            session=session,
            current_user=current_user,
            job_id=job_id,
            source_type="url",
            source_value=clean_url,
            original_filename=str(info.get("title") or clean_url)[:250],
            target_clips=target_clips,
            max_duration_sec=max_duration_sec,
            pacing_mode=pacing_mode,
            stt_mode=stt_mode,
            caption_preset=caption_preset,
            caption_script=caption_script,
            show_hook_banner=show_hook_banner,
            enable_hook_reordering=enable_hook_reordering,
            enable_silence_trimming=enable_silence_trimming,
            source_duration_sec=float(info["duration_sec"]),
        )
    else:
        raise HTTPException(status_code=422, detail="Provide either a video file or a url")

    await get_job_runner().enqueue(job_id)
    return _job_to_response(job)


@router.post("/jobs/upload", response_model=JobResponse)
async def create_upload_job(
    request: Request,
    file: UploadFile = File(...),
    target_clips: int = Form(default=6),
    max_duration_sec: float = Form(default=HARD_MAX_CLIP_DURATION_SEC),
    pacing_mode: str = Form(default="auto_complete"),
    stt_mode: str = Form(default="auto_cheap"),
    caption_preset: str = Form(default="hormozi_yellow"),
    caption_script: str = Form(default="original"),
    show_hook_banner: bool = Form(default=True),
    enable_hook_reordering: bool = Form(default=False),
    enable_silence_trimming: bool = Form(default=False),
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> JobResponse:
    if max_duration_sec > HARD_MAX_CLIP_DURATION_SEC or max_duration_sec < 10.0:
        raise HTTPException(
            status_code=422,
            detail=f"max_duration_sec must be between 10 and {HARD_MAX_CLIP_DURATION_SEC:.0f} seconds",
        )
    settings = get_settings()
    _check_content_length_413(request, settings.max_upload_bytes)
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    safe_name = Path(file.filename or "upload.mp4").name
    upload_path = settings.uploads_dir / f"{job_id}_{safe_name}"
    await _stream_upload_to_disk(file, upload_path, max_bytes=settings.max_upload_bytes)
    try:
        meta = await asyncio.to_thread(probe_media, upload_path)
        src_dur = float(meta.duration)
    except Exception as exc:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid video upload: {exc}") from exc

    try:
        job = await _atomic_create_and_debit_job(
            session=session,
            current_user=current_user,
            job_id=job_id,
            source_type="upload",
            source_value=str(upload_path),
            original_filename=safe_name,
            target_clips=target_clips,
            max_duration_sec=max_duration_sec,
            pacing_mode=pacing_mode,
            stt_mode=stt_mode,
            caption_preset=caption_preset,
            caption_script=caption_script,
            show_hook_banner=show_hook_banner,
            enable_hook_reordering=enable_hook_reordering,
            enable_silence_trimming=enable_silence_trimming,
            source_duration_sec=src_dur,
        )
    except Exception:
        upload_path.unlink(missing_ok=True)
        raise

    await get_job_runner().enqueue(job_id)
    return _job_to_response(job)


@router.post("/jobs/url", response_model=JobResponse)
async def create_url_job(
    payload: CreateUrlJobRequest,
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> JobResponse:
    if payload.max_duration_sec > HARD_MAX_CLIP_DURATION_SEC:
        raise HTTPException(
            status_code=422,
            detail=f"max_duration_sec cannot exceed {HARD_MAX_CLIP_DURATION_SEC:.0f} seconds",
        )
    settings = get_settings()
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    if payload.r2_object_key and payload.r2_object_key.strip():
        r2_key = payload.r2_object_key.strip()
        src_dur = await _probe_r2_upload_duration(r2_key, current_user=current_user, settings=settings)
        source_type = "r2"
        source_value = r2_key
        orig_name = Path(payload.original_filename or r2_key).name[:250]
    elif payload.url and payload.url.strip():
        clean_url = payload.url.strip()
        info = await inspect_youtube_url(clean_url, settings=settings)
        src_dur = float(info["duration_sec"])
        source_type = "url"
        source_value = clean_url
        orig_name = str(info.get("title") or clean_url)[:250]
    else:
        raise HTTPException(status_code=422, detail="Provide either url or r2_object_key")

    job = await _atomic_create_and_debit_job(
        session=session,
        current_user=current_user,
        job_id=job_id,
        source_type=source_type,
        source_value=source_value,
        original_filename=orig_name,
        target_clips=payload.target_clips,
        max_duration_sec=float(payload.max_duration_sec),
        pacing_mode=payload.pacing_mode,
        stt_mode=payload.stt_mode,
        caption_preset=payload.caption_preset,
        caption_script=payload.caption_script,
        show_hook_banner=payload.show_hook_banner,
        enable_hook_reordering=payload.enable_hook_reordering,
        enable_silence_trimming=payload.enable_silence_trimming,
        source_duration_sec=src_dur,
    )

    await get_job_runner().enqueue(job_id)
    return _job_to_response(job)


@router.get("/jobs", response_model=list[JobResponse])
async def list_jobs(
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> list[JobResponse]:
    rows = (
        await session.execute(
            select(JobRecord)
            .options(selectinload(JobRecord.clips))
            .where(JobRecord.user_id == current_user.id)
            .order_by(JobRecord.created_at.desc())
        )
    ).scalars().all()
    return [_job_to_response(j, include_manifests=False) for j in rows]


@router.get("/jobs/{job_id}", response_model=JobResponse)
async def get_job(
    job_id: str,
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> JobResponse:
    job = (
        await session.execute(
            select(JobRecord)
            .options(selectinload(JobRecord.clips))
            .where(JobRecord.id == job_id, JobRecord.user_id == current_user.id)
        )
    ).scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return _job_to_response(job, include_manifests=True)


@router.get("/jobs/{job_id}/events")
async def stream_job_events(
    job_id: str,
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> StreamingResponse:
    job = (
        await session.execute(
            select(JobRecord).where(JobRecord.id == job_id, JobRecord.user_id == current_user.id)
        )
    ).scalar_one_or_none()
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    runner = get_job_runner()
    queue = runner.subscribe(job_id)

    async def event_gen():
        try:
            while True:
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield f"data: {json.dumps(ev)}\n\n"
                    if ev.get("status") in ("completed", "failed"):
                        break
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            runner.unsubscribe(job_id, queue)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


async def _get_tenant_clip_and_job_or_404(
    session: AsyncSession,
    user_id: str,
    job_id: str,
    clip_id: str,
) -> tuple[ClipRecord, JobRecord]:
    row = (
        await session.execute(
            select(ClipRecord, JobRecord)
            .join(JobRecord, ClipRecord.job_id == JobRecord.id)
            .where(
                ClipRecord.job_id == job_id,
                ClipRecord.clip_id == clip_id,
                JobRecord.user_id == user_id,
            )
        )
    ).first()
    if not row:
        raise HTTPException(status_code=404, detail="Clip not found")
    return row[0], row[1]


@router.get("/jobs/{job_id}/clips/{clip_id}", response_model=ClipSummary)
async def get_clip(
    job_id: str,
    clip_id: str,
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> ClipSummary:
    clip, job = await _get_tenant_clip_and_job_or_404(session, current_user.id, job_id, clip_id)
    return clip_to_summary(clip, include_manifest=True, assets_expired=job.assets_expired)


@router.patch("/jobs/{job_id}/clips/{clip_id}/manifest", response_model=RerenderResponse)
@router.put("/jobs/{job_id}/clips/{clip_id}/manifest", response_model=RerenderResponse)
async def update_clip_manifest(
    job_id: str,
    clip_id: str,
    payload: UpdateManifestRequest,
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> RerenderResponse:
    clip, job = await _get_tenant_clip_and_job_or_404(session, current_user.id, job_id, clip_id)
    if job.assets_expired:
        raise HTTPException(status_code=410, detail="Clip assets have expired")
    manifest = payload.manifest
    manifest.job_id = job_id
    manifest.clip_id = clip_id
    manifest.watermark = bool(job.is_watermarked)

    if payload.rerender:
        version = await run_selective_rerender(job_id, clip_id, manifest)
    else:
        manifest.save(clip.manifest_path)
        version = clip.render_version

    return RerenderResponse(
        job_id=job_id,
        clip_id=clip_id,
        render_version=version,
        video_url=f"/api/jobs/{job_id}/clips/{clip_id}/video?v={version}",
        manifest=ClipManifest.load(clip.manifest_path),
    )


@router.patch("/clips/{clip_id}/manifest", response_model=RerenderResponse)
@router.put("/clips/{clip_id}/manifest", response_model=RerenderResponse)
async def patch_clip_manifest_shortcut(
    clip_id: str,
    payload: UpdateManifestRequest,
    job_id: Optional[str] = Query(default=None),
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> RerenderResponse:
    resolved_job_id = job_id or payload.manifest.job_id or None
    clip, _ = await resolve_tenant_clip_and_job(session, current_user.id, clip_id, resolved_job_id)
    return await update_clip_manifest(clip.job_id, clip.clip_id, payload, current_user, session)


@router.post("/jobs/{job_id}/clips/{clip_id}/rerender", response_model=RerenderResponse)
async def trigger_rerender(
    job_id: str,
    clip_id: str,
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> RerenderResponse:
    clip, job = await _get_tenant_clip_and_job_or_404(session, current_user.id, job_id, clip_id)
    if job.assets_expired:
        raise HTTPException(status_code=410, detail="Clip assets have expired")
    manifest = ClipManifest.load(clip.manifest_path)
    manifest.watermark = bool(job.is_watermarked)
    version = await run_selective_rerender(job_id, clip_id, manifest)
    return RerenderResponse(
        job_id=job_id,
        clip_id=clip_id,
        render_version=version,
        video_url=f"/api/jobs/{job_id}/clips/{clip_id}/video?v={version}",
        manifest=ClipManifest.load(clip.manifest_path),
    )


@router.post("/clips/{clip_id}/rerender", response_model=RerenderResponse)
async def trigger_rerender_shortcut(
    clip_id: str,
    job_id: Optional[str] = Query(default=None),
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> RerenderResponse:
    clip, _ = await resolve_tenant_clip_and_job(session, current_user.id, clip_id, job_id)
    return await trigger_rerender(clip.job_id, clip.clip_id, current_user, session)


@router.get("/jobs/{job_id}/clips/{clip_id}/video")
async def stream_rendered_video(
    job_id: str,
    clip_id: str,
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> FileResponse:
    clip, job = await _get_tenant_clip_and_job_or_404(session, current_user.id, job_id, clip_id)
    if job.assets_expired:
        raise HTTPException(status_code=410, detail="Clip assets have expired")
    path = Path(clip.rendered_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Rendered video not found")
    return FileResponse(path, media_type="video/mp4")


@router.get("/jobs/{job_id}/clips/{clip_id}/source")
async def stream_source_clip(
    job_id: str,
    clip_id: str,
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> FileResponse:
    clip, job = await _get_tenant_clip_and_job_or_404(session, current_user.id, job_id, clip_id)
    if job.assets_expired:
        raise HTTPException(status_code=410, detail="Clip assets have expired")
    path = Path(clip.source_clip_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Source clip not found")
    return FileResponse(path, media_type="video/mp4")


@router.get("/jobs/{job_id}/clips/{clip_id}/download")
async def download_rendered_video(
    job_id: str,
    clip_id: str,
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> FileResponse:
    clip, job = await _get_tenant_clip_and_job_or_404(session, current_user.id, job_id, clip_id)
    if job.assets_expired:
        raise HTTPException(status_code=410, detail="Clip assets have expired")
    path = Path(clip.rendered_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Rendered video not found")
    return FileResponse(
        path,
        media_type="video/mp4",
        filename=f"clipu_{job_id}_{clip_id}.mp4",
    )


@router.get("/jobs/{job_id}/clips/{clip_id}/thumbnail")
async def get_clip_thumbnail(
    job_id: str,
    clip_id: str,
    kind: str = Query(default="text"),
    download: bool = Query(default=False),
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> FileResponse:
    clip, job = await _get_tenant_clip_and_job_or_404(session, current_user.id, job_id, clip_id)
    if job.assets_expired:
        raise HTTPException(status_code=410, detail="Clip assets have expired")
    clip_dir = Path(clip.rendered_path).parent
    if kind == "clean":
        path = clip_dir / "thumbnail_clean.jpg"
    elif kind.startswith("candidate_"):
        idx = kind.split("_", 1)[1]
        path = clip_dir / f"thumb_candidate_{idx}.jpg"
    else:
        path = clip_dir / "thumbnail_text.jpg"

    if not path.exists():
        raise HTTPException(status_code=404, detail="Thumbnail image not found")

    if download:
        return FileResponse(
            path,
            media_type="image/jpeg",
            filename=f"clipu_{job_id}_{clip_id}_thumb.jpg",
        )
    return FileResponse(path, media_type="image/jpeg")


@router.post("/jobs/{job_id}/clips/{clip_id}/thumbnail", response_model=ThumbnailResponse)
async def update_clip_thumbnail(
    job_id: str,
    clip_id: str,
    payload: ThumbnailUpdateRequest,
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> ThumbnailResponse:
    settings = get_settings()
    clip, job = await _get_tenant_clip_and_job_or_404(session, current_user.id, job_id, clip_id)
    if job.assets_expired:
        raise HTTPException(status_code=410, detail="Clip assets have expired")
    manifest = ClipManifest.load(clip.manifest_path)

    if payload.active_candidate_index is not None:
        manifest.thumbnail.active_candidate_index = payload.active_candidate_index
    if payload.show_text_overlay is not None:
        manifest.thumbnail.show_text_overlay = payload.show_text_overlay
    if payload.thumbnail_text is not None:
        manifest.thumbnail.thumbnail_text = payload.thumbnail_text.strip()[:40]

    clip_dir = Path(clip.rendered_path).parent
    updated_thumb = await asyncio.to_thread(
        regenerate_thumbnail_from_manifest,
        manifest,
        clip_dir,
        settings.assets_fonts_dir,
    )
    manifest.thumbnail = updated_thumb
    manifest.save(clip.manifest_path)

    clip.render_version += 1
    await session.commit()

    v = clip.render_version
    return ThumbnailResponse(
        job_id=job_id,
        clip_id=clip_id,
        thumbnail_url=f"/api/jobs/{job_id}/clips/{clip_id}/thumbnail?kind=text&v={v}",
        thumbnail_clean_url=f"/api/jobs/{job_id}/clips/{clip_id}/thumbnail?kind=clean&v={v}",
        thumbnail=updated_thumb,
    )


@router.post("/clips/{clip_id}/thumbnail", response_model=ThumbnailResponse)
async def update_clip_thumbnail_shortcut(
    clip_id: str,
    payload: ThumbnailUpdateRequest,
    job_id: Optional[str] = Query(default=None),
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> ThumbnailResponse:
    resolved_job_id = job_id or payload.job_id or None
    clip, _ = await resolve_tenant_clip_and_job(session, current_user.id, clip_id, resolved_job_id)
    return await update_clip_thumbnail(clip.job_id, clip.clip_id, payload, current_user, session)
