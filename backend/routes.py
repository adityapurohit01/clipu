"""FastAPI routes for multi-tenant job estimation, credit-guarded creation, progress, and clip editor."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ValidationError
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.api.downloads import clip_to_summary, resolve_tenant_clip_and_job
from backend.auth.supabase_auth import get_current_user
from backend.billing.credits import (
    NLE_UPGRADE_CREDITS,
    calculate_credit_cost,
    compute_job_expiry,
    compute_job_pricing,
    count_user_active_jobs,
    get_tier_limits,
    inspect_youtube_url,
)
from backend.config import HARD_MAX_CLIP_DURATION_SEC, MAX_UPLOAD_BYTES, get_settings
from backend.database import ClipRecord, JobRecord, get_db_session
from backend.job_runner import get_job_runner, run_deferred_bake, run_selective_rerender
from backend.models.saas import (
    BrandKitRecord,
    CreditTransactionRecord,
    CustomLookRecord,
    EditorialFeedbackLogRecord,
    UserFontRecord,
    UserRecord,
)
from backend.scheduler import run_scheduled_cleanup_sweep
from backend.schemas import (
    AiThumbnailGenerateRequest,
    AiThumbnailResponse,
    BakeClipRequest,
    CleanupRequest,
    CleanupResponse,
    ClipSummary,
    CloneStyleRequest,
    CreateUrlJobRequest,
    CustomLookResponse,
    DepthPreviewFrameResponse,
    EstimateResponse,
    EstimateUrlRequest,
    JobResponse,
    LookPresetSummary,
    LooksListResponse,
    PatchApprovalTableRequest,
    PatchApprovalTableResponse,
    PresignUploadRequest,
    PresignUploadResponse,
    RerenderResponse,
    SystemHealthResponse,
    TextLayoutResponse,
    ThumbnailResponse,
    ThumbnailUpdateRequest,
    UpdateManifestRequest,
    UpdateTextLayoutRequest,
)
from backend.storage.manager import R2StorageBackend, get_storage_backend
from backend.system.health import get_system_health
from worker.ai_thumbnail import (
    AiThumbnailError,
    AiThumbnailLimitError,
    generate_ai_thumbnail_for_clip,
)
from worker.compute_adapter import get_compute_profile
from worker.ingest import IngestionError, probe_media, probe_media_url
from worker.manifest import ClipManifest
from worker.matting import render_single_depth_preview_frame
from worker.spatial_layout import compute_smart_text_layout, sync_manifest_from_text_layout
from worker.templates import (
    DEFAULT_TEMPLATE_ID,
    get_allowed_template_pool,
    get_template,
    list_templates,
    normalize_template_selection,
)
from worker.thumbnail import regenerate_thumbnail_from_manifest

router = APIRouter(prefix="/api", tags=["clipu"])

UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming chunks


def _parse_preferred_template_ids_form(raw: Optional[str]) -> list[str] | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid preferred_template_ids JSON: {exc}") from exc
    return [part.strip() for part in text.split(",") if part.strip()]


def _resolve_template_selection_or_422(
    *,
    template_mode: Optional[str] = None,
    template_id: Optional[str] = None,
    preferred_template_ids: Optional[list[str]] = None,
    caption_preset: Optional[str] = None,
) -> tuple[str, str, list[str]]:
    try:
        return normalize_template_selection(
            template_mode=template_mode,
            template_id=template_id,
            preferred_template_ids=preferred_template_ids,
            caption_preset=caption_preset,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _manifest_has_depth(manifest: ClipManifest) -> bool:
    plan = getattr(manifest.captions, "template_plan", None)
    if plan is not None:
        if plan.depth_beats:
            return True
        if any(get_template(seg.template_id).style.has_depth_hero for seg in plan.foreground_segments):
            return True
    tpl_id = manifest.captions.template_id
    if tpl_id and tpl_id != "auto" and get_template(tpl_id).style.has_depth_hero:
        if getattr(manifest, "depth_render_mode", "hero_only") != "front_only":
            return True
    return False


def _job_to_response(job: JobRecord, include_manifests: bool = False) -> JobResponse:
    meta = json.loads(job.source_metadata_json) if job.source_metadata_json else None
    expired = bool(getattr(job, "assets_expired", False))
    raw_pref = getattr(job, "preferred_template_ids_json", None)
    pref_ids: list[str] = []
    if raw_pref:
        try:
            pref_ids = list(json.loads(raw_pref))
        except Exception:
            pref_ids = []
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
        template_id=getattr(job, "template_id", DEFAULT_TEMPLATE_ID) or DEFAULT_TEMPLATE_ID,
        template_mode=getattr(job, "template_mode", "single") or "single",
        preferred_template_ids=pref_ids,
        template_overrides=json.loads(job.template_overrides_json) if getattr(job, "template_overrides_json", None) else None,
        brand_kit_id=getattr(job, "brand_kit_id", None),
        depth_mode=getattr(job, "depth_mode", "selective_burst") or "selective_burst",
        include_nle_kit=bool(getattr(job, "include_nle_kit", False)),
        bake_upfront=bool(getattr(job, "bake_upfront", False)),
        caption_script=job.caption_script,
        show_hook_banner=getattr(job, "show_hook_banner", True),
        enable_hook_reordering=job.enable_hook_reordering,
        enable_silence_trimming=job.enable_silence_trimming,
        enable_audio_polish=bool(getattr(job, "enable_audio_polish", True)),
        enable_dereverb=bool(getattr(job, "enable_dereverb", False)),
        enable_jumpcuts=bool(getattr(job, "enable_jumpcuts", False)),
        enable_dynamic_zooms=bool(getattr(job, "enable_dynamic_zooms", True)),
        enable_sfx=bool(getattr(job, "enable_sfx", True)),
        music_bed=str(getattr(job, "music_bed", "none") or "none"),
        enable_broll=bool(getattr(job, "enable_broll", False)),
        custom_prompt=getattr(job, "custom_prompt", None),
        look_preset=getattr(job, "look_preset", "classic") or "classic",
        look_accent_color=getattr(job, "look_accent_color", None),
        look_subformat=getattr(job, "look_subformat", None),
        output_aspect=getattr(job, "output_aspect", "9:16") or "9:16",
        enable_hook_swap=bool(getattr(job, "enable_hook_swap", True)),
        script_topic=getattr(job, "script_topic", None),
        episode_pack=(json.loads(job.episode_pack_json) if getattr(job, "episode_pack_json", None) else None),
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


@router.get("/templates")
async def get_templates() -> list[dict[str, Any]]:
    """Return all 10 curated motion-typography template specs (with tier tags, font families, and color tokens)."""
    return [t.model_dump() for t in list_templates()]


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
    youtube_url: Optional[str] = Form(default=None),
    template_id: Optional[str] = Form(default=None),
    template_mode: Optional[str] = Form(default=None),
    preferred_template_ids: Optional[str] = Form(default=None),
    depth_mode: str = Form(default="selective_burst"),
    include_nle_kit: bool = Form(default=False),
    bake_upfront: bool = Form(default=False),
    current_user: UserRecord = Depends(get_current_user),
) -> EstimateResponse:
    """Pre-flight credit, multiplier & tier estimate for YouTube URL or uploaded MP4/MOV."""
    settings = get_settings()
    limits = get_tier_limits(current_user.plan_tier)
    source_title = ""
    duration_sec = 0.0
    eff_template_id = template_id
    eff_template_mode = template_mode
    eff_preferred_ids = _parse_preferred_template_ids_form(preferred_template_ids)
    eff_depth_mode = depth_mode
    eff_include_nle = include_nle_kit

    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        try:
            body = EstimateUrlRequest.model_validate(await request.json())
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        resolved_u = body.resolved_url()
        if not resolved_u:
            raise HTTPException(status_code=422, detail="Provide either url or youtube_url")
        eff_template_id = body.template_id
        eff_template_mode = body.template_mode
        eff_preferred_ids = body.preferred_template_ids
        eff_depth_mode = body.depth_mode
        eff_include_nle = body.include_nle_kit
        norm_mode, norm_tid, norm_pref = _resolve_template_selection_or_422(
            template_mode=eff_template_mode,
            template_id=eff_template_id,
            preferred_template_ids=eff_preferred_ids,
        )
        info = await inspect_youtube_url(resolved_u, settings=settings)
        duration_sec = float(info["duration_sec"])
        source_title = str(info.get("title") or "")
    elif file is not None:
        norm_mode, norm_tid, norm_pref = _resolve_template_selection_or_422(
            template_mode=eff_template_mode,
            template_id=eff_template_id,
            preferred_template_ids=eff_preferred_ids,
        )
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
    elif (youtube_url and youtube_url.strip()) or (url and url.strip()):
        norm_mode, norm_tid, norm_pref = _resolve_template_selection_or_422(
            template_mode=eff_template_mode,
            template_id=eff_template_id,
            preferred_template_ids=eff_preferred_ids,
        )
        resolved_u = (youtube_url or url or "").strip()
        info = await inspect_youtube_url(resolved_u, settings=settings)
        duration_sec = float(info["duration_sec"])
        source_title = str(info.get("title") or "")
    else:
        raise HTTPException(status_code=422, detail="Provide either a video file or a url")

    quote = compute_job_pricing(
        plan_tier=current_user.plan_tier,
        duration_sec=duration_sec,
        template_id=norm_tid,
        template_mode=norm_mode,
        preferred_template_ids=norm_pref,
        depth_mode=eff_depth_mode,
        include_nle_kit=eff_include_nle,
    )
    exceeds = duration_sec > (limits.max_minutes * 60.0 + 1.0)
    return EstimateResponse(
        duration_sec=round(duration_sec, 2),
        estimated_credits=quote.estimated_credits,
        multiplier=quote.multiplier,
        user_credit_balance=current_user.credit_balance,
        can_afford=current_user.credit_balance >= quote.estimated_credits,
        will_watermark=limits.watermark,
        max_allowed_minutes=limits.max_minutes,
        plan_tier=current_user.plan_tier,
        exceeds_tier_limit=exceeds,
        tier_eligible=quote.tier_eligible,
        ineligible_code=quote.ineligible_code,
        ineligible_reason=quote.ineligible_reason,
        nle_upgrade_credits_per_clip=NLE_UPGRADE_CREDITS,
        source_title=source_title,
    )


def _extract_single_frame_bgr(video_path: Path, timestamp_sec: float) -> Any:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IngestionError(f"Could not open video for depth preview: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
        idx = max(0, min(max(0, total - 1), int(round(max(0.0, timestamp_sec) * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        if not ok or frame is None:
            raise IngestionError("Failed to decode preview frame")
        return frame
    finally:
        cap.release()


@router.post("/jobs/depth-preview-frame", response_model=DepthPreviewFrameResponse)
async def depth_preview_single_frame(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    url: Optional[str] = Form(default=None),
    template_id: str = Form(default="eclipse_depth"),
    hero_text: str = Form(default="8 MONTHS"),
    timestamp_sec: float = Form(default=2.0),
    _current_user: UserRecord = Depends(get_current_user),
) -> DepthPreviewFrameResponse:
    """Free 1-frame depth behind-speaker preview on the user's own video before upgrading."""
    import cv2

    settings = get_settings()
    eff_url = url
    eff_tpl = template_id
    eff_text = hero_text
    eff_ts = timestamp_sec

    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        body = await request.json()
        eff_url = str(body.get("url") or "")
        eff_tpl = str(body.get("template_id") or "eclipse_depth")
        eff_text = str(body.get("hero_text") or "8 MONTHS")
        eff_ts = float(body.get("timestamp_sec") or 2.0)

    resolved_tpl = get_template(eff_tpl)
    frame_bgr = None

    if file is not None:
        safe_suffix = Path(file.filename or "preview.mp4").suffix or ".mp4"
        fd, tmp_name = tempfile.mkstemp(prefix="clipu_dprev_", suffix=safe_suffix)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            await _stream_upload_to_disk(file, tmp_path, max_bytes=settings.max_upload_bytes)
            frame_bgr = await asyncio.to_thread(_extract_single_frame_bgr, tmp_path, eff_ts)
        finally:
            tmp_path.unlink(missing_ok=True)
    elif eff_url and eff_url.strip():
        from backend.utils.ytdlp_config import build_ytdlp_opts

        def _fetch_url_frame(target_url: str, ts: float):
            import yt_dlp

            opts = build_ytdlp_opts(
                settings=settings,
                base_opts={"quiet": True, "no_warnings": True, "noplaylist": True, "format": "b[height<=720]/b"},
            )
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(target_url, download=False)
            stream_url = str((info or {}).get("url") or "")
            if not stream_url:
                raise IngestionError("No direct stream URL available for single-frame preview.")
            fd, jpg_name = tempfile.mkstemp(prefix="clipu_uf_", suffix=".jpg")
            os.close(fd)
            jpg_path = Path(jpg_name)
            try:
                proc = subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-ss",
                        f"{max(0.0, ts):.2f}",
                        "-i",
                        stream_url,
                        "-vframes",
                        "1",
                        str(jpg_path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                if proc.returncode != 0 or not jpg_path.exists():
                    raise IngestionError(proc.stderr.strip() or "Single-frame URL seek failed")
                img = cv2.imread(str(jpg_path))
                if img is None:
                    raise IngestionError("Failed to decode extracted URL frame")
                return img
            finally:
                jpg_path.unlink(missing_ok=True)

        try:
            frame_bgr = await asyncio.to_thread(_fetch_url_frame, eff_url.strip(), eff_ts)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Depth frame preview failed: {exc}") from exc
    else:
        raise HTTPException(status_code=422, detail="Provide either a video file or a url")

    jpg_bytes, used_real = await asyncio.to_thread(
        render_single_depth_preview_frame,
        frame_bgr,
        hero_text=eff_text,
        template_id=resolved_tpl.template_id,
        settings=settings,
    )
    b64 = base64.b64encode(jpg_bytes).decode("ascii")
    return DepthPreviewFrameResponse(
        image_base64=f"data:image/jpeg;base64,{b64}",
        template_id=resolved_tpl.template_id,
        hero_text=(eff_text or "8 MONTHS").strip().upper()[:24],
        used_real_matte=used_real,
        message=(
            "1-frame depth preview ready. Upgrade to Starter/Creator to export full 1080p Depth clips."
            if used_real
            else "1-frame layout preview ready (portrait weights not cached locally)."
        ),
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
    enable_audio_polish: bool = True,
    enable_dereverb: bool = False,
    enable_jumpcuts: bool = False,
    enable_dynamic_zooms: bool = True,
    enable_sfx: bool = True,
    music_bed: str = "none",
    enable_broll: bool | None = None,
    custom_prompt: str | None = None,
    generate_episode_pack: bool = False,
    template_id: str | None = None,
    template_mode: str | None = None,
    preferred_template_ids: list[str] | None = None,
    template_overrides: dict[str, Any] | None = None,
    brand_kit_id: str | None = None,
    depth_mode: str = "selective_burst",
    include_nle_kit: bool = False,
    bake_upfront: bool = False,
    look_preset: str = "auto",
    look_accent_color: str | None = None,
    look_subformat: str | None = None,
    output_aspect: str | None = None,
    full_clip: bool = False,
    enable_hook_swap: bool = True,
    brief_constraints: dict[str, Any] | None = None,
    opening_photo_paths: list[str] | None = None,
    script_topic: str | None = None,
    script_text: str | None = None,
) -> JobRecord:
    """Enforce tier gating, multipliers, active job caps, & atomic conditional credit deduction."""
    norm_mode, norm_tid, norm_pref = _resolve_template_selection_or_422(
        template_mode=template_mode,
        template_id=template_id,
        preferred_template_ids=preferred_template_ids,
        caption_preset=caption_preset,
    )
    limits = get_tier_limits(current_user.plan_tier)
    if source_duration_sec > (limits.max_minutes * 60.0 + 1.0):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Video duration ({source_duration_sec / 60.0:.1f} min) exceeds your "
                f"{current_user.plan_tier} plan cap of {limits.max_minutes} minutes."
            ),
        )

    raw_dmode = (depth_mode or "selective_burst").strip().lower()
    merged_overrides = dict(template_overrides or {})
    if generate_episode_pack:
        merged_overrides["generate_episode_pack"] = True
    if raw_dmode == "front_only":
        merged_overrides["depth_render_mode"] = "front_only"
        norm_depth_mode = "selective_burst"
    elif raw_dmode == "hero_only":
        norm_depth_mode = "selective_burst"
    elif raw_dmode == "full_clip":
        norm_depth_mode = "full_clip"
    else:
        norm_depth_mode = "selective_burst"

    resolved_brand_kit_id = (brand_kit_id or "").strip() or None
    if resolved_brand_kit_id:
        kit = (
            await session.execute(
                select(BrandKitRecord).where(
                    BrandKitRecord.id == resolved_brand_kit_id,
                    BrandKitRecord.user_id == current_user.id,
                )
            )
        ).scalar_one_or_none()
        if not kit:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Brand kit not found")
        merged_overrides = {**(kit.overrides_json or {}), **merged_overrides}

    custom_font_id = str(merged_overrides.get("custom_font_id") or "").strip()
    if custom_font_id:
        if (current_user.plan_tier or "free").strip().lower() != "pro":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail={
                    "code": "FONT_REQUIRES_PRO",
                    "message": "Custom .ttf/.otf fonts require a Pro pack.",
                },
            )
        font_row = (
            await session.execute(
                select(UserFontRecord).where(
                    UserFontRecord.id == custom_font_id,
                    UserFontRecord.user_id == current_user.id,
                )
            )
        ).scalar_one_or_none()
        if not font_row:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Custom font not found")
        merged_overrides["custom_font_object_key"] = font_row.object_key
        merged_overrides["font_name"] = font_row.font_name

    is_script_only = source_type in ("script", "voiceover", "topic")
    quote = compute_job_pricing(
        plan_tier=current_user.plan_tier,
        duration_sec=source_duration_sec,
        template_id=norm_tid,
        template_mode=norm_mode,
        preferred_template_ids=norm_pref,
        depth_mode=norm_depth_mode,
        include_nle_kit=include_nle_kit,
        look_preset=look_preset,
        script_only=is_script_only,
    )
    if not quote.tier_eligible:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": quote.ineligible_code,
                "message": quote.ineligible_reason,
            },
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

    cost = quote.estimated_credits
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

    eff_broll = (
        bool(enable_broll)
        if enable_broll is not None
        else (current_user.plan_tier or "free").strip().lower() != "free"
    )
    eff_music = (music_bed or "none").strip().lower()
    if eff_music not in ("none", "auto", "lofi_podcast", "tech_minimal", "cinematic_tension"):
        eff_music = "none"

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
        template_id=norm_tid,
        template_mode=norm_mode,
        preferred_template_ids_json=json.dumps(norm_pref) if norm_pref else None,
        template_overrides_json=json.dumps(merged_overrides) if merged_overrides else None,
        brand_kit_id=resolved_brand_kit_id,
        depth_mode=norm_depth_mode,
        include_nle_kit=bool(include_nle_kit),
        bake_upfront=bool(bake_upfront),
        caption_script=caption_script,
        show_hook_banner=show_hook_banner,
        enable_hook_reordering=enable_hook_reordering,
        enable_silence_trimming=enable_silence_trimming,
        enable_audio_polish=bool(enable_audio_polish),
        enable_dereverb=bool(enable_dereverb),
        enable_jumpcuts=bool(enable_jumpcuts),
        enable_dynamic_zooms=bool(enable_dynamic_zooms),
        enable_sfx=bool(enable_sfx),
        music_bed=eff_music,
        enable_broll=eff_broll,
        custom_prompt=((custom_prompt or "").strip()[:300] or None),
        look_preset=(look_preset or "classic").strip().lower(),
        look_accent_color=(look_accent_color.strip() if look_accent_color else None),
        look_subformat=(look_subformat.strip() if look_subformat else None),
        output_aspect=(output_aspect or "9:16"),
        full_clip=bool(full_clip),
        enable_hook_swap=bool(enable_hook_swap),
        brief_constraints_json=(json.dumps(brief_constraints) if brief_constraints else None),
        opening_photo_paths_json=(json.dumps(opening_photo_paths) if opening_photo_paths else None),
        script_topic=(script_topic.strip()[:400] if script_topic and script_topic.strip() else None),
        script_text=(script_text.strip()[:8000] if script_text and script_text.strip() else None),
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
            metadata_json={
                "source_type": source_type,
                "duration_sec": round(source_duration_sec, 2),
                "multiplier": quote.multiplier,
                "depth_mode": job.depth_mode,
                "include_nle_kit": job.include_nle_kit,
            },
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
    template_id: Optional[str] = Form(default=None),
    template_mode: Optional[str] = Form(default=None),
    preferred_template_ids: Optional[str] = Form(default=None),
    brand_kit_id: Optional[str] = Form(default=None),
    template_overrides_json: Optional[str] = Form(default=None),
    depth_mode: str = Form(default="selective_burst"),
    include_nle_kit: bool = Form(default=False),
    bake_upfront: bool = Form(default=False),
    caption_script: str = Form(default="original"),
    show_hook_banner: bool = Form(default=True),
    enable_hook_reordering: bool = Form(default=False),
    enable_silence_trimming: bool = Form(default=False),
    enable_audio_polish: bool = Form(default=True),
    enable_dereverb: bool = Form(default=False),
    enable_jumpcuts: bool = Form(default=False),
    enable_dynamic_zooms: bool = Form(default=True),
    enable_sfx: bool = Form(default=True),
    music_bed: str = Form(default="none"),
    enable_broll: Optional[bool] = Form(default=None),
    custom_prompt: Optional[str] = Form(default=None),
    generate_episode_pack: bool = Form(default=False),
    look_preset: str = Form(default="auto"),
    look_accent_color: Optional[str] = Form(default=None),
    look_subformat: Optional[str] = Form(default=None),
    output_aspect: Optional[str] = Form(default=None),
    full_clip: bool = Form(default=False),
    enable_hook_swap: bool = Form(default=True),
    brief_constraints_json: Optional[str] = Form(default=None),
    opening_photo_paths_json: Optional[str] = Form(default=None),
    script_topic: Optional[str] = Form(default=None),
    script_text: Optional[str] = Form(default=None),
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

    parsed_overrides = json.loads(template_overrides_json) if template_overrides_json else None
    parsed_preferred = _parse_preferred_template_ids_form(preferred_template_ids)
    parsed_brief = json.loads(brief_constraints_json) if brief_constraints_json else None
    parsed_photos = json.loads(opening_photo_paths_json) if opening_photo_paths_json else None
    eff_look = (look_preset or "auto").strip().lower()
    is_faceless = eff_look in ("explainer", "retro", "vox_collage")
    # Validate template_mode / preferred_template_ids upfront before writing large upload to disk
    _resolve_template_selection_or_422(
        template_mode=template_mode,
        template_id=template_id,
        preferred_template_ids=parsed_preferred,
        caption_preset=caption_preset,
    )
    job_id = f"job_{uuid.uuid4().hex[:10]}"
    if file is not None:
        _check_content_length_413(request, settings.max_upload_bytes)
        safe_name = Path(file.filename or "upload.mp4").name
        upload_path = settings.uploads_dir / f"{job_id}_{safe_name}"
        await _stream_upload_to_disk(file, upload_path, max_bytes=settings.max_upload_bytes)
        src_ext = upload_path.suffix.lower()
        is_vo_upload = is_faceless and src_ext in (".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac")
        try:
            meta = await asyncio.to_thread(probe_media, upload_path)
            src_dur = float(meta.duration or 30.0)
        except Exception as exc:
            if not is_vo_upload:
                upload_path.unlink(missing_ok=True)
                raise HTTPException(status_code=400, detail=f"Invalid video upload: {exc}") from exc
            src_dur = 30.0

        try:
            job = await _atomic_create_and_debit_job(
                session=session,
                current_user=current_user,
                job_id=job_id,
                source_type=("voiceover" if is_vo_upload else "upload"),
                source_value=str(upload_path),
                original_filename=safe_name,
                target_clips=target_clips,
                max_duration_sec=max_duration_sec,
                pacing_mode=pacing_mode,
                stt_mode=stt_mode,
                caption_preset=caption_preset,
                template_id=template_id,
                template_mode=template_mode,
                preferred_template_ids=parsed_preferred,
                template_overrides=parsed_overrides,
                brand_kit_id=brand_kit_id,
                depth_mode=depth_mode,
                include_nle_kit=include_nle_kit,
                bake_upfront=bake_upfront,
                caption_script=caption_script,
                show_hook_banner=show_hook_banner,
                enable_hook_reordering=enable_hook_reordering,
                enable_silence_trimming=enable_silence_trimming,
                enable_audio_polish=enable_audio_polish,
                enable_dereverb=enable_dereverb,
                enable_jumpcuts=enable_jumpcuts,
                enable_dynamic_zooms=enable_dynamic_zooms,
                enable_sfx=enable_sfx,
                music_bed=music_bed,
                enable_broll=enable_broll,
                custom_prompt=custom_prompt,
                generate_episode_pack=generate_episode_pack,
                source_duration_sec=src_dur,
                look_preset=eff_look,
                look_accent_color=look_accent_color,
                look_subformat=look_subformat,
                output_aspect=output_aspect,
                full_clip=full_clip,
                enable_hook_swap=enable_hook_swap,
                brief_constraints=parsed_brief,
                opening_photo_paths=parsed_photos,
                script_topic=script_topic,
                script_text=script_text,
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
            template_id=template_id,
            template_mode=template_mode,
            preferred_template_ids=parsed_preferred,
            template_overrides=parsed_overrides,
            brand_kit_id=brand_kit_id,
            depth_mode=depth_mode,
            include_nle_kit=include_nle_kit,
            bake_upfront=bake_upfront,
            caption_script=caption_script,
            show_hook_banner=show_hook_banner,
            enable_hook_reordering=enable_hook_reordering,
            enable_silence_trimming=enable_silence_trimming,
            enable_audio_polish=enable_audio_polish,
            enable_dereverb=enable_dereverb,
            enable_jumpcuts=enable_jumpcuts,
            enable_dynamic_zooms=enable_dynamic_zooms,
            enable_sfx=enable_sfx,
            music_bed=music_bed,
            enable_broll=enable_broll,
            custom_prompt=custom_prompt,
            generate_episode_pack=generate_episode_pack,
            source_duration_sec=float(info["duration_sec"]),
            look_preset=eff_look,
            look_accent_color=look_accent_color,
            look_subformat=look_subformat,
            output_aspect=output_aspect,
            full_clip=full_clip,
            enable_hook_swap=enable_hook_swap,
            brief_constraints=parsed_brief,
            opening_photo_paths=parsed_photos,
            script_topic=script_topic,
            script_text=script_text,
        )
    elif is_faceless and ((script_topic and script_topic.strip()) or (script_text and script_text.strip())):
        job = await _atomic_create_and_debit_job(
            session=session,
            current_user=current_user,
            job_id=job_id,
            source_type="script",
            source_value="",
            original_filename=(script_topic or "script")[:120],
            target_clips=1,
            max_duration_sec=max_duration_sec,
            pacing_mode=pacing_mode,
            stt_mode=stt_mode,
            caption_preset=caption_preset,
            template_id=template_id,
            template_mode=template_mode,
            preferred_template_ids=parsed_preferred,
            template_overrides=parsed_overrides,
            brand_kit_id=brand_kit_id,
            depth_mode=depth_mode,
            include_nle_kit=include_nle_kit,
            bake_upfront=True,
            caption_script=caption_script,
            show_hook_banner=show_hook_banner,
            enable_hook_reordering=enable_hook_reordering,
            enable_silence_trimming=enable_silence_trimming,
            enable_audio_polish=enable_audio_polish,
            enable_dereverb=enable_dereverb,
            enable_jumpcuts=enable_jumpcuts,
            enable_dynamic_zooms=enable_dynamic_zooms,
            enable_sfx=enable_sfx,
            music_bed=music_bed,
            enable_broll=enable_broll,
            custom_prompt=custom_prompt,
            generate_episode_pack=generate_episode_pack,
            source_duration_sec=30.0,
            look_preset=eff_look,
            look_accent_color=look_accent_color,
            look_subformat=look_subformat,
            output_aspect=output_aspect,
            full_clip=full_clip,
            enable_hook_swap=False,
            brief_constraints=parsed_brief,
            opening_photo_paths=parsed_photos,
            script_topic=script_topic,
            script_text=script_text,
        )
    else:
        raise HTTPException(status_code=422, detail="Provide a video file, a url, or script_topic/script_text for faceless looks")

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
    template_id: Optional[str] = Form(default=None),
    template_mode: Optional[str] = Form(default=None),
    preferred_template_ids: Optional[str] = Form(default=None),
    brand_kit_id: Optional[str] = Form(default=None),
    template_overrides_json: Optional[str] = Form(default=None),
    depth_mode: str = Form(default="selective_burst"),
    include_nle_kit: bool = Form(default=False),
    bake_upfront: bool = Form(default=False),
    caption_script: str = Form(default="original"),
    show_hook_banner: bool = Form(default=True),
    enable_hook_reordering: bool = Form(default=False),
    enable_silence_trimming: bool = Form(default=False),
    enable_audio_polish: bool = Form(default=True),
    enable_dereverb: bool = Form(default=False),
    enable_jumpcuts: bool = Form(default=False),
    enable_dynamic_zooms: bool = Form(default=True),
    enable_sfx: bool = Form(default=True),
    music_bed: str = Form(default="none"),
    enable_broll: Optional[bool] = Form(default=None),
    custom_prompt: Optional[str] = Form(default=None),
    generate_episode_pack: bool = Form(default=False),
    look_preset: str = Form(default="auto"),
    look_accent_color: Optional[str] = Form(default=None),
    look_subformat: Optional[str] = Form(default=None),
    output_aspect: Optional[str] = Form(default=None),
    full_clip: bool = Form(default=False),
    enable_hook_swap: bool = Form(default=True),
    brief_constraints_json: Optional[str] = Form(default=None),
    opening_photo_paths_json: Optional[str] = Form(default=None),
    script_topic: Optional[str] = Form(default=None),
    script_text: Optional[str] = Form(default=None),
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
    parsed_overrides = json.loads(template_overrides_json) if template_overrides_json else None
    parsed_preferred = _parse_preferred_template_ids_form(preferred_template_ids)
    parsed_brief = json.loads(brief_constraints_json) if brief_constraints_json else None
    parsed_photos = json.loads(opening_photo_paths_json) if opening_photo_paths_json else None
    eff_look = (look_preset or "auto").strip().lower()
    is_faceless = eff_look in ("explainer", "retro", "vox_collage")
    # Validate template_mode / preferred_template_ids upfront before writing large upload to disk
    _resolve_template_selection_or_422(
        template_mode=template_mode,
        template_id=template_id,
        preferred_template_ids=parsed_preferred,
        caption_preset=caption_preset,
    )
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
            template_id=template_id,
            template_mode=template_mode,
            preferred_template_ids=parsed_preferred,
            template_overrides=parsed_overrides,
            brand_kit_id=brand_kit_id,
            depth_mode=depth_mode,
            include_nle_kit=include_nle_kit,
            bake_upfront=bake_upfront,
            caption_script=caption_script,
            show_hook_banner=show_hook_banner,
            enable_hook_reordering=enable_hook_reordering,
            enable_silence_trimming=enable_silence_trimming,
            enable_audio_polish=enable_audio_polish,
            enable_dereverb=enable_dereverb,
            enable_jumpcuts=enable_jumpcuts,
            enable_dynamic_zooms=enable_dynamic_zooms,
            enable_sfx=enable_sfx,
            music_bed=music_bed,
            enable_broll=enable_broll,
            custom_prompt=custom_prompt,
            generate_episode_pack=generate_episode_pack,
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
    raw_url = (payload.youtube_url or payload.url or "").strip()
    eff_look = (payload.look_preset or "auto").strip().lower()
    is_faceless = eff_look in ("explainer", "retro", "vox_collage")
    has_script = bool((payload.script_topic and payload.script_topic.strip()) or (payload.script_text and payload.script_text.strip()))
    if payload.r2_object_key and payload.r2_object_key.strip():
        r2_key = payload.r2_object_key.strip()
        src_dur = await _probe_r2_upload_duration(r2_key, current_user=current_user, settings=settings)
        source_type = "r2"
        source_value = r2_key
        orig_name = Path(payload.original_filename or r2_key).name[:250]
    elif raw_url:
        clean_url = raw_url
        info = await inspect_youtube_url(clean_url, settings=settings)
        src_dur = float(info["duration_sec"])
        source_type = "url"
        source_value = clean_url
        orig_name = str(info.get("title") or clean_url)[:250]
    elif is_faceless and has_script:
        source_type = "script"
        source_value = ""
        src_dur = 30.0
        orig_name = (payload.script_topic or "script")[:120]
    else:
        raise HTTPException(status_code=422, detail="Provide either url, r2_object_key, or script_topic/script_text for faceless looks")

    job = await _atomic_create_and_debit_job(
        session=session,
        current_user=current_user,
        job_id=job_id,
        source_type=source_type,
        source_value=source_value,
        original_filename=orig_name,
        target_clips=(1 if source_type == "script" else payload.target_clips),
        max_duration_sec=float(payload.max_duration_sec),
        pacing_mode=payload.pacing_mode,
        stt_mode=payload.stt_mode,
        caption_preset=payload.caption_preset,
        template_id=payload.template_id,
        template_mode=payload.template_mode,
        preferred_template_ids=payload.preferred_template_ids,
        template_overrides=payload.template_overrides,
        brand_kit_id=payload.brand_kit_id,
        depth_mode=payload.depth_mode,
        include_nle_kit=payload.include_nle_kit,
        bake_upfront=(True if source_type == "script" else payload.bake_upfront),
        caption_script=payload.caption_script,
        show_hook_banner=payload.show_hook_banner,
        enable_hook_reordering=payload.enable_hook_reordering,
        enable_silence_trimming=payload.enable_silence_trimming,
        enable_audio_polish=payload.enable_audio_polish,
        enable_dereverb=payload.enable_dereverb,
        enable_jumpcuts=payload.enable_jumpcuts,
        enable_dynamic_zooms=payload.enable_dynamic_zooms,
        enable_sfx=payload.enable_sfx,
        music_bed=payload.music_bed,
        enable_broll=payload.enable_broll,
        custom_prompt=payload.custom_prompt,
        generate_episode_pack=payload.generate_episode_pack,
        source_duration_sec=src_dur,
        look_preset=eff_look,
        look_accent_color=payload.look_accent_color,
        look_subformat=payload.look_subformat,
        output_aspect=payload.output_aspect,
        full_clip=payload.full_clip,
        enable_hook_swap=(False if source_type == "script" else payload.enable_hook_swap),
        brief_constraints=payload.brief_constraints,
        opening_photo_paths=payload.opening_photo_paths,
        script_topic=payload.script_topic,
        script_text=payload.script_text,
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
    manifest.watermark = bool(job.is_watermarked or get_tier_limits(current_user.plan_tier).watermark)
    norm_mode, norm_tid, norm_pref = _resolve_template_selection_or_422(
        template_mode=manifest.captions.template_mode,
        template_id=manifest.captions.template_id,
        preferred_template_ids=manifest.captions.preferred_template_ids,
        caption_preset=manifest.captions.preset,
    )
    manifest.captions.template_mode = norm_mode  # type: ignore[assignment]
    manifest.captions.preferred_template_ids = norm_pref
    if norm_mode == "single":
        manifest.captions.template_id = norm_tid
    elif manifest.captions.template_plan is not None:
        manifest.captions.template_id = manifest.captions.template_plan.body_template_id
    else:
        manifest.captions.template_id = norm_tid

    eff_dmode = (
        "full_clip"
        if getattr(manifest, "depth_render_mode", "hero_only") == "full_behind"
        else manifest.depth_mode
    )
    rerender_quote = compute_job_pricing(
        plan_tier=current_user.plan_tier,
        duration_sec=60.0,
        template_id=manifest.captions.template_id,
        template_mode=norm_mode,
        preferred_template_ids=norm_pref,
        has_depth_in_plan=_manifest_has_depth(manifest),
        depth_mode=eff_dmode,
    )
    if not rerender_quote.tier_eligible:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": rerender_quote.ineligible_code,
                "message": rerender_quote.ineligible_reason,
            },
        )
    clip.template_id = manifest.captions.template_id
    clip.template_mode = norm_mode
    clip.preferred_template_ids_json = json.dumps(norm_pref) if norm_pref else None
    clip.template_plan_json = (
        manifest.captions.template_plan.model_dump_json()
        if manifest.captions.template_plan is not None
        else None
    )
    clip.template_overrides_json = (
        json.dumps(manifest.captions.template_overrides)
        if manifest.captions.template_overrides
        else None
    )
    clip.layout_revision = int(getattr(clip, "layout_revision", 1) or 1) + 1
    if payload.rerender:
        clip.render_state = "baking"
    else:
        clip.render_state = "dirty_layout"
    await session.commit()

    if payload.rerender:
        try:
            version = await run_selective_rerender(job_id, clip_id, manifest)
        except Exception:
            clip.render_state = "bake_failed"
            await session.commit()
            raise
        await session.refresh(clip)
    else:
        manifest.save(clip.manifest_path)
        version = clip.render_version

    return RerenderResponse(
        job_id=job_id,
        clip_id=clip_id,
        render_version=version,
        video_url=f"/api/jobs/{job_id}/clips/{clip_id}/video?v={version}",
        render_state=getattr(clip, "render_state", "baked_current") or "baked_current",
        layout_revision=int(getattr(clip, "layout_revision", 1) or 1),
        baked_revision=int(getattr(clip, "baked_revision", 0) or 0),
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


class RerenderBody(BaseModel):
    template_id: Optional[str] = None
    template_mode: Optional[str] = None
    preferred_template_ids: Optional[list[str]] = None
    template_overrides: Optional[dict[str, Any]] = None


@router.post("/jobs/{job_id}/clips/{clip_id}/rerender", response_model=RerenderResponse)
async def trigger_rerender(
    job_id: str,
    clip_id: str,
    payload: Optional[RerenderBody] = Body(default=None),
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> RerenderResponse:
    clip, job = await _get_tenant_clip_and_job_or_404(session, current_user.id, job_id, clip_id)
    if job.assets_expired:
        raise HTTPException(status_code=410, detail="Clip assets have expired")
    manifest = ClipManifest.load(clip.manifest_path)
    manifest.watermark = bool(job.is_watermarked or get_tier_limits(current_user.plan_tier).watermark)
    if payload is not None:
        if payload.template_overrides is not None:
            manifest.captions.template_overrides = dict(payload.template_overrides)
            clip.template_overrides_json = json.dumps(manifest.captions.template_overrides)

        has_tpl_change = (
            payload.template_mode is not None
            or payload.preferred_template_ids is not None
            or payload.template_id is not None
        )
        if has_tpl_change:
            norm_mode, norm_tid, norm_pref = _resolve_template_selection_or_422(
                template_mode=payload.template_mode,
                template_id=payload.template_id,
                preferred_template_ids=payload.preferred_template_ids,
                caption_preset=manifest.captions.preset,
            )
            rerender_quote = compute_job_pricing(
                plan_tier=current_user.plan_tier,
                duration_sec=60.0,
                template_id=norm_tid,
                template_mode=norm_mode,
                preferred_template_ids=norm_pref,
                depth_mode=(
                    "full_clip"
                    if getattr(manifest, "depth_render_mode", "hero_only") == "full_behind"
                    else manifest.depth_mode
                ),
            )
            if not rerender_quote.tier_eligible:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail={
                        "code": rerender_quote.ineligible_code,
                        "message": rerender_quote.ineligible_reason,
                    },
                )
            manifest.captions.template_mode = norm_mode  # type: ignore[assignment]
            manifest.captions.preferred_template_ids = norm_pref
            clip.template_mode = norm_mode
            clip.preferred_template_ids_json = json.dumps(norm_pref) if norm_pref else None

            if norm_mode in ("auto", "auto_preferred"):
                from worker.director import apply_director_plan_to_manifest

                pool = get_allowed_template_pool(
                    template_mode=norm_mode,
                    template_id=norm_tid,
                    preferred_template_ids=norm_pref,
                    plan_tier=current_user.plan_tier,
                )
                await apply_director_plan_to_manifest(
                    manifest=manifest,
                    mode=norm_mode,
                    allowed_template_ids=pool,
                    settings=get_settings(),
                )
                clip.template_id = manifest.captions.template_id
                clip.template_plan_json = (
                    manifest.captions.template_plan.model_dump_json()
                    if manifest.captions.template_plan is not None
                    else None
                )
            else:
                manifest.captions.template_plan = None
                manifest.captions.template_id = norm_tid
                clip.template_id = norm_tid
                clip.template_plan_json = None
            manifest.text_layout = compute_smart_text_layout(manifest=manifest)
            clip.text_layout_json = manifest.text_layout.model_dump_json()
            clip.layout_revision = int(getattr(clip, "layout_revision", 1) or 1) + 1
        else:
            rerender_quote = compute_job_pricing(
                plan_tier=current_user.plan_tier,
                duration_sec=60.0,
                template_id=manifest.captions.template_id,
                template_mode=manifest.captions.template_mode,
                preferred_template_ids=manifest.captions.preferred_template_ids,
                has_depth_in_plan=_manifest_has_depth(manifest),
                depth_mode=(
                    "full_clip"
                    if getattr(manifest, "depth_render_mode", "hero_only") == "full_behind"
                    else manifest.depth_mode
                ),
            )
            if not rerender_quote.tier_eligible:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail={
                        "code": rerender_quote.ineligible_code,
                        "message": rerender_quote.ineligible_reason,
                    },
                )
    clip.render_state = "baking"
    await session.commit()
    try:
        version = await run_selective_rerender(job_id, clip_id, manifest)
    except Exception:
        clip.render_state = "bake_failed"
        await session.commit()
        raise
    await session.refresh(clip)
    return RerenderResponse(
        job_id=job_id,
        clip_id=clip_id,
        render_version=version,
        video_url=f"/api/jobs/{job_id}/clips/{clip_id}/video?v={version}",
        render_state=getattr(clip, "render_state", "baked_current") or "baked_current",
        layout_revision=int(getattr(clip, "layout_revision", 1) or 1),
        baked_revision=int(getattr(clip, "baked_revision", 0) or 0),
        manifest=ClipManifest.load(clip.manifest_path),
    )


@router.post("/clips/{clip_id}/rerender", response_model=RerenderResponse)
async def trigger_rerender_shortcut(
    clip_id: str,
    job_id: Optional[str] = Query(default=None),
    payload: Optional[RerenderBody] = Body(default=None),
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> RerenderResponse:
    clip, _ = await resolve_tenant_clip_and_job(session, current_user.id, clip_id, job_id)
    return await trigger_rerender(clip.job_id, clip.clip_id, payload, current_user, session)


@router.patch("/jobs/{job_id}/clips/{clip_id}/text-layout", response_model=TextLayoutResponse)
async def patch_clip_text_layout(
    job_id: str,
    clip_id: str,
    payload: UpdateTextLayoutRequest,
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> TextLayoutResponse:
    """Instant non-rendering save of dragged/scaled/rotated text_layout coordinates & lines."""
    clip, job = await _get_tenant_clip_and_job_or_404(session, current_user.id, job_id, clip_id)
    if job.assets_expired:
        raise HTTPException(status_code=410, detail="Clip assets have expired")

    tl = payload.text_layout
    has_behind_depth = any(
        b.layer == "behind" and not b.promote_to_front
        for b in (tl.depth_beats or [])
    )
    if has_behind_depth and (current_user.plan_tier or "free").strip().lower() == "free":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "DEPTH_REQUIRES_PAID",
                "message": "Depth behind-speaker placement requires a Starter, Creator, or Pro plan.",
            },
        )

    manifest = ClipManifest.load(clip.manifest_path) if Path(clip.manifest_path).exists() else None
    if manifest is not None:
        manifest.text_layout = tl
        sync_manifest_from_text_layout(manifest)
        manifest.save(clip.manifest_path)

    clip.text_layout_json = tl.model_dump_json()
    clip.layout_revision = int(getattr(clip, "layout_revision", 1) or 1) + 1
    clip.render_state = "dirty_layout"
    await session.commit()
    return TextLayoutResponse(
        job_id=job_id,
        clip_id=clip_id,
        render_state=clip.render_state,
        layout_revision=clip.layout_revision,
        baked_revision=int(getattr(clip, "baked_revision", 0) or 0),
        text_layout=tl,
    )


@router.patch("/clips/{clip_id}/text-layout", response_model=TextLayoutResponse)
async def patch_clip_text_layout_shortcut(
    clip_id: str,
    payload: UpdateTextLayoutRequest,
    job_id: Optional[str] = Query(default=None),
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> TextLayoutResponse:
    clip, _ = await resolve_tenant_clip_and_job(session, current_user.id, clip_id, job_id)
    return await patch_clip_text_layout(clip.job_id, clip.clip_id, payload, current_user, session)


@router.post("/jobs/{job_id}/clips/{clip_id}/bake", response_model=RerenderResponse)
async def bake_clip_endpoint(
    job_id: str,
    clip_id: str,
    payload: Optional[BakeClipRequest] = Body(default=None),
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> RerenderResponse:
    """Fast Deferred HD Bake over retained clean_reframed.mp4 (and cached depth_matte.mp4)."""
    clip, job = await _get_tenant_clip_and_job_or_404(session, current_user.id, job_id, clip_id)
    if job.assets_expired:
        raise HTTPException(status_code=410, detail="Clip assets have expired")

    manifest = ClipManifest.load(clip.manifest_path)
    manifest.watermark = bool(job.is_watermarked or get_tier_limits(current_user.plan_tier).watermark)
    if payload is not None and payload.text_layout is not None:
        manifest.text_layout = payload.text_layout
        sync_manifest_from_text_layout(manifest)
        if (
            manifest.text_layout.fx.enable_broll
            and not manifest.text_layout.broll_beats
            and not job.assets_expired
        ):
            try:
                from worker.broll import plan_and_fetch_broll

                clip_dir = Path(clip.rendered_path).parent
                fetched_broll = await plan_and_fetch_broll(
                    transcript_segments=manifest.captions.words,
                    depth_beats=manifest.depth_hero_beats,
                    clip_duration_sec=float(clip.duration_sec or 30.0),
                    clip_dir=clip_dir,
                    enable_broll=True,
                    user_id=current_user.id,
                    job_id=job_id,
                    clip_id=clip_id,
                    settings=get_settings(),
                )
                manifest.text_layout.broll_beats = fetched_broll
            except Exception:
                pass
        clip.text_layout_json = manifest.text_layout.model_dump_json()

    has_behind = any(
        (not b.promote_to_front)
        for b in (manifest.depth_hero_beats or [])
    )
    if has_behind and (current_user.plan_tier or "free").strip().lower() == "free":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "DEPTH_REQUIRES_PAID",
                "message": "Full 1080p Depth behind-speaker export requires a Starter, Creator, or Pro pack.",
            },
        )
    if payload is not None and payload.text_layout is not None:
        clip.layout_revision = int(getattr(clip, "layout_revision", 1) or 1) + 1
    clip.render_state = "baking"
    await session.commit()

    try:
        version, used_fast, rematted = await run_deferred_bake(job_id, clip_id, manifest)
    except Exception:
        clip.render_state = "bake_failed"
        await session.commit()
        raise
    await session.refresh(clip)
    return RerenderResponse(
        job_id=job_id,
        clip_id=clip_id,
        render_version=version,
        video_url=f"/api/jobs/{job_id}/clips/{clip_id}/video?v={version}",
        used_fast_bake=used_fast,
        rematted_intervals=rematted,
        render_state=getattr(clip, "render_state", "baked_current") or "baked_current",
        layout_revision=int(getattr(clip, "layout_revision", 1) or 1),
        baked_revision=int(getattr(clip, "baked_revision", 0) or 0),
        manifest=ClipManifest.load(clip.manifest_path),
    )


@router.post("/clips/{clip_id}/bake", response_model=RerenderResponse)
async def bake_clip_shortcut(
    clip_id: str,
    job_id: Optional[str] = Query(default=None),
    payload: Optional[BakeClipRequest] = Body(default=None),
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> RerenderResponse:
    clip, _ = await resolve_tenant_clip_and_job(session, current_user.id, clip_id, job_id)
    return await bake_clip_endpoint(clip.job_id, clip.clip_id, payload, current_user, session)


@router.get("/jobs/{job_id}/clips/{clip_id}/video")
async def stream_rendered_video(
    job_id: str,
    clip_id: str,
    aspect: Optional[str] = Query(default=None),
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> FileResponse:
    clip, job = await _get_tenant_clip_and_job_or_404(session, current_user.id, job_id, clip_id)
    if job.assets_expired:
        raise HTTPException(status_code=410, detail="Clip assets have expired")
    if aspect == "16:9":
        p169 = getattr(clip, "rendered_16x9_path", None)
        if p169 and Path(p169).exists():
            return FileResponse(Path(p169), media_type="video/mp4")
        raise HTTPException(status_code=404, detail="16:9 rendered video not found")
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
    elif kind == "ai_9x16":
        path = clip_dir / "thumbnail_ai_9x16.jpg"
    elif kind == "ai_16x9":
        path = clip_dir / "thumbnail_ai_16x9.jpg"
    elif kind.startswith("ai_"):
        raw_idx = kind.split("_", 1)[1]
        if not raw_idx.isdigit():
            raise HTTPException(status_code=400, detail="Invalid AI thumbnail index")
        path = clip_dir / f"thumb_ai_{int(raw_idx)}.jpg"
    elif kind.startswith("candidate_"):
        raw_idx = kind.split("_", 1)[1]
        if not raw_idx.isdigit():
            raise HTTPException(status_code=400, detail="Invalid candidate thumbnail index")
        path = clip_dir / f"thumb_candidate_{int(raw_idx)}.jpg"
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


@router.post("/jobs/{job_id}/clips/{clip_id}/thumbnail/ai", response_model=AiThumbnailResponse)
async def generate_ai_clip_thumbnail(
    job_id: str,
    clip_id: str,
    payload: Optional[AiThumbnailGenerateRequest] = Body(default=None),
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> AiThumbnailResponse:
    """Strictly on-demand AI 9:16 cover generation from thumbnail_clean.jpg (primary + fallback model)."""
    settings = get_settings()
    clip, job = await _get_tenant_clip_and_job_or_404(session, current_user.id, job_id, clip_id)
    if job.assets_expired:
        raise HTTPException(status_code=410, detail="Clip assets have expired")

    manifest = ClipManifest.load(clip.manifest_path)
    clip_dir = Path(clip.rendered_path).parent

    try:
        res = await generate_ai_thumbnail_for_clip(
            manifest=manifest,
            clip_dir=clip_dir,
            style_hint=payload.style_hint if payload else None,
            style_preset=payload.style_preset if payload else None,
            headline_text=payload.headline_text if payload else None,
            headline_override=payload.headline_override if payload else None,
            custom_prompt=payload.custom_prompt if payload else None,
            aspect_ratio=payload.aspect_ratio if payload else "9:16",
            regenerate=bool(payload.regenerate) if payload else False,
            settings=settings,
        )
    except AiThumbnailLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except AiThumbnailError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    if not getattr(res, "cached", False):
        manifest.save(clip.manifest_path)
        storage = get_storage_backend(settings)
        if storage.backend_name == "r2":
            active_text_path = clip_dir / "thumbnail_text.jpg"
            if active_text_path.exists():
                clip.thumb_text_object_key = await asyncio.to_thread(
                    storage.upload_clip_file,
                    current_user.id,
                    job_id,
                    clip_id,
                    "thumbnail_text.jpg",
                    active_text_path,
                    "image/jpeg",
                )

        clip.render_version += 1
        job.openrouter_cost_usd = round(float(job.openrouter_cost_usd or 0.0) + res.cost_usd, 6)
        await session.commit()

    v = clip.render_version
    ai_9x16_url = (
        f"/api/jobs/{job_id}/clips/{clip_id}/thumbnail?kind=ai_9x16&v={v}"
        if (clip_dir / "thumbnail_ai_9x16.jpg").exists()
        else ""
    )
    ai_16x9_url = (
        f"/api/jobs/{job_id}/clips/{clip_id}/thumbnail?kind=ai_16x9&v={v}"
        if (clip_dir / "thumbnail_ai_16x9.jpg").exists()
        else ""
    )
    max_limit = max(1, int(settings.max_ai_thumbs_per_clip))
    aspect = getattr(res, "aspect_ratio", "9:16") or "9:16"
    img_kind = (
        "ai_16x9"
        if aspect == "16:9" and (clip_dir / "thumbnail_ai_16x9.jpg").exists()
        else ("ai_9x16" if getattr(res, "cached", False) and (clip_dir / "thumbnail_ai_9x16.jpg").exists() else f"ai_{res.ai_generation_count}")
    )
    return AiThumbnailResponse(
        job_id=job_id,
        clip_id=clip_id,
        aspect_ratio=aspect,
        cached=bool(getattr(res, "cached", False)),
        image_url=f"/api/jobs/{job_id}/clips/{clip_id}/thumbnail?kind={img_kind}&v={v}",
        thumbnail_url=f"/api/jobs/{job_id}/clips/{clip_id}/thumbnail?kind=text&v={v}",
        thumbnail_clean_url=f"/api/jobs/{job_id}/clips/{clip_id}/thumbnail?kind=clean&v={v}",
        thumbnail_ai_9x16_url=ai_9x16_url,
        thumbnail_ai_16x9_url=ai_16x9_url,
        model_used=res.model_used,
        cost_usd=res.cost_usd,
        ai_generation_count=res.ai_generation_count,
        remaining_for_clip=res.remaining_for_clip,
        ai_thumb_count=res.ai_generation_count,
        ai_thumb_limit=max_limit,
        thumbnail=manifest.thumbnail,
    )


@router.post("/clips/{clip_id}/thumbnail/ai", response_model=AiThumbnailResponse)
async def generate_ai_clip_thumbnail_shortcut(
    clip_id: str,
    payload: Optional[AiThumbnailGenerateRequest] = Body(default=None),
    job_id: Optional[str] = Query(default=None),
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> AiThumbnailResponse:
    resolved_job_id = job_id or (payload.job_id if payload else None) or None
    clip, _ = await resolve_tenant_clip_and_job(session, current_user.id, clip_id, resolved_job_id)
    return await generate_ai_clip_thumbnail(clip.job_id, clip.clip_id, payload, current_user, session)


@router.get("/looks", response_model=LooksListResponse)
async def list_looks_endpoint(
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> LooksListResponse:
    """Return all 9 built-in art-directed Look Presets + user's cloned CustomLooks."""
    from worker.look_presets import LOOK_PRESETS, LookPresetConfig

    items: list[LookPresetSummary] = [
        LookPresetSummary(
            preset_id="auto",
            display_name="Auto (Smart Director)",
            tagline="Automatically classifies comedy, movie, cartoon, song, or podcast & matches effects.",
            default_aspect="9:16",
            supported_aspects=["9:16", "1:1", "16:9"],
            matting_requirement="hero_only",
            accent_hex="#E54826",
            is_faceless=False,
            is_custom=False,
        )
    ]
    for pid, cfg in LOOK_PRESETS.items():
        if pid == "classic":
            continue
        items.append(
            LookPresetSummary(
                preset_id=cfg.preset_id,
                display_name=cfg.display_name,
                tagline=cfg.tagline,
                default_aspect=cfg.default_aspect,
                supported_aspects=list(cfg.supported_aspects),
                matting_requirement=cfg.matting_requirement,
                accent_hex=cfg.captions.accent_hex,
                is_faceless=pid in ("explainer", "retro", "vox_collage"),
                is_custom=False,
            )
        )
    custom_rows = (
        await session.execute(
            select(CustomLookRecord)
            .where(CustomLookRecord.user_id == current_user.id)
            .order_by(CustomLookRecord.created_at.desc())
        )
    ).scalars().all()
    for cr in custom_rows:
        try:
            parsed = LookPresetConfig.model_validate_json(cr.preset_config_json)
            items.append(
                LookPresetSummary(
                    preset_id=parsed.preset_id,
                    display_name=cr.name,
                    tagline=parsed.tagline,
                    default_aspect=parsed.default_aspect,
                    supported_aspects=list(parsed.supported_aspects),
                    matting_requirement=parsed.matting_requirement,
                    accent_hex=parsed.captions.accent_hex,
                    is_faceless=False,
                    is_custom=True,
                    custom_id=cr.id,
                )
            )
        except Exception:
            continue
    return LooksListResponse(looks=items)


@router.post("/styles/clone", response_model=CustomLookResponse)
async def clone_creator_style_endpoint(
    payload: CloneStyleRequest,
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> CustomLookResponse:
    """SSRF-safe async creator style cloning from 1-5 reference videos/URLs into custom_looks."""
    from worker.style_cloner import SsrfBlockedError, extract_creator_style_dna

    settings = get_settings()
    try:
        preset, summary = await extract_creator_style_dna(
            video_paths_or_urls=payload.reference_urls,
            style_name=payload.style_name,
            settings=settings,
        )
    except SsrfBlockedError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    row_id = f"look_{uuid.uuid4().hex[:10]}"
    row = CustomLookRecord(
        id=row_id,
        user_id=current_user.id,
        name=payload.style_name.strip()[:100],
        source_summary=json.dumps(summary),
        preset_config_json=preset.model_dump_json(),
    )
    session.add(row)
    await session.commit()
    await session.refresh(row)
    return CustomLookResponse(
        id=row.id,
        user_id=row.user_id,
        name=row.name,
        preset_id=preset.preset_id,
        source_summary=summary,
        preset_config=preset.model_dump(),
        created_at=row.created_at,
    )


def _interval_fully_covered(start: float, end: float, intervals: list[list[float]]) -> bool:
    for iv in intervals:
        if len(iv) >= 2 and float(iv[0]) <= start + 0.05 and float(iv[1]) >= end - 0.05:
            return True
    return False


@router.patch("/jobs/{job_id}/clips/{clip_id}/approval-table", response_model=PatchApprovalTableResponse)
async def patch_clip_approval_table(
    job_id: str,
    clip_id: str,
    payload: PatchApprovalTableRequest,
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> PatchApprovalTableResponse:
    """Update Words & Scenes approval table while preserving dragged text_layout coordinates & logging feedback."""
    clip, job = await resolve_tenant_clip_and_job(session, current_user.id, clip_id, job_id)
    if job.assets_expired:
        raise HTTPException(status_code=410, detail="Clip assets have expired")

    manifest = ClipManifest.load(clip.manifest_path)
    tl = manifest.text_layout
    if tl is None and getattr(clip, "text_layout_json", None):
        from worker.manifest import TextLayoutConfig

        tl = TextLayoutConfig.model_validate_json(clip.text_layout_json)

    cur_rows: list[dict[str, Any]] = []
    if getattr(clip, "approval_table_json", None):
        try:
            cur_rows = list(json.loads(clip.approval_table_json))
        except Exception:
            cur_rows = []

    patch_by_id = {r.id: r for r in payload.rows}
    user_delta: dict[str, Any] = {"row_edits": [], "accent_color": payload.accent_color, "pull_quote": payload.pull_quote}

    # Update approval table rows cleanly & mirror enabled/text/time edits into depth_beats/mograph_cues WITHOUT resetting x_px/y_px/scale!
    for row in cur_rows:
        rid = str(row.get("id") or "")
        if rid not in patch_by_id:
            continue
        p = patch_by_id[rid]
        diff_rec: dict[str, Any] = {"id": rid}
        if p.text is not None and p.text != row.get("text"):
            diff_rec["old_text"] = row.get("text")
            diff_rec["new_text"] = p.text
            row["text"] = p.text
        if p.start is not None:
            row["start"] = round(float(p.start), 3)
            diff_rec["start"] = row["start"]
        if p.end is not None:
            row["end"] = round(float(p.end), 3)
            diff_rec["end"] = row["end"]
        if p.enabled is not None:
            row["enabled"] = bool(p.enabled)
            diff_rec["enabled"] = row["enabled"]
        if row.get("start") is not None and row.get("end") is not None:
            row["time_range"] = f"{float(row['start']):.1f}s - {float(row['end']):.1f}s"
        user_delta["row_edits"].append(diff_rec)

    # Sync mograph_cues in manifest.captions.template_overrides + tl.depth_beats while PRESERVING (x_px, y_px, scale)
    ov = dict(manifest.captions.template_overrides or {})
    m_cues = list(ov.get("mograph_cues") or [])
    for mc in m_cues:
        mid = str(mc.get("id") or "")
        if mid in patch_by_id:
            p = patch_by_id[mid]
            if p.text is not None:
                params = dict(mc.get("params") or {})
                params["text"] = p.text
                mc["params"] = params
            if p.start is not None:
                mc["start"] = round(float(p.start), 3)
            if p.end is not None:
                mc["end"] = round(float(p.end), 3)
            if p.enabled is False:
                mc["enabled"] = False
        if payload.pull_quote is not None and mc.get("primitive") == "blurred_pull_quote":
            params = dict(mc.get("params") or {})
            params["quote"] = payload.pull_quote
            mc["params"] = params

    if payload.accent_color is not None:
        ov["look_accent_color"] = payload.accent_color
        clip.look_accent_color = payload.accent_color
    if payload.music_enabled is not None and tl is not None:
        tl.fx.music_bed = "auto" if payload.music_enabled else "none"
    ov["mograph_cues"] = m_cues
    manifest.captions.template_overrides = ov

    # Update matching DepthBeats in tl.depth_beats while explicitly keeping user's x_px, y_px, scale, rotation_deg intact!
    needs_inc_matte = False
    matted_ivs: list[list[float]] = []
    if getattr(clip, "depth_matte_intervals_json", None):
        try:
            matted_ivs = list(json.loads(clip.depth_matte_intervals_json))
        except Exception:
            matted_ivs = []
    if not matted_ivs and manifest.depth_matte_intervals:
        matted_ivs = list(manifest.depth_matte_intervals)

    if tl is not None:
        for db in tl.depth_beats:
            if db.id in patch_by_id:
                p = patch_by_id[db.id]
                if p.text is not None:
                    db.lines = [ln.strip() for ln in p.text.upper().splitlines() if ln.strip()] or [p.text.upper()]
                if p.start is not None:
                    db.start_sec = round(float(p.start), 3)
                if p.end is not None:
                    db.end_sec = round(float(p.end), 3)
                if p.enabled is False:
                    db.promote_to_front = True
                # Dragged coordinates (db.x_px, db.y_px, db.scale, db.rotation_deg) remain UNTOUCHED!
                if not db.promote_to_front and db.layer == "behind":
                    if not _interval_fully_covered(db.start_sec, db.end_sec, matted_ivs):
                        needs_inc_matte = True
        manifest.text_layout = tl
        clip.text_layout_json = tl.model_dump_json()

    # Check behind-head rows for uncovered matte spans too
    for row in cur_rows:
        if row.get("kind") == "behind_head_word" and row.get("enabled", True):
            rs = float(row.get("start") or 0.0)
            re_v = float(row.get("end") or 0.0)
            if re_v > rs and not _interval_fully_covered(rs, re_v, matted_ivs):
                needs_inc_matte = True

    clip.approval_table_json = json.dumps(cur_rows)
    clip.mograph_plan_json = json.dumps(m_cues)
    clip.render_state = "dirty_layout"
    clip.layout_revision = int(getattr(clip, "layout_revision", 1) or 1) + 1
    manifest.save(clip.manifest_path)

    if getattr(clip, "edl_json", None):
        session.add(
            EditorialFeedbackLogRecord(
                clip_id=clip.clip_id,
                user_id=current_user.id,
                genre=getattr(clip, "editorial_genre", "podcast") or "podcast",
                hook_mode=getattr(clip, "hook_mode", "straight_cold_open") or "straight_cold_open",
                look_preset=getattr(clip, "look_preset", "classic") or "classic",
                initial_edl_json=clip.edl_json,
                user_delta_json=json.dumps(user_delta),
            )
        )

    await session.commit()
    return PatchApprovalTableResponse(
        job_id=clip.job_id,
        clip_id=clip.clip_id,
        render_state=clip.render_state,
        needs_incremental_matte=needs_inc_matte,
        approval_table=cur_rows,
        text_layout=tl,
    )


@router.patch("/clips/{clip_id}/approval-table", response_model=PatchApprovalTableResponse)
async def patch_clip_approval_table_shortcut(
    clip_id: str,
    payload: PatchApprovalTableRequest,
    job_id: Optional[str] = Query(default=None),
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> PatchApprovalTableResponse:
    clip, _ = await resolve_tenant_clip_and_job(session, current_user.id, clip_id, job_id)
    return await patch_clip_approval_table(clip.job_id, clip.clip_id, payload, current_user, session)


@router.post("/jobs/{job_id}/clips/{clip_id}/disable-teaser", response_model=RerenderResponse)
async def disable_teaser_intro_endpoint(
    job_id: str,
    clip_id: str,
    current_user: UserRecord = Depends(get_current_user),
    session: AsyncSession = Depends(get_db_session),
) -> RerenderResponse:
    """1-click Disable Teaser Intro: re-render cleanly from immutable source_clip.mp4 without teaser swap."""
    clip, job = await _get_tenant_clip_and_job_or_404(session, current_user.id, job_id, clip_id)
    if job.assets_expired:
        raise HTTPException(status_code=410, detail="Clip assets have expired")
    if not Path(clip.source_clip_path).exists():
        raise HTTPException(status_code=404, detail="Immutable source_clip.mp4 not found")

    manifest = ClipManifest.load(clip.manifest_path)
    ov = dict(manifest.captions.template_overrides or {})
    ov["teaser_seam_sec"] = None
    manifest.captions.template_overrides = ov
    if manifest.text_layout and manifest.text_layout.hook_bar:
        manifest.text_layout.hook_bar.effective_start_sec = 0.0
    manifest.save(clip.manifest_path)

    clip.hook_mode = "straight_cold_open"
    if getattr(clip, "edl_json", None):
        try:
            edl_d = json.loads(clip.edl_json)
            edl_d["teaser_seam_sec"] = None
            if isinstance(edl_d.get("hook_plan"), dict):
                edl_d["hook_plan"]["hook_mode"] = "straight_cold_open"
                edl_d["hook_plan"]["teaser_source_range"] = None
            clip.edl_json = json.dumps(edl_d)
        except Exception:
            pass
    clip.render_state = "baking"
    await session.commit()

    version = await run_selective_rerender(job_id, clip_id, manifest)
    await session.refresh(clip)
    return RerenderResponse(
        job_id=job_id,
        clip_id=clip_id,
        render_version=version,
        video_url=f"/api/jobs/{job_id}/clips/{clip_id}/video?v={version}",
        render_state=getattr(clip, "render_state", "baked_current") or "baked_current",
        layout_revision=int(getattr(clip, "layout_revision", 1) or 1),
        baked_revision=int(getattr(clip, "baked_revision", 0) or 0),
        manifest=ClipManifest.load(clip.manifest_path),
    )
