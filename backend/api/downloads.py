"""Tenant-isolated downloads, HMAC-signed local media streaming, & Creator Export Kit (.zip)."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse, JSONResponse
from sqlalchemy import select
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from backend.auth.supabase_auth import get_current_user
from backend.billing.credits import (
    NLE_UPGRADE_CREDITS,
    debit_clip_nle_credits,
    refund_clip_nle_credits,
)
from backend.config import get_settings
from backend.database import ClipRecord, JobRecord, get_db_session, get_session_factory
from backend.models.saas import UserRecord
from backend.schemas import ClipSummary, DownloadUrlResponse, NleKitResponse, NleKitStatusResponse
from backend.storage.manager import get_storage_backend, verify_local_media_signature
from worker.compute_adapter import dispatch_modal_nle_kit, should_dispatch_to_modal
from worker.highlights import format_episode_notes_txt
from worker.manifest import ClipManifest, SceneLayoutMap, TemplateDirectorPlan, TextLayoutConfig
from worker.nle_export import NleKitArtifacts, build_nle_guide_txt, generate_nle_kit_for_clip
from worker.nle_timeline import write_nle_timeline_files
from worker.watermark import compute_watermark_rect

logger = logging.getLogger("clipu.downloads")

downloads_router = APIRouter(prefix="/api", tags=["downloads"])

AssetKind = Literal["video", "thumb_text", "thumb_clean", "source", "depth_proxy", "clean_video", "depth_matte"]

# DB-URL-scoped background NLE build status & single-flight tracking.
_NLE_TASKS: dict[tuple[str, str, str], dict[str, Any]] = {}
_NLE_BG_REFS: set[asyncio.Task[Any]] = set()


def _slugify(text: str, fallback: str = "clipu_short") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return (cleaned[:48] or fallback)


def build_clip_signed_urls(
    clip: ClipRecord,
    assets_expired: bool,
    settings=None,
) -> dict[str, str]:
    """Build 1-hour browser-safe inline preview URLs (works for both R2 & local HMAC mode)."""
    if assets_expired:
        return {
            "preview_video_url": "",
            "preview_thumb_text_url": "",
            "preview_thumb_clean_url": "",
            "preview_source_url": "",
            "preview_depth_proxy_url": "",
            "preview_clean_video_url": "",
            "preview_depth_matte_url": "",
        }
    storage = get_storage_backend(settings)
    clip_dir = Path(clip.rendered_path).parent
    v_key = clip.video_object_key or clip.rendered_path
    tt_key = clip.thumb_text_object_key or str(clip_dir / "thumbnail_text.jpg")
    tc_key = clip.thumb_clean_object_key or str(clip_dir / "thumbnail_clean.jpg")
    dp_key = getattr(clip, "depth_proxy_object_key", "") or str(clip_dir / "stacked_depth_proxy.mp4")
    cv_key = getattr(clip, "clean_object_key", None) or str(clip_dir / "clean_reframed.mp4")
    dm_key = getattr(clip, "depth_matte_object_key", None) or str(clip_dir / "depth_matte.mp4")
    src_key = clip.source_clip_path

    # Encode unique job_id:clip_id cleanly for local lookup collision-safety
    clip_ref = f"{clip.job_id}:{clip.clip_id}"
    return {
        "preview_video_url": storage.get_signed_url(v_key, clip_ref, "video", expires_in=3600, disposition="inline")
        if v_key and (storage.backend_name != "local" or Path(v_key).exists())
        else "",
        "preview_thumb_text_url": storage.get_signed_url(tt_key, clip_ref, "thumb_text", expires_in=3600, disposition="inline")
        if tt_key and (storage.backend_name != "local" or Path(tt_key).exists())
        else "",
        "preview_thumb_clean_url": storage.get_signed_url(tc_key, clip_ref, "thumb_clean", expires_in=3600, disposition="inline")
        if tc_key and (storage.backend_name != "local" or Path(tc_key).exists())
        else "",
        "preview_source_url": storage.get_signed_url(src_key, clip_ref, "source", expires_in=3600, disposition="inline")
        if src_key and storage.backend_name == "local" and Path(src_key).exists()
        else "",
        "preview_depth_proxy_url": storage.get_signed_url(dp_key, clip_ref, "depth_proxy", expires_in=3600, disposition="inline")
        if dp_key and (storage.backend_name != "local" or Path(dp_key).exists())
        else "",
        "preview_clean_video_url": storage.get_signed_url(cv_key, clip_ref, "clean_video", expires_in=3600, disposition="inline")
        if cv_key and (storage.backend_name != "local" or Path(cv_key).exists())
        else "",
        "preview_depth_matte_url": storage.get_signed_url(dm_key, clip_ref, "depth_matte", expires_in=3600, disposition="inline")
        if dm_key and (storage.backend_name != "local" or Path(dm_key).exists())
        else "",
    }


def clip_to_summary(
    clip: ClipRecord,
    include_manifest: bool = False,
    assets_expired: bool = False,
) -> ClipSummary:
    manifest_obj: ClipManifest | None = None
    manifest_path = Path(clip.manifest_path)
    loaded_manifest: ClipManifest | None = None
    if manifest_path.exists():
        try:
            loaded_manifest = ClipManifest.load(manifest_path)
        except Exception:
            loaded_manifest = None
    if include_manifest:
        manifest_obj = loaded_manifest

    dur_sec = float(clip.duration_sec or 0.0)
    if dur_sec <= 0.0 and loaded_manifest and loaded_manifest.shots:
        dur_sec = round(max(s.end for s in loaded_manifest.shots), 2)
    elif dur_sec <= 0.0 and loaded_manifest and loaded_manifest.captions.words:
        dur_sec = round(max(w.end for w in loaded_manifest.captions.words), 2)

    critic_sc: dict[str, Any] | None = None
    raw_sc = getattr(clip, "critic_scorecard_json", None)
    if raw_sc:
        try:
            critic_sc = json.loads(raw_sc)
        except Exception:
            critic_sc = None

    approval_tbl: list[dict[str, Any]] = []
    raw_ap = getattr(clip, "approval_table_json", None)
    if raw_ap:
        try:
            approval_tbl = list(json.loads(raw_ap))
        except Exception:
            approval_tbl = []

    rendered_16x9_p = getattr(clip, "rendered_16x9_path", None)
    rendered_16x9_url: str | None = None
    if rendered_16x9_p and Path(rendered_16x9_p).exists() and not assets_expired:
        rendered_16x9_url = f"/api/jobs/{clip.job_id}/clips/{clip.clip_id}/video?aspect=16:9&v={clip.render_version}"

    eff_look_preset = getattr(clip, "look_preset", None) or (
        (loaded_manifest.captions.template_overrides or {}).get("look_preset") if loaded_manifest else None
    ) or "classic"
    eff_accent = getattr(clip, "look_accent_color", None) or (
        (loaded_manifest.captions.template_overrides or {}).get("look_accent_color") if loaded_manifest else None
    )
    eff_hook_mode = getattr(clip, "hook_mode", "straight_cold_open") or "straight_cold_open"

    clip_dir = Path(clip.rendered_path).parent
    has_thumb = (clip_dir / "thumbnail_text.jpg").exists() or bool(clip.thumb_text_object_key) or bool(
        loaded_manifest and loaded_manifest.thumbnail.rendered_path
    )
    has_clean_thumb = (clip_dir / "thumbnail_clean.jpg").exists() or bool(clip.thumb_clean_object_key) or bool(
        loaded_manifest and loaded_manifest.thumbnail.clean_path
    )
    signed = build_clip_signed_urls(clip, assets_expired=assets_expired)

    raw_pref = getattr(clip, "preferred_template_ids_json", None)
    pref_ids: list[str] = []
    if raw_pref:
        try:
            pref_ids = list(json.loads(raw_pref))
        except Exception:
            pref_ids = []
    elif loaded_manifest and loaded_manifest.captions.preferred_template_ids:
        pref_ids = list(loaded_manifest.captions.preferred_template_ids)

    parsed_plan: TemplateDirectorPlan | None = None
    raw_plan = getattr(clip, "template_plan_json", None)
    if raw_plan:
        try:
            parsed_plan = TemplateDirectorPlan.model_validate_json(raw_plan)
        except Exception:
            parsed_plan = None
    if parsed_plan is None and loaded_manifest and loaded_manifest.captions.template_plan is not None:
        parsed_plan = loaded_manifest.captions.template_plan

    parsed_intervals: list[list[float]] = []
    raw_iv = getattr(clip, "depth_matte_intervals_json", None)
    if raw_iv:
        try:
            parsed_intervals = list(json.loads(raw_iv))
        except Exception:
            parsed_intervals = []
    elif loaded_manifest and loaded_manifest.depth_matte_intervals:
        parsed_intervals = list(loaded_manifest.depth_matte_intervals)

    parsed_scene_map: SceneLayoutMap | None = None
    raw_sm = getattr(clip, "scene_layout_map_json", None)
    if raw_sm:
        try:
            parsed_scene_map = SceneLayoutMap.model_validate_json(raw_sm)
        except Exception:
            parsed_scene_map = None
    if parsed_scene_map is None and loaded_manifest and loaded_manifest.scene_layout_map is not None:
        parsed_scene_map = loaded_manifest.scene_layout_map

    parsed_text_layout: TextLayoutConfig | None = None
    raw_tl = getattr(clip, "text_layout_json", None)
    if raw_tl:
        try:
            parsed_text_layout = TextLayoutConfig.model_validate_json(raw_tl)
        except Exception:
            parsed_text_layout = None
    if parsed_text_layout is None and loaded_manifest and loaded_manifest.text_layout is not None:
        parsed_text_layout = loaded_manifest.text_layout

    if parsed_text_layout is not None and parsed_text_layout.watermark_rect is None:
        parsed_text_layout.watermark_rect = compute_watermark_rect(parsed_text_layout.hook_bar)

    wm_flag = bool(loaded_manifest.watermark) if loaded_manifest else False
    wm_rect = (
        parsed_text_layout.watermark_rect
        if (parsed_text_layout is not None and parsed_text_layout.watermark_rect is not None)
        else compute_watermark_rect(parsed_text_layout.hook_bar if parsed_text_layout else None)
    )

    ai_9x16_exists = (clip_dir / "thumbnail_ai_9x16.jpg").exists()
    ai_16x9_exists = (clip_dir / "thumbnail_ai_16x9.jpg").exists()
    ai_count = int(getattr(loaded_manifest.thumbnail, "ai_generation_count", 0) or 0) if loaded_manifest else 0
    ai_limit = max(1, int(get_settings().max_ai_thumbs_per_clip))
    conf_avail = bool(getattr(loaded_manifest.captions, "confidence_available", False)) if loaded_manifest else False

    r_state = getattr(clip, "render_state", "preview_ready") or "preview_ready"
    rendered_ready = r_state != "preview_ready"
    rendered_url = (
        signed["preview_video_url"]
        or (
            f"/api/jobs/{clip.job_id}/clips/{clip.clip_id}/video?v={clip.render_version}"
            if not assets_expired
            else None
        )
    ) if rendered_ready else None

    return ClipSummary(
        clip_id=clip.clip_id,
        job_id=clip.job_id,
        virality_score=clip.virality_score,
        yt_shorts_score=clip.yt_shorts_score,
        ig_reels_score=clip.ig_reels_score,
        best_platform=clip.best_platform,  # type: ignore[arg-type]
        arc_type=clip.arc_type,  # type: ignore[arg-type]
        setup_summary=clip.setup_summary,
        payoff_summary=clip.payoff_summary,
        duration_sec=dur_sec,
        virality_reason=clip.virality_reason,
        hook_title=clip.hook_title,
        on_screen_hook=loaded_manifest.on_screen_hook if loaded_manifest else "",
        show_hook_banner=loaded_manifest.show_hook_banner if loaded_manifest else True,
        watermark=wm_flag,
        is_watermarked=wm_flag,
        watermark_rect=wm_rect,
        social_caption=clip.social_caption,
        one_line_caption=loaded_manifest.one_line_caption if loaded_manifest else clip.social_caption,
        yt_shorts_title=loaded_manifest.yt_shorts_title if loaded_manifest else clip.hook_title,
        ig_hashtags=loaded_manifest.ig_hashtags if loaded_manifest else [],
        yt_hashtags=loaded_manifest.yt_hashtags if loaded_manifest else [],
        scraped_tags_used=loaded_manifest.scraped_tags_used if loaded_manifest else [],
        credit_line=loaded_manifest.credit_line if loaded_manifest else "",
        template_id=(
            (loaded_manifest.captions.template_id if loaded_manifest else None)
            or getattr(clip, "template_id", "hormozi_punch")
        ),
        template_mode=(
            getattr(clip, "template_mode", None)
            or (loaded_manifest.captions.template_mode if loaded_manifest else "single")
        ),
        preferred_template_ids=pref_ids,
        template_plan=parsed_plan,
        render_state=r_state,
        layout_revision=int(getattr(clip, "layout_revision", 1) or 1),
        baked_revision=int(getattr(clip, "baked_revision", 0) or 0),
        render_version=clip.render_version,
        video_url=signed["preview_video_url"] or f"/api/jobs/{clip.job_id}/clips/{clip.clip_id}/video?v={clip.render_version}",
        rendered_url=rendered_url,
        clean_video_url=signed["preview_clean_video_url"],
        source_url=f"/api/jobs/{clip.job_id}/clips/{clip.clip_id}/source",
        download_url=f"/api/jobs/{clip.job_id}/clips/{clip.clip_id}/download?v={clip.render_version}",
        thumbnail_url=signed["preview_thumb_text_url"]
        or (
            f"/api/jobs/{clip.job_id}/clips/{clip.clip_id}/thumbnail?kind=text&v={clip.render_version}"
            if has_thumb and not assets_expired
            else ""
        ),
        thumbnail_clean_url=signed["preview_thumb_clean_url"]
        or (
            f"/api/jobs/{clip.job_id}/clips/{clip.clip_id}/thumbnail?kind=clean&v={clip.render_version}"
            if has_clean_thumb and not assets_expired
            else ""
        ),
        preview_video_url=signed["preview_video_url"],
        preview_thumb_text_url=signed["preview_thumb_text_url"],
        preview_thumb_clean_url=signed["preview_thumb_clean_url"],
        thumb_text_url=signed["preview_thumb_text_url"]
        or (
            f"/api/jobs/{clip.job_id}/clips/{clip.clip_id}/thumbnail?kind=text&v={clip.render_version}"
            if has_thumb and not assets_expired
            else ""
        ),
        thumb_clean_url=signed["preview_thumb_clean_url"]
        or (
            f"/api/jobs/{clip.job_id}/clips/{clip.clip_id}/thumbnail?kind=clean&v={clip.render_version}"
            if has_clean_thumb and not assets_expired
            else ""
        ),
        preview_source_url=signed["preview_source_url"],
        preview_clean_video_url=signed["preview_clean_video_url"],
        preview_depth_matte_url=signed["preview_depth_matte_url"],
        depth_proxy_url=signed["preview_depth_proxy_url"],
        preview_depth_proxy_url=signed["preview_depth_proxy_url"],
        nle_unlocked=bool(getattr(clip, "nle_unlocked", False)),
        depth_mode=getattr(clip, "depth_mode", "selective_burst") or "selective_burst",
        brand_kit_id=getattr(clip, "brand_kit_id", None) or (loaded_manifest.brand_kit_id if loaded_manifest else None),
        depth_applied=bool(getattr(clip, "depth_applied", False) or (loaded_manifest.depth_applied if loaded_manifest else False)),
        depth_fallback_reason=(
            getattr(clip, "depth_fallback_reason", "")
            or (loaded_manifest.depth_fallback_reason if loaded_manifest else "")
        ),
        depth_matte_intervals=parsed_intervals,
        scene_layout_map=parsed_scene_map,
        text_layout=parsed_text_layout,
        assets_expired=assets_expired,
        thumbnail_ai_9x16_url=(
            f"/api/jobs/{clip.job_id}/clips/{clip.clip_id}/thumbnail?kind=ai_9x16&v={clip.render_version}"
            if ai_9x16_exists and not assets_expired
            else ""
        ),
        thumbnail_ai_16x9_url=(
            f"/api/jobs/{clip.job_id}/clips/{clip.clip_id}/thumbnail?kind=ai_16x9&v={clip.render_version}"
            if ai_16x9_exists and not assets_expired
            else ""
        ),
        ai_thumb_count=ai_count,
        ai_thumb_limit=ai_limit,
        confidence_available=conf_avail,
        editorial_genre=getattr(clip, "editorial_genre", "podcast") or "podcast",
        hook_mode=eff_hook_mode,
        has_teaser_intro=(eff_hook_mode == "teaser_hook_swap"),
        critic_scorecard=critic_sc,
        look_preset=str(eff_look_preset),
        look_accent_color=eff_accent,
        approval_table=approval_tbl,
        rendered_16x9_url=rendered_16x9_url,
        thumbnail=loaded_manifest.thumbnail if loaded_manifest else None,
        manifest=manifest_obj,
    )


async def resolve_tenant_clip_and_job(
    session,
    user_id: str,
    clip_id_or_pk: str,
    job_id: str | None = None,
) -> tuple[ClipRecord, JobRecord]:
    """Resolve clip & parent job enforcing strict user_id == current_user.id (404 otherwise)."""
    if ":" in clip_id_or_pk:
        parts_job, parts_clip = clip_id_or_pk.split(":", 1)
        stmt = (
            select(ClipRecord, JobRecord)
            .join(JobRecord, ClipRecord.job_id == JobRecord.id)
            .where(
                ClipRecord.job_id == parts_job,
                ClipRecord.clip_id == parts_clip,
                JobRecord.user_id == user_id,
            )
        )
    elif clip_id_or_pk.isdigit():
        stmt = (
            select(ClipRecord, JobRecord)
            .join(JobRecord, ClipRecord.job_id == JobRecord.id)
            .where(ClipRecord.id == int(clip_id_or_pk), JobRecord.user_id == user_id)
        )
    else:
        stmt = (
            select(ClipRecord, JobRecord)
            .join(JobRecord, ClipRecord.job_id == JobRecord.id)
            .where(ClipRecord.clip_id == clip_id_or_pk, JobRecord.user_id == user_id)
        )
        if job_id:
            stmt = stmt.where(ClipRecord.job_id == job_id)
        stmt = stmt.order_by(ClipRecord.id.desc())

    row = (await session.execute(stmt)).first()
    if not row:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Clip not found")
    return row[0], row[1]


@downloads_router.get("/media/local/{clip_ref}/{asset}")
async def serve_signed_local_media(
    clip_ref: str,
    asset: AssetKind,
    exp: int = Query(...),
    sig: str = Query(...),
    disp: Literal["inline", "attachment"] = Query(default="inline"),
    fn: str = Query(default=""),
    session=Depends(get_db_session),
) -> FileResponse:
    """Serve HMAC-signed local preview/download media without Bearer headers (Range-enabled)."""
    settings = get_settings()
    if not verify_local_media_signature(
        clip_id=clip_ref,
        asset=asset,
        exp=exp,
        sig=sig,
        secret=settings.media_signing_secret,
        disposition=disp,
        filename=fn,
    ):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Invalid or expired media signature")

    if ":" in clip_ref:
        j_id, c_id = clip_ref.split(":", 1)
        stmt = select(ClipRecord).where(ClipRecord.job_id == j_id, ClipRecord.clip_id == c_id)
    elif clip_ref.isdigit():
        stmt = select(ClipRecord).where(ClipRecord.id == int(clip_ref))
    else:
        stmt = select(ClipRecord).where(ClipRecord.clip_id == clip_ref).order_by(ClipRecord.id.desc())

    clip = (await session.execute(stmt)).scalars().first()
    if not clip:
        raise HTTPException(status_code=404, detail="Clip media not found")
    parent_job = await session.get(JobRecord, clip.job_id)
    if parent_job and parent_job.assets_expired:
        raise HTTPException(status_code=410, detail="Clip assets have expired")

    if asset == "video":
        path = Path(clip.video_object_key or clip.rendered_path)
        media_type = "video/mp4"
        default_name = f"clipu_{clip.job_id}_{clip.clip_id}.mp4"
    elif asset == "source":
        path = Path(clip.source_clip_path)
        media_type = "video/mp4"
        default_name = f"clipu_{clip.job_id}_{clip.clip_id}_source.mp4"
    elif asset == "depth_proxy":
        path = Path(
            getattr(clip, "depth_proxy_object_key", "")
            or (Path(clip.rendered_path).parent / "stacked_depth_proxy.mp4")
        )
        media_type = "video/mp4"
        default_name = f"clipu_{clip.job_id}_{clip.clip_id}_depth_proxy.mp4"
    elif asset == "clean_video":
        path = Path(
            getattr(clip, "clean_object_key", None)
            or (Path(clip.rendered_path).parent / "clean_reframed.mp4")
        )
        media_type = "video/mp4"
        default_name = f"clipu_{clip.job_id}_{clip.clip_id}_clean.mp4"
    elif asset == "depth_matte":
        path = Path(
            getattr(clip, "depth_matte_object_key", None)
            or (Path(clip.rendered_path).parent / "depth_matte.mp4")
        )
        media_type = "video/mp4"
        default_name = f"clipu_{clip.job_id}_{clip.clip_id}_depth_matte.mp4"
    elif asset == "thumb_text":
        path = Path(clip.thumb_text_object_key or (Path(clip.rendered_path).parent / "thumbnail_text.jpg"))
        media_type = "image/jpeg"
        default_name = f"clipu_{clip.job_id}_{clip.clip_id}_thumb_text.jpg"
    else:
        path = Path(clip.thumb_clean_object_key or (Path(clip.rendered_path).parent / "thumbnail_clean.jpg"))
        media_type = "image/jpeg"
        default_name = f"clipu_{clip.job_id}_{clip.clip_id}_thumb_clean.jpg"

    if not path.exists():
        raise HTTPException(status_code=404, detail="Media asset file missing on disk")

    if disp == "attachment":
        return FileResponse(path, media_type=media_type, filename=fn or default_name)
    return FileResponse(path, media_type=media_type)


@downloads_router.get("/clips/{clip_id}", response_model=ClipSummary)
async def get_single_clip_detail(
    clip_id: str,
    job_id: str | None = Query(default=None),
    current_user: UserRecord = Depends(get_current_user),
    session=Depends(get_db_session),
) -> ClipSummary:
    clip, job = await resolve_tenant_clip_and_job(session, current_user.id, clip_id, job_id=job_id)
    return clip_to_summary(clip, include_manifest=True, assets_expired=job.assets_expired)


@downloads_router.get("/clips/{clip_id}/signed-urls")
async def get_clip_signed_urls(
    clip_id: str,
    job_id: str | None = Query(default=None),
    current_user: UserRecord = Depends(get_current_user),
    session=Depends(get_db_session),
) -> dict[str, Any]:
    clip, job = await resolve_tenant_clip_and_job(session, current_user.id, clip_id, job_id=job_id)
    if job.assets_expired:
        raise HTTPException(status_code=410, detail="These clip assets have expired.")
    signed = build_clip_signed_urls(clip, assets_expired=False)
    return {
        "video_url": signed["preview_video_url"],
        "thumb_text_url": signed["preview_thumb_text_url"],
        "thumb_clean_url": signed["preview_thumb_clean_url"],
        "source_url": signed["preview_source_url"],
        "depth_proxy_url": signed["preview_depth_proxy_url"],
        "clean_video_url": signed["preview_clean_video_url"],
        "depth_matte_url": signed["preview_depth_matte_url"],
        "expires_in": 3600,
    }


@downloads_router.get("/clips/{clip_id}/download", response_model=DownloadUrlResponse)
async def get_clip_signed_download_url(
    clip_id: str,
    asset: AssetKind = Query(default="video"),
    job_id: str | None = Query(default=None),
    current_user: UserRecord = Depends(get_current_user),
    session=Depends(get_db_session),
) -> DownloadUrlResponse:
    clip, job = await resolve_tenant_clip_and_job(session, current_user.id, clip_id, job_id=job_id)
    if job.assets_expired:
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="These clip assets have expired and been cleaned up.",
        )

    slug = _slugify(clip.hook_title, fallback=f"{job.id}_{clip.clip_id}")
    storage = get_storage_backend()
    clip_ref = f"{clip.job_id}:{clip.clip_id}"

    if asset == "video":
        key = clip.video_object_key or clip.rendered_path
        fname = f"{slug}_clip.mp4"
    elif asset == "thumb_text":
        key = clip.thumb_text_object_key or str(Path(clip.rendered_path).parent / "thumbnail_text.jpg")
        fname = f"{slug}_thumbnail_text.jpg"
    else:
        key = clip.thumb_clean_object_key or str(Path(clip.rendered_path).parent / "thumbnail_clean.jpg")
        fname = f"{slug}_thumbnail_clean.jpg"

    if not key:
        raise HTTPException(status_code=404, detail=f"Requested asset '{asset}' is unavailable")

    signed = storage.get_signed_url(
        object_key=key,
        clip_id=clip_ref,
        asset=asset,
        expires_in=3600,
        disposition="attachment",
        download_filename=fname,
    )
    return DownloadUrlResponse(asset=asset, url=signed, expires_in=3600)


def format_post_copy_txt(manifest: ClipManifest | None, clip: ClipRecord) -> str:
    yt_title = (manifest.yt_shorts_title if manifest and manifest.yt_shorts_title else clip.hook_title).strip()
    on_screen_hook = (manifest.on_screen_hook if manifest and manifest.on_screen_hook else clip.hook_title).strip()
    one_line = (manifest.one_line_caption if manifest and manifest.one_line_caption else clip.social_caption).strip()
    credit = (manifest.credit_line if manifest else "").strip()
    yt_tags = " ".join(manifest.yt_hashtags) if manifest else ""
    ig_tags = " ".join(manifest.ig_hashtags) if manifest else ""

    sections = [
        f"=== YOUTUBE SHORTS TITLE ===\n{yt_title}",
        f"=== ON-SCREEN HOOK ===\n{on_screen_hook}",
        f"=== ONE-LINE CAPTION ===\n{one_line}",
    ]
    if credit:
        sections.append(f"=== CREATOR CREDIT ===\n{credit}")
    sections.append(f"=== YOUTUBE HASHTAGS ===\n{yt_tags}")
    sections.append(f"=== INSTAGRAM REELS HASHTAGS ===\n{ig_tags}")
    return "\n\n".join(sections) + "\n"


def _build_export_zip_sync(
    clip: ClipRecord,
    manifest: ClipManifest | None,
    slug: str,
    storage,
    include_nle: bool = False,
    episode_pack: dict[str, Any] | None = None,
    source_title: str = "",
) -> Path:
    tmp_dir = Path(tempfile.mkdtemp(prefix="clipu_kit_"))
    try:
        v_key = clip.video_object_key or clip.rendered_path
        tt_key = clip.thumb_text_object_key or str(Path(clip.rendered_path).parent / "thumbnail_text.jpg")
        tc_key = clip.thumb_clean_object_key or str(Path(clip.rendered_path).parent / "thumbnail_clean.jpg")

        local_mp4 = storage.download_to_path(v_key, tmp_dir / f"{slug}_clip.mp4")

        local_tt: Path | None = None
        if tt_key:
            try:
                local_tt = storage.download_to_path(tt_key, tmp_dir / f"{slug}_thumbnail_text.jpg")
            except FileNotFoundError:
                local_tt = None

        local_tc: Path | None = None
        if tc_key:
            try:
                local_tc = storage.download_to_path(tc_key, tmp_dir / f"{slug}_thumbnail_clean.jpg")
            except FileNotFoundError:
                local_tc = None

        copy_txt = tmp_dir / "post_copy.txt"
        copy_txt.write_text(format_post_copy_txt(manifest, clip), encoding="utf-8")

        episode_txt: Path | None = None
        if episode_pack:
            episode_txt = tmp_dir / "episode_notes.txt"
            episode_txt.write_text(format_episode_notes_txt(episode_pack, source_title=source_title), encoding="utf-8")

        nle_files: list[tuple[Path, str]] = []
        if include_nle:
            nle_specs = [
                (getattr(clip, "nle_clean_object_key", ""), f"{slug}_clean.mp4"),
                (getattr(clip, "nle_matte_object_key", ""), f"{slug}_luma_matte.mp4"),
                (getattr(clip, "nle_srt_object_key", ""), f"{slug}_captions.srt"),
                (getattr(clip, "nle_ass_object_key", ""), f"{slug}_captions.ass"),
                (getattr(clip, "nle_depth_ass_object_key", ""), f"{slug}_depth_hero.ass"),
                (getattr(clip, "otio_object_key", ""), f"{slug}.otio"),
                (getattr(clip, "premiere_xml_object_key", ""), f"{slug}_premiere.xml"),
                (getattr(clip, "fcpxml_object_key", ""), f"{slug}.fcpxml"),
            ]
            seen_arc: set[str] = set()
            for obj_key, arc_name in nle_specs:
                if not obj_key:
                    continue
                local_nle = storage.download_to_path(obj_key, tmp_dir / arc_name)
                nle_files.append((local_nle, arc_name))
                seen_arc.add(arc_name)

            fps_val = float(manifest.output_video.fps) if manifest else 30.0
            dur_val = float(clip.duration_sec or (max((s.end for s in manifest.shots), default=10.0) if manifest else 10.0))
            if manifest is not None and f"{slug}.otio" not in seen_arc:
                otio_p, xml_p, fcp_p = write_nle_timeline_files(
                    manifest=manifest,
                    clip_dir=tmp_dir,
                    slug=slug,
                    duration_sec=dur_val,
                    fps=fps_val,
                    clean_mp4_name=f"{slug}_clean.mp4",
                    luma_matte_mp4_name=f"{slug}_luma_matte.mp4",
                )
                nle_files.extend([(otio_p, otio_p.name), (xml_p, xml_p.name), (fcp_p, fcp_p.name)])

            guide_path = tmp_dir / "NLE_GUIDE.txt"
            guide_path.write_text(build_nle_guide_txt(slug, fps_val), encoding="utf-8")
            nle_files.append((guide_path, "NLE_GUIDE.txt"))

        with tempfile.NamedTemporaryFile(delete=False, prefix="clipu_bundle_", suffix=".zip") as tf:
            zip_path = Path(tf.name)

        with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_STORED) as zf:
            zf.write(local_mp4, arcname=f"{slug}_clip.mp4")
            if local_tt and local_tt.exists():
                zf.write(local_tt, arcname=f"{slug}_thumbnail_text.jpg")
            if local_tc and local_tc.exists():
                zf.write(local_tc, arcname=f"{slug}_thumbnail_clean.jpg")
            clip_dir = Path(clip.rendered_path).parent
            for ai_name, arc_suffix in (
                ("thumbnail_ai_9x16.jpg", f"{slug}_thumbnail_ai_9x16.jpg"),
                ("thumbnail_ai_16x9.jpg", f"{slug}_thumbnail_ai_16x9.jpg"),
            ):
                ai_path = clip_dir / ai_name
                if ai_path.exists():
                    zf.write(ai_path, arcname=arc_suffix)
            for extra_ai in sorted(clip_dir.glob("thumb_ai_*.jpg")):
                zf.write(extra_ai, arcname=f"{slug}_{extra_ai.name}")
            zf.write(copy_txt, arcname="post_copy.txt")
            if episode_txt and episode_txt.exists():
                zf.write(episode_txt, arcname="episode_notes.txt")
            for fpath, arc_name in nle_files:
                if fpath.exists():
                    zf.write(fpath, arcname=arc_name)
        return zip_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _unlink_zip_bg(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except (PermissionError, OSError):
        pass


async def _run_nle_kit_background(
    *,
    task_key: tuple[str, str, str],
    user_id: str,
    job_id: str,
    clip_id: str,
    target_revision: int,
    slug: str,
    bundle_url: str,
    expected_files: list[str],
    manifest: ClipManifest,
    source_clip_path: Path,
    clip_dir: Path,
    charged_credits: int,
) -> None:
    settings = get_settings()
    storage = get_storage_backend(settings)

    def _progress(pct: int, msg: str) -> None:
        entry = _NLE_TASKS.get(task_key)
        if entry is not None:
            entry["progress_pct"] = int(pct)
            entry["message"] = str(msg)

    try:
        if should_dispatch_to_modal(settings):
            _progress(25, "Dispatching GPU NLE matting to Modal L4 worker...")
            remote_nle = await run_in_threadpool(
                dispatch_modal_nle_kit,
                {
                    "job_id": job_id,
                    "clip_id": clip_id,
                    "slug": slug,
                    "manifest_json": manifest.model_dump(mode="json"),
                },
            )
            artifacts = NleKitArtifacts(
                clean_mp4=Path(str(remote_nle["clean_mp4"])),
                luma_matte_mp4=Path(str(remote_nle["luma_matte_mp4"])),
                captions_srt=Path(str(remote_nle.get("captions_srt", clip_dir / f"{slug}_captions.srt"))),
                captions_ass=Path(str(remote_nle.get("captions_ass", clip_dir / f"{slug}_captions.ass"))),
                depth_hero_ass=Path(str(remote_nle.get("depth_hero_ass", clip_dir / f"{slug}_depth_hero.ass"))),
                guide_txt=Path(str(remote_nle.get("guide_txt", clip_dir / f"{slug}_README.txt"))),
                matting_backend=str(remote_nle.get("matting_backend", "BiRefNetBackend")),
            )
        else:
            artifacts = await run_in_threadpool(
                generate_nle_kit_for_clip,
                manifest=manifest,
                source_clip_path=source_clip_path,
                clip_dir=clip_dir,
                slug=slug,
                settings=settings,
                progress_cb=_progress,
            )
        _progress(85, "Uploading NLE assets to storage...")
        clean_key = await run_in_threadpool(
            storage.upload_clip_file,
            user_id,
            job_id,
            clip_id,
            artifacts.clean_mp4.name,
            artifacts.clean_mp4,
            "video/mp4",
        )
        matte_key = await run_in_threadpool(
            storage.upload_clip_file,
            user_id,
            job_id,
            clip_id,
            artifacts.luma_matte_mp4.name,
            artifacts.luma_matte_mp4,
            "video/mp4",
        )
        srt_key = await run_in_threadpool(
            storage.upload_clip_file,
            user_id,
            job_id,
            clip_id,
            artifacts.captions_srt.name,
            artifacts.captions_srt,
            "text/plain",
        )
        ass_key = await run_in_threadpool(
            storage.upload_clip_file,
            user_id,
            job_id,
            clip_id,
            artifacts.captions_ass.name,
            artifacts.captions_ass,
            "text/plain",
        )
        depth_ass_key = await run_in_threadpool(
            storage.upload_clip_file,
            user_id,
            job_id,
            clip_id,
            artifacts.depth_hero_ass.name,
            artifacts.depth_hero_ass,
            "text/plain",
        )
        otio_key = (
            await run_in_threadpool(
                storage.upload_clip_file,
                user_id,
                job_id,
                clip_id,
                artifacts.otio_path.name,
                artifacts.otio_path,
                "application/json",
            )
            if artifacts.otio_path
            else ""
        )
        premiere_key = (
            await run_in_threadpool(
                storage.upload_clip_file,
                user_id,
                job_id,
                clip_id,
                artifacts.premiere_xml_path.name,
                artifacts.premiere_xml_path,
                "application/xml",
            )
            if artifacts.premiere_xml_path
            else ""
        )
        fcpxml_key = (
            await run_in_threadpool(
                storage.upload_clip_file,
                user_id,
                job_id,
                clip_id,
                artifacts.fcpxml_path.name,
                artifacts.fcpxml_path,
                "application/xml",
            )
            if artifacts.fcpxml_path
            else ""
        )

        factory = get_session_factory()
        async with factory() as bg_session:
            clip_row = (
                await bg_session.execute(
                    select(ClipRecord).where(
                        ClipRecord.job_id == job_id,
                        ClipRecord.clip_id == clip_id,
                    )
                )
            ).scalar_one_or_none()
            if clip_row is not None:
                clip_row.nle_clean_object_key = clean_key
                clip_row.nle_matte_object_key = matte_key
                clip_row.nle_srt_object_key = srt_key
                clip_row.nle_ass_object_key = ass_key
                clip_row.nle_depth_ass_object_key = depth_ass_key
                clip_row.otio_object_key = otio_key
                clip_row.premiere_xml_object_key = premiere_key
                clip_row.fcpxml_object_key = fcpxml_key
                clip_row.nle_unlocked = True
                clip_row.nle_built_revision = target_revision
                await bg_session.commit()

        _NLE_TASKS[task_key] = {
            "status": "ready",
            "nle_unlocked": True,
            "nle_built_revision": target_revision,
            "credits_charged": charged_credits,
            "progress_pct": 100,
            "message": "NLE Round-Trip Kit ready.",
            "error": None,
            "bundle_url": bundle_url,
            "files": expected_files,
        }
    except Exception as exc:
        logger.exception("Async NLE Kit generation failed for %s/%s: %s", job_id, clip_id, exc)
        if charged_credits > 0:
            try:
                await refund_clip_nle_credits(
                    user_id, job_id, clip_id, cost=charged_credits, note=str(exc)
                )
            except Exception as ref_exc:
                logger.exception("Failed refunding NLE credits for %s/%s: %s", job_id, clip_id, ref_exc)
        _NLE_TASKS[task_key] = {
            "status": "failed",
            "nle_unlocked": False,
            "nle_built_revision": 0,
            "credits_charged": 0,
            "progress_pct": 0,
            "message": "NLE generation failed; credits refunded." if charged_credits > 0 else "NLE generation failed.",
            "error": str(exc),
            "bundle_url": bundle_url,
            "files": expected_files,
        }


@downloads_router.post("/clips/{clip_id}/nle-kit", response_model=NleKitResponse)
async def upgrade_clip_nle_kit(
    clip_id: str,
    job_id: str | None = Query(default=None),
    current_user: UserRecord = Depends(get_current_user),
    session=Depends(get_db_session),
) -> NleKitResponse | JSONResponse:
    """Queue or return cached Pro Editor NLE Round-Trip Kit (+5 credits once per clip for Paid/Pro users)."""
    clip, job = await resolve_tenant_clip_and_job(session, current_user.id, clip_id, job_id=job_id)
    if job.assets_expired:
        raise HTTPException(status_code=410, detail="These clip assets have expired.")

    tier = (current_user.plan_tier or "free").strip().lower()
    if tier == "free":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "NLE_REQUIRES_PAID",
                "message": "Pro Editor NLE Round-Trip Kits require a Starter, Creator, or Pro plan.",
            },
        )

    slug = _slugify(clip.hook_title, fallback=f"{job.id}_{clip.clip_id}")
    bundle_url = f"/api/clips/{clip.clip_id}/bundle?job_id={job.id}&include_nle=true"
    expected_files = [
        f"{slug}_clean.mp4",
        f"{slug}_luma_matte.mp4",
        f"{slug}_captions.srt",
        f"{slug}_captions.ass",
        f"{slug}_depth_hero.ass",
        f"{slug}.otio",
        f"{slug}_premiere.xml",
        f"{slug}.fcpxml",
        "NLE_GUIDE.txt",
    ]
    cur_rev = int(getattr(clip, "layout_revision", 1) or 1)
    built_rev = int(getattr(clip, "nle_built_revision", 0) or 0)
    already_unlocked = bool(getattr(clip, "nle_unlocked", False))
    if already_unlocked and getattr(clip, "nle_clean_object_key", "") and built_rev >= cur_rev:
        return NleKitResponse(
            job_id=job.id,
            clip_id=clip.clip_id,
            status="ready",
            nle_unlocked=True,
            credits_charged=0,
            bundle_url=bundle_url,
            files=expected_files,
        )

    settings = get_settings()
    task_key = (settings.database_url, job.id, clip.clip_id)
    existing = _NLE_TASKS.get(task_key)
    if existing is not None and existing.get("status") == "processing":
        resp = NleKitResponse(
            job_id=job.id,
            clip_id=clip.clip_id,
            status="processing",
            nle_unlocked=already_unlocked,
            credits_charged=0,
            bundle_url=bundle_url,
            files=expected_files,
        )
        return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=resp.model_dump())

    charged_credits = 0 if already_unlocked else NLE_UPGRADE_CREDITS
    if charged_credits > 0:
        await debit_clip_nle_credits(current_user.id, job.id, clip.clip_id, cost=charged_credits)

    manifest = ClipManifest.load(clip.manifest_path) if Path(clip.manifest_path).exists() else None
    if manifest is None:
        if charged_credits > 0:
            await refund_clip_nle_credits(
                current_user.id, job.id, clip.clip_id, cost=charged_credits, note="Manifest missing"
            )
        raise HTTPException(status_code=404, detail="Clip manifest missing; NLE credits refunded.")

    clip_dir = Path(clip.rendered_path).parent
    source_clip_path = Path(clip.source_clip_path)

    _NLE_TASKS[task_key] = {
        "status": "processing",
        "nle_unlocked": already_unlocked,
        "nle_built_revision": built_rev,
        "credits_charged": charged_credits,
        "progress_pct": 5,
        "message": "Starting NLE Round-Trip Kit render...",
        "error": None,
        "bundle_url": bundle_url,
        "files": expected_files,
    }
    bg_task = asyncio.create_task(
        _run_nle_kit_background(
            task_key=task_key,
            user_id=current_user.id,
            job_id=job.id,
            clip_id=clip.clip_id,
            target_revision=cur_rev,
            slug=slug,
            bundle_url=bundle_url,
            expected_files=expected_files,
            manifest=manifest,
            source_clip_path=source_clip_path,
            clip_dir=clip_dir,
            charged_credits=charged_credits,
        )
    )
    _NLE_BG_REFS.add(bg_task)
    bg_task.add_done_callback(_NLE_BG_REFS.discard)

    resp = NleKitResponse(
        job_id=job.id,
        clip_id=clip.clip_id,
        status="processing",
        nle_unlocked=already_unlocked,
        credits_charged=charged_credits,
        bundle_url=bundle_url,
        files=expected_files,
    )
    return JSONResponse(status_code=status.HTTP_202_ACCEPTED, content=resp.model_dump())


@downloads_router.get("/clips/{clip_id}/nle-kit/status", response_model=NleKitStatusResponse)
async def get_clip_nle_kit_status(
    clip_id: str,
    job_id: str | None = Query(default=None),
    current_user: UserRecord = Depends(get_current_user),
    session=Depends(get_db_session),
) -> NleKitStatusResponse:
    """Poll background NLE Round-Trip Kit build state for a tenant clip."""
    clip, job = await resolve_tenant_clip_and_job(session, current_user.id, clip_id, job_id=job_id)
    slug = _slugify(clip.hook_title, fallback=f"{job.id}_{clip.clip_id}")
    bundle_url = f"/api/clips/{clip.clip_id}/bundle?job_id={job.id}&include_nle=true"
    expected_files = [
        f"{slug}_clean.mp4",
        f"{slug}_luma_matte.mp4",
        f"{slug}_captions.srt",
        f"{slug}_captions.ass",
        f"{slug}_depth_hero.ass",
        f"{slug}.otio",
        f"{slug}_premiere.xml",
        f"{slug}.fcpxml",
        "NLE_GUIDE.txt",
    ]
    settings = get_settings()
    task_key = (settings.database_url, job.id, clip.clip_id)
    task = _NLE_TASKS.get(task_key)
    if task is not None:
        return NleKitStatusResponse(
            job_id=job.id,
            clip_id=clip.clip_id,
            status=str(task.get("status", "idle")),
            nle_unlocked=bool(task.get("nle_unlocked") or clip.nle_unlocked),
            nle_built_revision=int(task.get("nle_built_revision") or getattr(clip, "nle_built_revision", 0) or 0),
            credits_charged=int(task.get("credits_charged") or 0),
            progress_pct=int(task.get("progress_pct") or 0),
            message=str(task.get("message") or ""),
            error=task.get("error"),
            bundle_url=bundle_url,
            files=expected_files,
        )

    if bool(getattr(clip, "nle_unlocked", False)) and getattr(clip, "nle_clean_object_key", ""):
        return NleKitStatusResponse(
            job_id=job.id,
            clip_id=clip.clip_id,
            status="ready",
            nle_unlocked=True,
            nle_built_revision=int(getattr(clip, "nle_built_revision", 0) or 0),
            credits_charged=0,
            progress_pct=100,
            message="NLE Round-Trip Kit ready.",
            error=None,
            bundle_url=bundle_url,
            files=expected_files,
        )

    return NleKitStatusResponse(
        job_id=job.id,
        clip_id=clip.clip_id,
        status="idle",
        nle_unlocked=False,
        nle_built_revision=0,
        credits_charged=0,
        progress_pct=0,
        message="NLE Round-Trip Kit not generated yet.",
        error=None,
        bundle_url=bundle_url,
        files=expected_files,
    )


@downloads_router.get("/clips/{clip_id}/bundle")
async def download_creator_export_kit(
    clip_id: str,
    job_id: str | None = Query(default=None),
    include_nle: bool = Query(default=False),
    current_user: UserRecord = Depends(get_current_user),
    session=Depends(get_db_session),
) -> FileResponse:
    """Build & stream a Creator Export Kit (.zip) off the event loop, removing temp ZIP afterward."""
    clip, job = await resolve_tenant_clip_and_job(session, current_user.id, clip_id, job_id=job_id)
    if job.assets_expired:
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="These clip assets have expired and been cleaned up.",
        )
    if include_nle and not bool(getattr(clip, "nle_unlocked", False)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "NLE_NOT_UNLOCKED",
                "message": "Unlock the Pro NLE Round-Trip Kit on this clip first (+5 credits).",
            },
        )

    manifest = ClipManifest.load(clip.manifest_path) if Path(clip.manifest_path).exists() else None
    slug = _slugify(clip.hook_title, fallback=f"{job.id}_{clip.clip_id}")
    storage = get_storage_backend()
    ep_pack = json.loads(job.episode_pack_json) if getattr(job, "episode_pack_json", None) else None
    src_title = job.original_filename or ""
    if getattr(job, "source_metadata_json", None):
        try:
            sm = json.loads(job.source_metadata_json)
            src_title = sm.get("source_title") or src_title
        except Exception:
            pass

    try:
        zip_path = await run_in_threadpool(
            _build_export_zip_sync, clip, manifest, slug, storage, include_nle, ep_pack, src_title
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Asset missing while building export kit: {exc}") from exc

    fname = f"{slug}_pro_nle_kit.zip" if include_nle else f"{slug}_export_kit.zip"
    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename=fname,
        background=BackgroundTask(_unlink_zip_bg, zip_path),
    )
