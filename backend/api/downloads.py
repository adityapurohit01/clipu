"""Tenant-isolated downloads, HMAC-signed local media streaming, & Creator Export Kit (.zip)."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from backend.auth.supabase_auth import get_current_user
from backend.config import get_settings
from backend.database import ClipRecord, JobRecord, get_db_session
from backend.models.saas import UserRecord
from backend.schemas import ClipSummary, DownloadUrlResponse
from backend.storage.manager import get_storage_backend, verify_local_media_signature
from worker.manifest import ClipManifest

downloads_router = APIRouter(prefix="/api", tags=["downloads"])

AssetKind = Literal["video", "thumb_text", "thumb_clean", "source"]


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
        }
    storage = get_storage_backend(settings)
    v_key = clip.video_object_key or clip.rendered_path
    tt_key = clip.thumb_text_object_key or str(Path(clip.rendered_path).parent / "thumbnail_text.jpg")
    tc_key = clip.thumb_clean_object_key or str(Path(clip.rendered_path).parent / "thumbnail_clean.jpg")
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

    dur_sec = clip.duration_sec
    if dur_sec <= 0.0 and loaded_manifest and loaded_manifest.shots:
        dur_sec = round(max(s.end for s in loaded_manifest.shots), 2)

    clip_dir = Path(clip.rendered_path).parent
    has_thumb = (clip_dir / "thumbnail_text.jpg").exists() or bool(clip.thumb_text_object_key) or bool(
        loaded_manifest and loaded_manifest.thumbnail.rendered_path
    )
    has_clean_thumb = (clip_dir / "thumbnail_clean.jpg").exists() or bool(clip.thumb_clean_object_key) or bool(
        loaded_manifest and loaded_manifest.thumbnail.clean_path
    )
    signed = build_clip_signed_urls(clip, assets_expired=assets_expired)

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
        watermark=loaded_manifest.watermark if loaded_manifest else False,
        social_caption=clip.social_caption,
        one_line_caption=loaded_manifest.one_line_caption if loaded_manifest else clip.social_caption,
        yt_shorts_title=loaded_manifest.yt_shorts_title if loaded_manifest else clip.hook_title,
        ig_hashtags=loaded_manifest.ig_hashtags if loaded_manifest else [],
        yt_hashtags=loaded_manifest.yt_hashtags if loaded_manifest else [],
        scraped_tags_used=loaded_manifest.scraped_tags_used if loaded_manifest else [],
        credit_line=loaded_manifest.credit_line if loaded_manifest else "",
        render_version=clip.render_version,
        video_url=signed["preview_video_url"] or f"/api/jobs/{clip.job_id}/clips/{clip.clip_id}/video?v={clip.render_version}",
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
        assets_expired=assets_expired,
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

        with tempfile.NamedTemporaryFile(delete=False, prefix="clipu_bundle_", suffix=".zip") as tf:
            zip_path = Path(tf.name)

        with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_STORED) as zf:
            zf.write(local_mp4, arcname=f"{slug}_clip.mp4")
            if local_tt and local_tt.exists():
                zf.write(local_tt, arcname=f"{slug}_thumbnail_text.jpg")
            if local_tc and local_tc.exists():
                zf.write(local_tc, arcname=f"{slug}_thumbnail_clean.jpg")
            zf.write(copy_txt, arcname="post_copy.txt")
        return zip_path
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _unlink_zip_bg(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except (PermissionError, OSError):
        pass


@downloads_router.get("/clips/{clip_id}/bundle")
async def download_creator_export_kit(
    clip_id: str,
    job_id: str | None = Query(default=None),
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

    manifest = ClipManifest.load(clip.manifest_path) if Path(clip.manifest_path).exists() else None
    slug = _slugify(clip.hook_title, fallback=f"{job.id}_{clip.clip_id}")
    storage = get_storage_backend()

    try:
        zip_path = await run_in_threadpool(_build_export_zip_sync, clip, manifest, slug, storage)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Asset missing while building export kit: {exc}") from exc

    return FileResponse(
        zip_path,
        media_type="application/zip",
        filename=f"{slug}_export_kit.zip",
        background=BackgroundTask(_unlink_zip_bg, zip_path),
    )
