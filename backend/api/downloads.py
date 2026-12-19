"""Tenant-isolated downloads, HMAC-signed local media streaming, & Creator Export Kit (.zip)."""

from __future__ import annotations

import json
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
from backend.billing.credits import (
    NLE_UPGRADE_CREDITS,
    debit_clip_nle_credits,
    refund_clip_nle_credits,
)
from backend.config import get_settings
from backend.database import ClipRecord, JobRecord, get_db_session
from backend.models.saas import UserRecord
from backend.schemas import ClipSummary, DownloadUrlResponse, NleKitResponse
from backend.storage.manager import get_storage_backend, verify_local_media_signature
from worker.highlights import format_episode_notes_txt
from worker.manifest import ClipManifest, SceneLayoutMap, TemplateDirectorPlan, TextLayoutConfig
from worker.nle_export import build_nle_guide_txt, generate_nle_kit_for_clip
from worker.nle_timeline import write_nle_timeline_files

downloads_router = APIRouter(prefix="/api", tags=["downloads"])

AssetKind = Literal["video", "thumb_text", "thumb_clean", "source", "depth_proxy", "clean_video", "depth_matte"]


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


@downloads_router.post("/clips/{clip_id}/nle-kit", response_model=NleKitResponse)
async def upgrade_clip_nle_kit(
    clip_id: str,
    job_id: str | None = Query(default=None),
    current_user: UserRecord = Depends(get_current_user),
    session=Depends(get_db_session),
) -> NleKitResponse:
    """Generate & unlock the Pro Editor NLE Round-Trip Kit (+5 credits for Paid/Pro users)."""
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
    if bool(getattr(clip, "nle_unlocked", False)) and getattr(clip, "nle_clean_object_key", ""):
        return NleKitResponse(
            job_id=job.id,
            clip_id=clip.clip_id,
            nle_unlocked=True,
            credits_charged=0,
            bundle_url=bundle_url,
            files=expected_files,
        )

    await debit_clip_nle_credits(current_user.id, job.id, clip.clip_id, cost=NLE_UPGRADE_CREDITS)
    manifest = ClipManifest.load(clip.manifest_path) if Path(clip.manifest_path).exists() else None
    if manifest is None:
        await refund_clip_nle_credits(
            current_user.id, job.id, clip.clip_id, cost=NLE_UPGRADE_CREDITS, note="Manifest missing"
        )
        raise HTTPException(status_code=404, detail="Clip manifest missing; NLE credits refunded.")

    settings = get_settings()
    storage = get_storage_backend(settings)
    clip_dir = Path(clip.rendered_path).parent
    source_clip_path = Path(clip.source_clip_path)

    try:
        artifacts = await run_in_threadpool(
            generate_nle_kit_for_clip,
            manifest=manifest,
            source_clip_path=source_clip_path,
            clip_dir=clip_dir,
            slug=slug,
            settings=settings,
        )
        clean_key = await run_in_threadpool(
            storage.upload_clip_file,
            current_user.id,
            job.id,
            clip.clip_id,
            artifacts.clean_mp4.name,
            artifacts.clean_mp4,
            "video/mp4",
        )
        matte_key = await run_in_threadpool(
            storage.upload_clip_file,
            current_user.id,
            job.id,
            clip.clip_id,
            artifacts.luma_matte_mp4.name,
            artifacts.luma_matte_mp4,
            "video/mp4",
        )
        srt_key = await run_in_threadpool(
            storage.upload_clip_file,
            current_user.id,
            job.id,
            clip.clip_id,
            artifacts.captions_srt.name,
            artifacts.captions_srt,
            "text/plain",
        )
        ass_key = await run_in_threadpool(
            storage.upload_clip_file,
            current_user.id,
            job.id,
            clip.clip_id,
            artifacts.captions_ass.name,
            artifacts.captions_ass,
            "text/plain",
        )
        depth_ass_key = await run_in_threadpool(
            storage.upload_clip_file,
            current_user.id,
            job.id,
            clip.clip_id,
            artifacts.depth_hero_ass.name,
            artifacts.depth_hero_ass,
            "text/plain",
        )
        otio_key = (
            await run_in_threadpool(
                storage.upload_clip_file,
                current_user.id,
                job.id,
                clip.clip_id,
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
                current_user.id,
                job.id,
                clip.clip_id,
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
                current_user.id,
                job.id,
                clip.clip_id,
                artifacts.fcpxml_path.name,
                artifacts.fcpxml_path,
                "application/xml",
            )
            if artifacts.fcpxml_path
            else ""
        )
    except Exception as exc:
        await refund_clip_nle_credits(
            current_user.id, job.id, clip.clip_id, cost=NLE_UPGRADE_CREDITS, note=str(exc)
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"NLE Round-Trip Kit generation failed (credits refunded): {exc}",
        ) from exc

    clip.nle_clean_object_key = clean_key
    clip.nle_matte_object_key = matte_key
    clip.nle_srt_object_key = srt_key
    clip.nle_ass_object_key = ass_key
    clip.nle_depth_ass_object_key = depth_ass_key
    clip.otio_object_key = otio_key
    clip.premiere_xml_object_key = premiere_key
    clip.fcpxml_object_key = fcpxml_key
    clip.nle_unlocked = True
    await session.commit()

    return NleKitResponse(
        job_id=job.id,
        clip_id=clip.clip_id,
        nle_unlocked=True,
        credits_charged=NLE_UPGRADE_CREDITS,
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
