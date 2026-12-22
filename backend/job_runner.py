"""Background job runner with sequential local queue (16 GB RAM safe) & Modal/Redis adapter interface."""

from __future__ import annotations

import asyncio
import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, cast

from sqlalchemy import select

from backend.billing.credits import refund_job_credits
from backend.config import CaptionScript, PacingMode, STTMode, get_settings
from backend.database import ClipRecord, JobRecord, get_session_factory
from backend.models.saas import UserRecord
from backend.storage.manager import get_storage_backend
from worker.compute_adapter import (
    dispatch_modal_bake,
    get_compute_profile,
    should_dispatch_to_modal,
)
from worker.hardware import log_hardware_profile_once
from worker.manifest import CaptionPreset
from worker.pipeline import bake_clip, rerender_clip, run_full_pipeline

logger = logging.getLogger(__name__)


class JobQueueAdapter(ABC):
    """Queue interface allowing local sequential worker or future Redis/Modal dispatch."""

    @abstractmethod
    async def start(self) -> None: ...

    @abstractmethod
    async def stop(self) -> None: ...

    @abstractmethod
    async def enqueue(self, job_id: str) -> None: ...

    @abstractmethod
    def subscribe(self, job_id: str) -> asyncio.Queue[dict[str, Any]]: ...

    @abstractmethod
    def unsubscribe(self, job_id: str, queue: asyncio.Queue[dict[str, Any]]) -> None: ...


class LocalSequentialJobRunner(JobQueueAdapter):
    """Sequential in-process async queue enforcing concurrency=1 in local_amd mode."""

    def __init__(self) -> None:
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._worker_tasks: list[asyncio.Task[None]] = []
        self._subscribers: dict[str, list[asyncio.Queue[dict[str, Any]]]] = {}
        self._running = False

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        settings = get_settings()
        log_hardware_profile_once(settings)
        profile = get_compute_profile(settings.compute_mode)
        if settings.compute_mode == "local_amd":
            concurrency = max(1, min(settings.max_concurrent_renders, profile.max_clip_concurrency))
        else:
            concurrency = max(1, settings.max_concurrent_renders)
        for idx in range(concurrency):
            task = asyncio.create_task(self._worker_loop(idx), name=f"clipforge-worker-{idx}")
            self._worker_tasks.append(task)
        logger.info("Started LocalSequentialJobRunner (concurrency=%d)", concurrency)

    async def stop(self) -> None:
        self._running = False
        for task in self._worker_tasks:
            task.cancel()
        if self._worker_tasks:
            await asyncio.gather(*self._worker_tasks, return_exceptions=True)
        self._worker_tasks.clear()

    async def enqueue(self, job_id: str) -> None:
        await self._queue.put(job_id)
        await self._broadcast(
            job_id,
            {
                "status": "queued",
                "stage": "queued",
                "progress": 0,
                "message": "Queued for processing",
                "openrouter_cost_usd": 0.0,
            },
        )

    def subscribe(self, job_id: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=32)
        self._subscribers.setdefault(job_id, []).append(q)
        return q

    def unsubscribe(self, job_id: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        subs = self._subscribers.get(job_id, [])
        if queue in subs:
            subs.remove(queue)

    async def _broadcast(self, job_id: str, event: dict[str, Any]) -> None:
        for q in list(self._subscribers.get(job_id, [])):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            await q.put(event)

    async def _update_job_status(
        self,
        job_id: str,
        status: str,
        stage: str,
        progress: int,
        message: str,
        cost_usd: float | None = None,
        error: str | None = None,
    ) -> None:
        factory = get_session_factory()
        current_cost = 0.0
        async with factory() as session:
            job = await session.get(JobRecord, job_id)
            if job:
                job.status = status
                job.stage = stage
                job.progress = progress
                job.message = message
                if cost_usd is not None:
                    job.openrouter_cost_usd = cost_usd
                current_cost = job.openrouter_cost_usd
                if error is not None:
                    job.error = error

                # Sync linked Autopilot discovered_videos status & channel rolling median
                from datetime import datetime, timezone
                from statistics import median
                from backend.models.discovery import DiscoveredVideoRecord, WatchedChannelRecord

                disc_vid = (
                    await session.execute(
                        select(DiscoveredVideoRecord).where(
                            DiscoveredVideoRecord.clipforge_job_id == job_id
                        )
                    )
                ).scalar_one_or_none()
                if disc_vid is not None:
                    if status == "processing":
                        disc_vid.status = "PROCESSING"
                    elif status == "completed":
                        disc_vid.status = "COMPLETED"
                        disc_vid.processed_at = datetime.now(timezone.utc)
                    elif status == "failed":
                        disc_vid.status = "FAILED"
                        disc_vid.processed_at = datetime.now(timezone.utc)

                    if status in ("completed", "failed"):
                        recent_views = (
                            await session.execute(
                                select(DiscoveredVideoRecord.view_count)
                                .where(DiscoveredVideoRecord.channel_id == disc_vid.channel_id)
                                .order_by(DiscoveredVideoRecord.discovered_at.desc())
                                .limit(10)
                            )
                        ).scalars().all()
                        ch_row = (
                            await session.execute(
                                select(WatchedChannelRecord).where(
                                    WatchedChannelRecord.channel_id == disc_vid.channel_id
                                )
                            )
                        ).scalar_one_or_none()
                        if ch_row and recent_views:
                            ch_row.median_views = max(1000, int(median(recent_views)))

                await session.commit()
        await self._broadcast(
            job_id,
            {
                "status": status,
                "stage": stage,
                "progress": progress,
                "message": message,
                "openrouter_cost_usd": current_cost,
                "error": error,
            },
        )

    async def _worker_loop(self, worker_idx: int) -> None:
        while self._running:
            try:
                job_id = await self._queue.get()
            except asyncio.CancelledError:
                break

            try:
                await self._execute_job(job_id)
            except Exception as exc:
                logger.exception("Job %s failed on worker %d: %s", job_id, worker_idx, exc)
                await self._update_job_status(
                    job_id,
                    status="failed",
                    stage="failed",
                    progress=100,
                    message="Processing failed",
                    error=str(exc),
                )
                await refund_job_credits(job_id, note=f"Pipeline failed: {str(exc)[:180]}")
                await self._cleanup_uploaded_source(job_id)
            finally:
                self._queue.task_done()

    async def _cleanup_uploaded_source(self, job_id: str) -> None:
        settings = get_settings()
        factory = get_session_factory()
        async with factory() as session:
            job = await session.get(JobRecord, job_id)
            if not job:
                return
            source_type = job.source_type
            source_value = job.source_value
        if source_type == "upload":
            src_path = Path(source_value)
            try:
                if src_path.exists() and src_path.parent.resolve() == settings.uploads_dir.resolve():
                    src_path.unlink(missing_ok=True)
            except OSError:
                pass
        elif source_type == "r2" and source_value:
            try:
                storage = get_storage_backend(settings)
                await asyncio.to_thread(storage.delete_object, source_value)
            except Exception:
                pass

    async def _execute_job(self, job_id: str) -> None:
        settings = get_settings()
        factory = get_session_factory()
        async with factory() as session:
            job = await session.get(JobRecord, job_id)
            if not job:
                return
            user_id = job.user_id
            source_type = job.source_type
            source_value = job.source_value
            target_clips = job.target_clips
            max_duration_sec = getattr(job, "max_duration_sec", 180.0)
            pacing_mode = cast(PacingMode, job.pacing_mode)
            stt_mode = cast(STTMode, job.stt_mode)
            caption_preset = cast(CaptionPreset, job.caption_preset)
            template_id = getattr(job, "template_id", "hormozi_punch") or "hormozi_punch"
            template_mode = getattr(job, "template_mode", "single") or "single"
            raw_pref = getattr(job, "preferred_template_ids_json", None)
            preferred_template_ids = json.loads(raw_pref) if raw_pref else []
            user_row = await session.get(UserRecord, user_id) if user_id else None
            plan_tier = user_row.plan_tier if user_row else "free"
            raw_overrides = getattr(job, "template_overrides_json", None)
            template_overrides = json.loads(raw_overrides) if raw_overrides else None
            brand_kit_id = getattr(job, "brand_kit_id", None)
            depth_mode = getattr(job, "depth_mode", "selective_burst") or "selective_burst"
            include_nle_kit = bool(getattr(job, "include_nle_kit", False))
            bake_upfront = bool(getattr(job, "bake_upfront", False))
            caption_script = cast(CaptionScript, job.caption_script)
            show_hook_banner = getattr(job, "show_hook_banner", True)
            watermark = getattr(job, "is_watermarked", True)
            enable_hook_reordering = job.enable_hook_reordering
            enable_silence_trimming = job.enable_silence_trimming
            enable_audio_polish = bool(getattr(job, "enable_audio_polish", True))
            enable_dereverb = bool(getattr(job, "enable_dereverb", False))
            enable_jumpcuts = bool(getattr(job, "enable_jumpcuts", False))
            enable_dynamic_zooms = bool(getattr(job, "enable_dynamic_zooms", True))
            enable_sfx = bool(getattr(job, "enable_sfx", True))
            music_bed = str(getattr(job, "music_bed", "none") or "none")
            enable_broll = bool(getattr(job, "enable_broll", False))
            custom_prompt = getattr(job, "custom_prompt", None)
            look_preset = str(getattr(job, "look_preset", "classic") or "classic")
            look_accent_color = getattr(job, "look_accent_color", None)
            look_subformat = getattr(job, "look_subformat", None)
            output_aspect = str(getattr(job, "output_aspect", "9:16") or "9:16")
            full_clip = bool(getattr(job, "full_clip", False))
            enable_hook_swap = bool(getattr(job, "enable_hook_swap", True))
            raw_bc = getattr(job, "brief_constraints_json", None)
            brief_constraints = json.loads(raw_bc) if raw_bc else None
            script_topic = getattr(job, "script_topic", None)
            script_text = getattr(job, "script_text", None)
            raw_photos = getattr(job, "opening_photo_paths_json", None)
            opening_photo_paths = json.loads(raw_photos) if raw_photos else None
            generate_ep_pack = bool((template_overrides or {}).get("generate_episode_pack", False))

            custom_look_dict: dict[str, Any] | None = None
            if look_preset.startswith("custom_"):
                from backend.models.saas import CustomLookRecord

                cl_row = (
                    await session.execute(
                        select(CustomLookRecord).where(
                            CustomLookRecord.user_id == user_id,
                            CustomLookRecord.name.is_not(None),
                        )
                    )
                ).scalars().all()
                for item in cl_row:
                    try:
                        cfg_d = json.loads(item.preset_config_json)
                        if cfg_d.get("preset_id") == look_preset or item.id == look_preset:
                            custom_look_dict = cfg_d
                            break
                    except Exception:
                        continue

            brand_kit_override: dict[str, Any] | None = None
            if brand_kit_id:
                from backend.models.saas import BrandKitRecord

                bk_row = await session.get(BrandKitRecord, brand_kit_id)
                if bk_row and bk_row.user_id == user_id:
                    brand_kit_override = dict(bk_row.overrides_json or {})

        async def _progress_cb(stage: str, progress: int, message: str, cost_usd: float = 0.0) -> None:
            # Never emit status="completed" before ClipRecord rows & deliverables are committed below
            eff_stage = "packaging" if stage == "completed" else stage
            eff_progress = 99 if stage == "completed" else progress
            await self._update_job_status(job_id, "processing", eff_stage, eff_progress, message, cost_usd=cost_usd)

        await self._update_job_status(job_id, "processing", "ingesting", 5, "Starting pipeline", cost_usd=0.0)

        meta, _transcript, outputs, total_cost = await run_full_pipeline(
            job_id=job_id,
            source_type=source_type,
            source_value=source_value,
            target_clips=target_clips,
            max_duration_sec=max_duration_sec,
            pacing_mode=pacing_mode,
            stt_mode=stt_mode,
            caption_preset=caption_preset,
            template_id=template_id,
            template_mode=template_mode,
            preferred_template_ids=preferred_template_ids,
            plan_tier=plan_tier,
            template_overrides=template_overrides,
            brand_kit_id=brand_kit_id,
            depth_mode=depth_mode,
            include_nle_kit=include_nle_kit,
            caption_script=caption_script,
            show_hook_banner=show_hook_banner,
            watermark=watermark,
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
            generate_episode_pack_flag=generate_ep_pack,
            bake_upfront=bake_upfront,
            settings=settings,
            progress_cb=_progress_cb,
            user_id=user_id,
            look_preset=look_preset,
            look_accent_color=look_accent_color,
            look_subformat=look_subformat,
            output_aspect=output_aspect,
            full_clip=full_clip,
            opening_photo_paths=opening_photo_paths,
            brief_constraints=brief_constraints,
            enable_hook_swap=enable_hook_swap,
            custom_look_dict=custom_look_dict,
            brand_kit_override=brand_kit_override,
            script_topic=script_topic,
            script_text=script_text,
        )

        if not outputs:
            await self._update_job_status(
                job_id,
                status="failed",
                stage="failed",
                progress=100,
                message="No usable clips produced",
                cost_usd=total_cost,
                error="No usable clips could be generated from this video.",
            )
            await refund_job_credits(job_id, note="No usable clips produced")
            await self._cleanup_uploaded_source(job_id)
            return

        storage = get_storage_backend(settings)
        uploaded_keys_by_clip: dict[str, dict[str, str]] = {}
        for out in outputs:
            merged_keys = dict(out.uploaded_keys or {})
            if not merged_keys.get("video_object_key"):
                clip_dir = out.rendered_path.parent
                t_text = clip_dir / "thumbnail_text.jpg"
                t_clean = clip_dir / "thumbnail_clean.jpg"
                d_proxy = clip_dir / "stacked_depth_proxy.mp4"
                c_plate = clip_dir / "clean_reframed.mp4"
                d_matte = clip_dir / "depth_matte.mp4"
                keys = await asyncio.to_thread(
                    storage.upload_clip_assets,
                    user_id,
                    job_id,
                    out.clip_id,
                    out.rendered_path,
                    t_text if t_text.exists() else None,
                    t_clean if t_clean.exists() else None,
                    d_proxy if d_proxy.exists() else None,
                    c_plate if c_plate.exists() else None,
                    d_matte if d_matte.exists() else None,
                )
                merged_keys.update(keys)
            uploaded_keys_by_clip[out.clip_id] = merged_keys

        async with factory() as session:
            job = await session.get(JobRecord, job_id)
            if not job:
                return
            job.openrouter_cost_usd = total_cost
            job.source_duration_sec = float(meta.duration or job.source_duration_sec or 0.0)
            if _transcript.episode_pack:
                job.episode_pack_json = json.dumps(_transcript.episode_pack)
            job.source_metadata_json = json.dumps(
                {
                    "width": meta.width,
                    "height": meta.height,
                    "fps": meta.fps,
                    "duration": meta.duration,
                    "has_audio": meta.has_audio,
                    "video_codec": meta.video_codec,
                    "heatmap_peaks": meta.heatmap_peaks,
                    "source_title": meta.source_title,
                    "source_channel_name": meta.source_channel_name,
                    "source_category": meta.source_category,
                    "scraped_description_hashtags": meta.scraped_description_hashtags,
                    "scraped_video_tags": meta.scraped_video_tags,
                }
            )
            existing = (
                await session.execute(select(ClipRecord).where(ClipRecord.job_id == job_id))
            ).scalars().all()
            for row in existing:
                await session.delete(row)

            for out in outputs:
                dur_sec = round(max((s.end for s in out.manifest.shots), default=0.0), 2)
                if dur_sec <= 0.0 and out.edl is not None:
                    dur_sec = round(float(out.edl.duration_sec or 0.0), 2)
                if dur_sec <= 0.0 and out.manifest.captions.words:
                    dur_sec = round(max(w.end for w in out.manifest.captions.words), 2)
                keys = uploaded_keys_by_clip.get(out.clip_id, {})
                is_faceless_out = look_preset in ("explainer", "retro", "vox_collage")
                is_baked = bool(bake_upfront or is_faceless_out or out.rendered_path.exists())
                edl_obj = out.edl
                scorecard_payload = None
                if edl_obj is not None:
                    scorecard_payload = {
                        "pass_a": edl_obj.critic_pass_a.model_dump() if edl_obj.critic_pass_a else None,
                        "pass_b": edl_obj.critic_pass_b.model_dump() if edl_obj.critic_pass_b else None,
                    }
                session.add(
                    ClipRecord(
                        job_id=job_id,
                        clip_id=out.clip_id,
                        virality_score=out.manifest.virality_score,
                        yt_shorts_score=out.manifest.yt_shorts_score,
                        ig_reels_score=out.manifest.ig_reels_score,
                        best_platform=out.manifest.best_platform,
                        arc_type=out.manifest.arc_type,
                        setup_summary=out.manifest.setup_summary,
                        payoff_summary=out.manifest.payoff_summary,
                        duration_sec=dur_sec,
                        virality_reason=out.manifest.virality_reason,
                        hook_title=out.manifest.hook_title,
                        social_caption=out.manifest.social_caption,
                        manifest_path=str(out.manifest_path),
                        source_clip_path=str(out.source_clip_path),
                        rendered_path=str(out.rendered_path),
                        video_object_key=keys.get("video_object_key", ""),
                        clean_object_key=keys.get("clean_object_key") or None,
                        thumb_text_object_key=keys.get("thumb_text_object_key", ""),
                        thumb_clean_object_key=keys.get("thumb_clean_object_key", ""),
                        depth_proxy_object_key=keys.get("depth_proxy_object_key", ""),
                        depth_matte_object_key=keys.get("depth_matte_object_key") or None,
                        depth_matte_intervals_json=(
                            json.dumps(out.manifest.depth_matte_intervals)
                            if out.manifest.depth_matte_intervals
                            else None
                        ),
                        scene_layout_map_json=(
                            out.manifest.scene_layout_map.model_dump_json()
                            if out.manifest.scene_layout_map is not None
                            else None
                        ),
                        text_layout_json=(
                            out.manifest.text_layout.model_dump_json()
                            if out.manifest.text_layout is not None
                            else None
                        ),
                        nle_clean_object_key=keys.get("nle_clean_object_key", ""),
                        nle_matte_object_key=keys.get("nle_matte_object_key", ""),
                        nle_srt_object_key=keys.get("nle_srt_object_key", ""),
                        nle_ass_object_key=keys.get("nle_ass_object_key", ""),
                        nle_depth_ass_object_key=keys.get("nle_depth_ass_object_key", ""),
                        otio_object_key=keys.get("otio_object_key", ""),
                        premiere_xml_object_key=keys.get("premiere_xml_object_key", ""),
                        fcpxml_object_key=keys.get("fcpxml_object_key", ""),
                        nle_unlocked=bool(keys.get("nle_unlocked")),
                        include_nle_kit=include_nle_kit,
                        depth_mode=depth_mode,
                        depth_applied=bool(out.manifest.depth_applied),
                        depth_fallback_reason=out.manifest.depth_fallback_reason,
                        brand_kit_id=brand_kit_id,
                        template_id=out.manifest.captions.template_id,
                        template_mode=out.manifest.captions.template_mode,
                        preferred_template_ids_json=(
                            json.dumps(out.manifest.captions.preferred_template_ids)
                            if out.manifest.captions.preferred_template_ids
                            else None
                        ),
                        template_plan_json=(
                            out.manifest.captions.template_plan.model_dump_json()
                            if out.manifest.captions.template_plan is not None
                            else None
                        ),
                        template_overrides_json=(
                            json.dumps(out.manifest.captions.template_overrides)
                            if out.manifest.captions.template_overrides
                            else raw_overrides
                        ),
                        edl_json=edl_obj.model_dump_json() if edl_obj is not None else None,
                        critic_scorecard_json=json.dumps(scorecard_payload) if scorecard_payload is not None else None,
                        editorial_genre=(edl_obj.content_domain or edl_obj.genre) if edl_obj is not None else "podcast",
                        hook_mode=edl_obj.hook_plan.hook_mode if edl_obj is not None else "straight_cold_open",
                        look_preset=edl_obj.look_preset if edl_obj is not None else look_preset,
                        look_accent_color=edl_obj.look_accent_color if edl_obj is not None else look_accent_color,
                        mograph_plan_json=(
                            json.dumps([c.model_dump() for c in edl_obj.mograph_cues]) if edl_obj is not None else None
                        ),
                        approval_table_json=(
                            json.dumps([r.model_dump() for r in edl_obj.approval_table]) if edl_obj is not None else None
                        ),
                        rendered_16x9_path=(
                            str(out.rendered_16x9_path)
                            if out.rendered_16x9_path and out.rendered_16x9_path.exists()
                            else None
                        ),
                        render_version=1,
                        render_state=("baked_current" if is_baked else "preview_ready"),
                        layout_revision=1,
                        baked_revision=(1 if is_baked else 0),
                        nle_built_revision=(1 if keys.get("nle_clean_object_key") else 0),
                    )
                )
            job.status = "completed"
            job.stage = "completed"
            job.progress = 100
            job.message = f"Completed {len(outputs)} clips"
            await session.commit()

        await self._cleanup_uploaded_source(job_id)

        if settings.auto_cleanup_raw_media and settings.raw_media_ttl_hours == 0:
            from worker.cleanup import cleanup_job_raw_media

            await asyncio.to_thread(cleanup_job_raw_media, settings.jobs_dir / job_id, "COMPLETED")

        await self._broadcast(
            job_id,
            {
                "status": "completed",
                "stage": "completed",
                "progress": 100,
                "message": f"Completed {len(outputs)} clips",
                "openrouter_cost_usd": total_cost,
            },
        )


_runner_instance: LocalSequentialJobRunner | None = None


def get_job_runner() -> LocalSequentialJobRunner:
    global _runner_instance
    if _runner_instance is None:
        _runner_instance = LocalSequentialJobRunner()
    return _runner_instance


async def _probe_rendered_duration_sec(rendered_path) -> float | None:
    """Return rounded MP4 duration in seconds so DB metadata tracks trimmed re-renders."""
    try:
        from worker.ingest import probe_media

        rendered_meta = await asyncio.to_thread(probe_media, rendered_path)
        if rendered_meta.duration > 0.1:
            return round(float(rendered_meta.duration), 3)
    except Exception:
        return None
    return None


async def run_selective_rerender(job_id: str, clip_id: str, manifest) -> int:
    """Re-render a single clip from updated manifest.json, preserve tier watermark, re-upload & bump version."""
    settings = get_settings()
    factory = get_session_factory()
    user_id = ""
    async with factory() as session:
        job = await session.get(JobRecord, job_id)
        if job:
            user_id = job.user_id
            manifest.watermark = bool(job.is_watermarked)

    rendered_path = await asyncio.to_thread(rerender_clip, job_id, clip_id, manifest, settings)
    rendered_duration_sec = await _probe_rendered_duration_sec(rendered_path)
    clip_dir = rendered_path.parent
    storage = get_storage_backend(settings)
    t_text = clip_dir / "thumbnail_text.jpg"
    t_clean = clip_dir / "thumbnail_clean.jpg"
    d_proxy = clip_dir / "stacked_depth_proxy.mp4"
    c_plate = clip_dir / "clean_reframed.mp4"
    d_matte = clip_dir / "depth_matte.mp4"
    keys = await asyncio.to_thread(
        storage.upload_clip_assets,
        user_id or "default",
        job_id,
        clip_id,
        rendered_path,
        t_text if t_text.exists() else None,
        t_clean if t_clean.exists() else None,
        d_proxy if d_proxy.exists() else None,
        c_plate if c_plate.exists() else None,
        d_matte if d_matte.exists() else None,
    )

    async with factory() as session:
        clip = (
            await session.execute(
                select(ClipRecord).where(
                    ClipRecord.job_id == job_id,
                    ClipRecord.clip_id == clip_id,
                )
            )
        ).scalar_one_or_none()
        if clip:
            clip.virality_score = manifest.virality_score
            clip.virality_reason = manifest.virality_reason
            clip.hook_title = manifest.hook_title
            clip.social_caption = manifest.social_caption
            if keys.get("video_object_key"):
                clip.video_object_key = keys["video_object_key"]
            if keys.get("clean_object_key"):
                clip.clean_object_key = keys["clean_object_key"]
            if keys.get("thumb_text_object_key"):
                clip.thumb_text_object_key = keys["thumb_text_object_key"]
            if keys.get("thumb_clean_object_key"):
                clip.thumb_clean_object_key = keys["thumb_clean_object_key"]
            if keys.get("depth_proxy_object_key"):
                clip.depth_proxy_object_key = keys["depth_proxy_object_key"]
            if keys.get("depth_matte_object_key"):
                clip.depth_matte_object_key = keys["depth_matte_object_key"]
            clip.depth_matte_intervals_json = (
                json.dumps(manifest.depth_matte_intervals)
                if manifest.depth_matte_intervals
                else None
            )
            clip.scene_layout_map_json = (
                manifest.scene_layout_map.model_dump_json()
                if manifest.scene_layout_map is not None
                else clip.scene_layout_map_json
            )
            clip.text_layout_json = (
                manifest.text_layout.model_dump_json()
                if manifest.text_layout is not None
                else clip.text_layout_json
            )
            clip.template_id = manifest.captions.template_id or clip.template_id
            clip.template_mode = manifest.captions.template_mode or "single"
            clip.preferred_template_ids_json = (
                json.dumps(manifest.captions.preferred_template_ids)
                if manifest.captions.preferred_template_ids
                else None
            )
            clip.template_plan_json = (
                manifest.captions.template_plan.model_dump_json()
                if manifest.captions.template_plan is not None
                else None
            )
            clip.depth_applied = bool(manifest.depth_applied)
            clip.depth_fallback_reason = manifest.depth_fallback_reason or ""
            clip.template_overrides_json = (
                json.dumps(manifest.captions.template_overrides)
                if manifest.captions.template_overrides
                else None
            )
            if rendered_duration_sec is not None:
                clip.duration_sec = rendered_duration_sec
            clip.render_version += 1
            clip.baked_revision = int(getattr(clip, "layout_revision", 1) or 1)
            clip.render_state = "baked_current"
            await session.commit()
            return clip.render_version
    return 1


async def run_deferred_bake(
    job_id: str, clip_id: str, manifest
) -> tuple[int, bool, list[list[float]]]:
    """Deferred HD Bake directly over clean_reframed.mp4 (+ depth_matte.mp4), bumping render_version."""
    settings = get_settings()
    factory = get_session_factory()
    user_id = ""
    async with factory() as session:
        job = await session.get(JobRecord, job_id)
        if job:
            user_id = job.user_id
            manifest.watermark = bool(job.is_watermarked)

    if should_dispatch_to_modal(settings):
        remote_res = await asyncio.to_thread(
            dispatch_modal_bake,
            {"job_id": job_id, "clip_id": clip_id, "manifest_json": manifest.model_dump(mode="json")},
        )
        rendered_path = Path(str(remote_res["rendered_path"]))
        used_fast = bool(remote_res.get("used_fast", True))
        rematted = list(remote_res.get("rematted") or [])
    else:
        rendered_path, used_fast, rematted = await asyncio.to_thread(
            bake_clip, job_id, clip_id, manifest, settings
        )
    rendered_duration_sec = await _probe_rendered_duration_sec(rendered_path)
    clip_dir = rendered_path.parent
    storage = get_storage_backend(settings)
    d_proxy = clip_dir / "stacked_depth_proxy.mp4"
    d_matte = clip_dir / "depth_matte.mp4"
    c_plate = clip_dir / "clean_reframed.mp4"
    keys = await asyncio.to_thread(
        storage.upload_clip_assets,
        user_id or "default",
        job_id,
        clip_id,
        rendered_path,
        None,
        None,
        d_proxy if d_proxy.exists() else None,
        c_plate if c_plate.exists() else None,
        d_matte if d_matte.exists() else None,
    )

    async with factory() as session:
        clip = (
            await session.execute(
                select(ClipRecord).where(
                    ClipRecord.job_id == job_id,
                    ClipRecord.clip_id == clip_id,
                )
            )
        ).scalar_one_or_none()
        if clip:
            if keys.get("video_object_key"):
                clip.video_object_key = keys["video_object_key"]
            if keys.get("clean_object_key"):
                clip.clean_object_key = keys["clean_object_key"]
            if keys.get("depth_proxy_object_key"):
                clip.depth_proxy_object_key = keys["depth_proxy_object_key"]
            if keys.get("depth_matte_object_key"):
                clip.depth_matte_object_key = keys["depth_matte_object_key"]
            clip.depth_matte_intervals_json = (
                json.dumps(manifest.depth_matte_intervals)
                if manifest.depth_matte_intervals
                else None
            )
            clip.text_layout_json = (
                manifest.text_layout.model_dump_json()
                if manifest.text_layout is not None
                else clip.text_layout_json
            )
            clip.depth_applied = bool(manifest.depth_applied)
            clip.depth_fallback_reason = manifest.depth_fallback_reason or ""
            if rendered_duration_sec is not None:
                clip.duration_sec = rendered_duration_sec
            clip.render_version += 1
            clip.baked_revision = int(getattr(clip, "layout_revision", 1) or 1)
            clip.render_state = "baked_current"
            await session.commit()
            return clip.render_version, used_fast, rematted
    return 1, used_fast, rematted
