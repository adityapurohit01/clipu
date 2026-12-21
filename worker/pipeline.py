"""End-to-end Clip-First 7-stage pipeline orchestrator with bounded GPU parallel clip fan-out."""

from __future__ import annotations

import asyncio
import concurrent.futures
import gc
import logging
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

from backend.config import (
    HARD_MAX_CLIP_DURATION_SEC,
    SAFE_RENDER_CEILING_SEC,
    CaptionScript,
    DepthMode,
    PacingMode,
    STTMode,
    Settings,
    get_settings,
)
from worker.aligner import align_clip_words
from worker.audio_polish import polish_clip_audio
from worker.camera_smoother import solve_camera_shots
from worker.captions import transliterate_words_to_hinglish
from worker.compute_adapter import get_compute_profile
from worker.director import plan_clip_templates
from worker.hardware import HardwareProfile, detect_hardware_profile, log_hardware_profile_once
from worker.highlights import (
    HighlightCandidate,
    curate_highlights,
    generate_episode_pack,
    slice_winning_clips,
)
from worker.ingest import (
    LONG_VOD_THRESHOLD_SEC,
    MediaMetadata,
    MediaSourceAdapter,
    acquire_url_audio_first,
    ingest_media,
    probe_media,
    resolve_parallel_video_download,
    spawn_parallel_video_download,
    terminate_subprocess_safely,
)

_ORIG_INGEST_MEDIA = ingest_media
from worker.jumpcut import apply_jump_cuts, remap_time_through_keep_intervals
from worker.layout_router import assess_clip_headroom_portrait, route_shot_layouts
from worker.manifest import (
    AudioConfig,
    CaptionPreset,
    CaptionsConfig,
    ClipManifest,
    EngineMetadata,
    ThumbnailConfig,
    VideoDimensions,
)
from worker.renderer import bake_clip_from_clean_plate, render_clip_from_manifest
from worker.shots import detect_shots
from worker.spatial_layout import build_scene_layout_map, compute_smart_text_layout
from worker.tracker import track_shot_speakers
from worker.transcribe import TranscriptResult, transcribe_and_analyze_audio
from worker.unified_cv import run_unified_cv_pass

_ORIG_DETECT_SHOTS = detect_shots
_ORIG_TRACK_SPEAKERS = track_shot_speakers
_ORIG_ROUTE_LAYOUTS = route_shot_layouts

logger = logging.getLogger(__name__)

ProgressCallback = Callable[..., Any]


@dataclass
class ProcessedClipOutput:
    clip_id: str
    manifest: ClipManifest
    manifest_path: Path
    source_clip_path: Path
    rendered_path: Path
    uploaded_keys: dict[str, str] = field(default_factory=dict)


async def _emit(
    cb: ProgressCallback | None,
    stage: str,
    progress: int,
    message: str,
    cost_usd: float = 0.0,
) -> None:
    if cb is None:
        return
    try:
        res = cb(stage, progress, message, cost_usd)
    except TypeError:
        res = cb(stage, progress, message)
    if hasattr(res, "__await__"):
        await res


def _process_single_clip_sync(
    *,
    idx: int,
    total_clips: int,
    job_id: str,
    user_id: str,
    cand: HighlightCandidate,
    source_clip_path: Path,
    transcript: TranscriptResult,
    caption_preset: CaptionPreset,
    template_id: str,
    template_mode: str,
    preferred_template_ids: list[str],
    plan_tier: str,
    source_category: str,
    template_overrides: dict[str, Any] | None,
    brand_kit_id: str | None,
    depth_mode: DepthMode,
    include_nle_kit: bool,
    caption_script: CaptionScript,
    show_hook_banner: bool,
    watermark: bool,
    silence_ms: int,
    enable_audio_polish: bool,
    enable_dereverb: bool,
    enable_jumpcuts: bool,
    enable_dynamic_zooms: bool,
    enable_sfx: bool,
    music_bed: str,
    enable_broll: bool,
    bake_upfront: bool,
    settings: Settings,
    hw: HardwareProfile,
    vlm_transport: httpx.AsyncBaseTransport | None,
    llm_transport: httpx.AsyncBaseTransport | None,
    matting_backend: Any | None,
    cost_lock: threading.Lock,
    costs: list[float],
    thread_progress: Callable[[str, int, str], None],
) -> ProcessedClipOutput:
    """Execute pre-CV audio polish & jump-cuts, then overlapped Branch A/B DAG and Stage 7 for one clip."""
    clip_dir = source_clip_path.parent
    t_clip_start = time.perf_counter()

    # STRICT BARRIER: Audio Polish & Silero VAD Jump-Cuts MUST finish before DAG branches.
    working_words = list(cand.clip_words)
    working_beats = list(cand.depth_hero_beats)
    local_peaks = [
        float(p - cand.source_start)
        for p in transcript.peak_seconds
        if cand.source_start <= p <= cand.source_end
    ]

    if enable_audio_polish:
        try:
            polish_clip_audio(
                source_clip_path,
                source_clip_path,
                enable_audio_polish=enable_audio_polish,
                enable_dereverb=enable_dereverb,
                hw=hw,
            )
        except Exception as exc:
            logger.warning("Studio audio polish skipped for %s (%s)", cand.clip_id, exc)

    did_jumpcut = False
    if enable_jumpcuts or silence_ms > 0:
        try:
            _, working_words, keep_ivs = apply_jump_cuts(
                source_clip_path,
                source_clip_path,
                working_words,
                enable_jumpcuts=True,
                min_silence_cut_sec=max(0.25, silence_ms / 1000.0) if silence_ms > 0 else 0.45,
            )
            did_jumpcut = True
            if len(keep_ivs) > 1 or (
                len(keep_ivs) == 1 and keep_ivs[0][0] > 0.02
            ):
                local_peaks = [remap_time_through_keep_intervals(p, keep_ivs) for p in local_peaks]
                remapped_beats = []
                for b in working_beats:
                    ns = remap_time_through_keep_intervals(b.start_sec, keep_ivs)
                    ne = remap_time_through_keep_intervals(b.end_sec, keep_ivs)
                    if ne - ns >= 0.35:
                        remapped_beats.append(b.model_copy(update={"start_sec": ns, "end_sec": ne}))
                working_beats = remapped_beats
        except Exception as exc:
            logger.warning("Silero VAD jump-cuts skipped for %s (%s)", cand.clip_id, exc)

    clip_meta = probe_media(source_clip_path)
    t_after_barrier = time.perf_counter()

    base_pct = 50 + int((idx / max(1, total_clips)) * 45)
    thread_progress(
        "analyzing_layouts",
        base_pct,
        f"Analyzing layouts & speakers ({idx + 1}/{total_clips})",
    )

    use_unified_cv = (
        detect_shots is _ORIG_DETECT_SHOTS
        and track_shot_speakers is _ORIG_TRACK_SPEAKERS
        and route_shot_layouts is _ORIG_ROUTE_LAYOUTS
    )

    clip_local_costs: list[float] = []
    unified_cv = None
    if use_unified_cv:
        unified_cv = run_unified_cv_pass(
            source_clip_path,
            fps_sample_tracker=float(get_compute_profile(settings.compute_mode).face_detect_fps),
            num_vlm_keyframes=10,
            use_transnet_gpu=(hw.cuda_available and settings.compute_mode == "modal_cuda"),
            models_dir=settings.models_dir,
            hw=hw,
        )
        shots = unified_cv.shots
        sbd_engine = unified_cv.shot_engine
    else:
        # Stage 4: Fallback per-stage SBD when monkeypatched by tests
        shots, sbd_engine = detect_shots(
            clip_path=source_clip_path,
            fps=clip_meta.fps,
            duration=clip_meta.duration,
            models_dir=settings.models_dir,
        )

    # Overlapped Per-Clip DAG: Branch A (Alignment + Hinglish) || Branch B (Qwen VLM + Face/ASD Tracking)
    def _run_branch_a_audio_words():
        aligned, align_eng = align_clip_words(
            clip_path=source_clip_path,
            clip_words=working_words,
            language=transcript.language,
            use_wav2vec2=(hw.stt_device == "cuda"),
            device=hw.stt_device,
        )
        if caption_script == "hinglish":
            aligned = asyncio.run(
                transliterate_words_to_hinglish(
                    aligned,
                    settings=settings,
                    transport=llm_transport,
                    cost_accumulator=clip_local_costs,
                )
            )
        return aligned, align_eng

    async def _run_overlapped_branches():
        branch_a_task = asyncio.to_thread(_run_branch_a_audio_words)
        if unified_cv is not None:
            vlm_task = asyncio.create_task(
                route_shot_layouts(
                    clip_path=source_clip_path,
                    shots=shots,
                    settings=settings,
                    vlm_transport=vlm_transport,
                    cost_accumulator=clip_local_costs,
                    pre_sampled_keyframes=unified_cv.keyframes,
                    pre_sampled_heuristic_decisions=unified_cv.heuristic_decisions,
                )
            )
            (aligned, align_eng), (layout_decs, vlm_eng) = await asyncio.gather(
                branch_a_task,
                vlm_task,
            )
            return (
                aligned,
                align_eng,
                layout_decs,
                vlm_eng,
                unified_cv.tracks_by_shot,
                unified_cv.face_engine,
                unified_cv.asd_engine,
            )

        vlm_task = route_shot_layouts(
            clip_path=source_clip_path,
            shots=shots,
            settings=settings,
            vlm_transport=vlm_transport,
            cost_accumulator=clip_local_costs,
        )
        track_task = asyncio.to_thread(
            track_shot_speakers,
            clip_path=source_clip_path,
            shots=shots,
            fps=clip_meta.fps,
            models_dir=settings.models_dir,
            hw=hw,
        )
        (aligned, align_eng), (layout_decs, vlm_eng), (tracks_shot, fd_eng, asd_eng) = await asyncio.gather(
            branch_a_task,
            vlm_task,
            track_task,
        )
        return aligned, align_eng, layout_decs, vlm_eng, tracks_shot, fd_eng, asd_eng

    (
        aligned_words,
        align_engine,
        layout_decisions,
        vlm_engine,
        tracks_by_shot,
        fd_engine,
        asd_engine,
    ) = asyncio.run(_run_overlapped_branches())

    # Guard against trailing non-face outro promo slates (e.g., tour posters / end cards after final spoken word)
    if len(shots) >= 2:
        last_shot = shots[-1]
        last_dec = layout_decisions.get(last_shot.shot_id)
        last_tracks = tracks_by_shot.get(last_shot.shot_id) or []
        last_word_end = max((w.end for w in aligned_words), default=0.0)
        if (
            last_dec is not None
            and last_dec.layout in ("WIDE_BLUR", "SCREENCAST")
            and not last_tracks
            and (last_shot.end - last_shot.start) <= 8.5
            and last_shot.start >= max(3.0, last_word_end - 0.15)
        ):
            trim_end = round(last_shot.start, 3)
            trimmed_tmp = source_clip_path.with_name(f"._trim_{source_clip_path.name}")
            trim_proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(source_clip_path),
                    "-t",
                    f"{trim_end:.3f}",
                    "-c",
                    "copy",
                    str(trimmed_tmp),
                ],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if trim_proc.returncode == 0 and trimmed_tmp.exists() and trimmed_tmp.stat().st_size > 0:
                trimmed_tmp.replace(source_clip_path)
                shots = shots[:-1]
                layout_decisions.pop(last_shot.shot_id, None)
                tracks_by_shot.pop(last_shot.shot_id, None)
                aligned_words = [w for w in aligned_words if w.start < trim_end]
                for w in aligned_words:
                    if w.end > trim_end:
                        w.end = trim_end
                working_beats = [b for b in working_beats if b.start_sec < trim_end - 0.2]
                local_peaks = [p for p in local_peaks if p < trim_end]
                clip_meta = probe_media(source_clip_path)
                logger.info(
                    "Trimmed trailing non-face outro slate shot %s at %.2fs for %s",
                    last_shot.shot_id,
                    trim_end,
                    cand.clip_id,
                )
            else:
                trimmed_tmp.unlink(missing_ok=True)

    has_headroom_portrait = assess_clip_headroom_portrait(
        layout_decisions=layout_decisions,
        tracks_by_shot=tracks_by_shot,
        src_h=clip_meta.height,
    )
    t_after_dag = time.perf_counter()

    if clip_local_costs:
        with cost_lock:
            costs.extend(clip_local_costs)

    # Stage 6c: 5-Rule Camera Smoothing
    int_peaks = [int(round(p)) for p in local_peaks]
    shot_specs = solve_camera_shots(
        shots=shots,
        layout_decisions=layout_decisions,
        tracks_by_shot=tracks_by_shot,
        src_w=clip_meta.width,
        src_h=clip_meta.height,
        fps=clip_meta.fps,
        peak_seconds=int_peaks,
    )

    thread_progress(
        "rendering",
        min(96, base_pct + int(22 / max(1, total_clips))),
        f"Masking & Rendering clip {idx + 1}/{total_clips} ({cand.clip_id})",
    )

    ov_dict = dict(template_overrides or {})
    d_render_mode = str(ov_dict.get("depth_render_mode") or "hero_only")
    if d_render_mode not in ("hero_only", "full_behind", "front_only"):
        d_render_mode = "hero_only"

    manifest = ClipManifest(
        schema_version="1.0",
        clip_id=cand.clip_id,
        job_id=job_id,
        language=transcript.language,
        virality_score=cand.virality_score,
        yt_shorts_score=cand.yt_shorts_score,
        ig_reels_score=cand.ig_reels_score,
        best_platform=cand.best_platform,
        virality_reason=cand.virality_reason,
        virality_axes=cand.virality_axes,
        arc_type=cand.arc_type,
        setup_summary=cand.setup_summary,
        payoff_summary=cand.payoff_summary,
        boundary_adjustments=cand.boundary_adjustments,
        hook_title=cand.hook_title,
        hook_title_enabled=False,
        on_screen_hook=cand.on_screen_hook,
        show_hook_banner=show_hook_banner,
        has_headroom_portrait=has_headroom_portrait,
        depth_mode=depth_mode,
        depth_render_mode=d_render_mode,  # type: ignore[arg-type]
        brand_kit_id=brand_kit_id,
        depth_hero_beats=working_beats,
        watermark=watermark,
        social_caption=cand.social_caption,
        one_line_caption=cand.one_line_caption,
        yt_shorts_title=cand.yt_shorts_title,
        ig_hashtags=cand.ig_hashtags,
        yt_hashtags=cand.yt_hashtags,
        scraped_tags_used=cand.scraped_tags_used,
        credit_line=cand.credit_line,
        thumbnail=ThumbnailConfig(
            active_candidate_index=1,
            show_text_overlay=True,
            thumbnail_text=cand.thumbnail_text,
        ),
        source_video=VideoDimensions(
            width=clip_meta.width,
            height=clip_meta.height,
            fps=clip_meta.fps,
        ),
        output_video=VideoDimensions(width=1080, height=1920, fps=30.0),
        segments=cand.segments,
        shots=shot_specs,
        captions=CaptionsConfig(
            preset=caption_preset,
            template_id=template_id,
            template_mode=template_mode,  # type: ignore[arg-type]
            preferred_template_ids=list(preferred_template_ids),
            template_overrides=dict(template_overrides or {}),
            script=caption_script,
            enabled=True,
            confidence_available=bool(getattr(transcript, "confidence_available", False)),
            words=aligned_words,
        ),
        audio=AudioConfig(
            target_lufs=-14.0,
            silence_trim_ms=0 if did_jumpcut else silence_ms,
            enable_audio_polish=enable_audio_polish,
            enable_dereverb=enable_dereverb,
            enable_jumpcuts=did_jumpcut,
        ),
        metadata=EngineMetadata(
            shot_detector=sbd_engine,
            layout_router=vlm_engine,
            face_detector=fd_engine,
            active_speaker_detector=asd_engine,
            aligner=align_engine,
        ),
    )

    if template_mode in ("auto", "auto_preferred"):
        from worker.manifest import DepthHeroBeat
        from worker.templates import get_allowed_template_pool

        allowed_pool = get_allowed_template_pool(
            template_mode=template_mode,
            template_id=template_id,
            preferred_template_ids=preferred_template_ids,
            plan_tier=plan_tier,
        )
        primary_layout = (
            layout_decisions[shots[0].shot_id].layout
            if shots and shots[0].shot_id in layout_decisions
            else "TRACK"
        )
        shot_cuts = [round(s.start, 3) for s in shots[1:]]
        dir_costs: list[float] = []
        plan = asyncio.run(
            plan_clip_templates(
                transcript_words=aligned_words,
                clip_metadata={
                    "language": transcript.language,
                    "caption_script": caption_script,
                    "arc_type": cand.arc_type,
                    "source_category": source_category,
                    "setup_summary": cand.setup_summary,
                    "payoff_summary": cand.payoff_summary,
                    "on_screen_hook": cand.on_screen_hook or cand.hook_title,
                    "virality_reason": cand.virality_reason,
                    "duration_sec": float(clip_meta.duration or cand.duration_sec),
                },
                shot_cuts=shot_cuts,
                has_headroom_portrait=has_headroom_portrait,
                layout_type=primary_layout,
                allowed_template_ids=allowed_pool,
                mode=template_mode,
                settings=settings,
                llm_transport=llm_transport,
                cost_accumulator=dir_costs,
                depth_mode=depth_mode,
            )
        )
        if dir_costs:
            with cost_lock:
                costs.extend(dir_costs)
        manifest.captions.template_plan = plan
        manifest.captions.template_id = plan.body_template_id
        if plan.depth_beats:
            manifest.depth_hero_beats = [
                DepthHeroBeat(
                    text=b.text,
                    start_sec=b.start_sec,
                    end_sec=b.end_sec,
                    emphasis=b.emphasis,
                    template_id=b.template_id,
                    variant=b.variant,
                )
                for b in plan.depth_beats
            ]
        else:
            manifest.depth_hero_beats = []
            if template_mode == "auto" and (plan_tier or "free").strip().lower() == "free":
                manifest.depth_fallback_reason = "free_tier_pool"
            elif not has_headroom_portrait or primary_layout == "SPLIT":
                manifest.depth_fallback_reason = "non_portrait_layout"

    e100_lo = max(0, int(round(cand.source_start * 10)))
    e100_hi = min(len(transcript.energy_100ms), int(round(cand.source_end * 10)) + 1)
    clip_energy_100ms = transcript.energy_100ms[e100_lo:e100_hi] if transcript.energy_100ms else []

    # Stage 6d: Spatial Person Mapping (1-person & 2-frame split) + AI Smart Text Placement
    manifest.scene_layout_map = build_scene_layout_map(
        shots=shot_specs,
        tracks_by_shot=tracks_by_shot,
        src_w=clip_meta.width,
        src_h=clip_meta.height,
        out_w=manifest.output_video.width,
        out_h=manifest.output_video.height,
    )
    manifest.text_layout = compute_smart_text_layout(
        manifest=manifest,
        scene_layout_map=manifest.scene_layout_map,
    )
    actual_clip_dur = max(0.2, float(clip_meta.duration or cand.duration_sec or 0.0))
    if manifest.text_layout.emoji_overlays:
        manifest.text_layout.emoji_overlays = [
            em.model_copy(update={"end_sec": min(float(em.end_sec), round(actual_clip_dur, 3))})
            for em in manifest.text_layout.emoji_overlays
            if em.start_sec < actual_clip_dur - 0.05
            and min(float(em.end_sec), round(actual_clip_dur, 3)) > em.start_sec + 0.05
        ]
    from worker.manifest import PolishFxConfig

    manifest.text_layout.fx = PolishFxConfig(
        enable_dynamic_zooms=bool(enable_dynamic_zooms),
        enable_sfx=bool(enable_sfx),
        music_bed=(music_bed if music_bed in ("none", "auto", "lofi_podcast", "tech_minimal", "cinematic_tension") else "none"),  # type: ignore[arg-type]
        enable_broll=bool(enable_broll),
    )
    if enable_broll:
        try:
            from worker.broll import plan_and_fetch_broll

            broll_costs: list[float] = []
            broll_beats = asyncio.run(
                plan_and_fetch_broll(
                    transcript_segments=aligned_words,
                    depth_beats=manifest.depth_hero_beats,
                    clip_duration_sec=float(clip_meta.duration or cand.duration_sec),
                    clip_dir=clip_dir,
                    enable_broll=True,
                    user_id=user_id,
                    job_id=job_id,
                    clip_id=cand.clip_id,
                    settings=settings,
                    llm_transport=llm_transport,
                    vlm_transport=vlm_transport,
                    cost_accumulator=broll_costs,
                )
            )
            if broll_costs:
                with cost_lock:
                    costs.extend(broll_costs)
            manifest.text_layout.broll_beats = broll_beats
        except Exception as broll_exc:
            logger.warning("B-roll discovery skipped for %s (%s)", cand.clip_id, broll_exc)
            manifest.text_layout.broll_beats = []

    manifest_path = manifest.save(clip_dir / "manifest.json")
    t_after_layout = time.perf_counter()
    uploaded_keys: dict[str, str] = {}
    rendered_mp4_target = clip_dir / "rendered.mp4"
    try:
        extra_render_kwargs = {"matting_backend": matting_backend} if matting_backend is not None else {}
        if not bake_upfront:
            extra_render_kwargs["bake_upfront"] = False
        render_clip_from_manifest(
            manifest=manifest,
            source_clip_path=source_clip_path,
            output_mp4_path=rendered_mp4_target,
            settings=settings,
            generate_thumbnails=True,
            tracks_by_shot=tracks_by_shot,
            energy_100ms=clip_energy_100ms,
            watermark=watermark,
            ffmpeg_threads=hw.ffmpeg_threads_per_worker,
            **extra_render_kwargs,
        )
        manifest.save(manifest_path)

        from backend.storage.manager import get_storage_backend

        storage = get_storage_backend(settings)
        d_proxy = clip_dir / "stacked_depth_proxy.mp4"
        clean_plate = clip_dir / "clean_reframed.mp4"
        d_matte = clip_dir / "depth_matte.mp4"

        if include_nle_kit and bake_upfront:
            try:
                import re as _re

                from worker.nle_export import generate_nle_kit_for_clip

                slug = _re.sub(r"[^a-zA-Z0-9]+", "_", (manifest.hook_title or cand.clip_id).lower()).strip("_")[:48] or cand.clip_id
                nle_art = generate_nle_kit_for_clip(
                    manifest=manifest,
                    source_clip_path=source_clip_path,
                    clip_dir=clip_dir,
                    slug=slug,
                    settings=settings,
                    matting_backend=matting_backend,
                    hw=hw,
                )
                uid_eff = user_id or "default"
                uploaded_keys["nle_clean_object_key"] = storage.upload_clip_file(
                    uid_eff, job_id, cand.clip_id, nle_art.clean_mp4.name, nle_art.clean_mp4, "video/mp4"
                )
                uploaded_keys["nle_matte_object_key"] = storage.upload_clip_file(
                    uid_eff, job_id, cand.clip_id, nle_art.luma_matte_mp4.name, nle_art.luma_matte_mp4, "video/mp4"
                )
                uploaded_keys["nle_srt_object_key"] = storage.upload_clip_file(
                    uid_eff, job_id, cand.clip_id, nle_art.captions_srt.name, nle_art.captions_srt, "text/plain"
                )
                uploaded_keys["nle_ass_object_key"] = storage.upload_clip_file(
                    uid_eff, job_id, cand.clip_id, nle_art.captions_ass.name, nle_art.captions_ass, "text/plain"
                )
                uploaded_keys["nle_depth_ass_object_key"] = storage.upload_clip_file(
                    uid_eff, job_id, cand.clip_id, nle_art.depth_hero_ass.name, nle_art.depth_hero_ass, "text/plain"
                )
                if nle_art.otio_path and nle_art.otio_path.exists():
                    uploaded_keys["otio_object_key"] = storage.upload_clip_file(
                        uid_eff, job_id, cand.clip_id, nle_art.otio_path.name, nle_art.otio_path, "application/json"
                    )
                if nle_art.premiere_xml_path and nle_art.premiere_xml_path.exists():
                    uploaded_keys["premiere_xml_object_key"] = storage.upload_clip_file(
                        uid_eff, job_id, cand.clip_id, nle_art.premiere_xml_path.name, nle_art.premiere_xml_path, "application/xml"
                    )
                if nle_art.fcpxml_path and nle_art.fcpxml_path.exists():
                    uploaded_keys["fcpxml_object_key"] = storage.upload_clip_file(
                        uid_eff, job_id, cand.clip_id, nle_art.fcpxml_path.name, nle_art.fcpxml_path, "application/xml"
                    )
                uploaded_keys["nle_unlocked"] = "1"
            except Exception as exc:
                logger.warning("Batch NLE generation failed for %s (%s)", cand.clip_id, exc)

        if storage.backend_name == "r2":
            t_text = clip_dir / "thumbnail_text.jpg"
            t_clean = clip_dir / "thumbnail_clean.jpg"
            asset_keys = storage.upload_clip_assets(
                user_id or "default",
                job_id,
                cand.clip_id,
                rendered_mp4_target,
                t_text if t_text.exists() else None,
                t_clean if t_clean.exists() else None,
                depth_proxy=d_proxy if d_proxy.exists() else None,
                clean_video=clean_plate if clean_plate.exists() else None,
                depth_matte=d_matte if d_matte.exists() else None,
            )
            uploaded_keys.update(asset_keys)
        else:
            if d_proxy.exists():
                uploaded_keys["depth_proxy_object_key"] = str(d_proxy)
            if clean_plate.exists():
                uploaded_keys["clean_object_key"] = str(clean_plate)
            if d_matte.exists():
                uploaded_keys["depth_matte_object_key"] = str(d_matte)
    finally:
        # Immediate per-clip RAM & temp cleanup so 8-clip YouTube jobs never accumulate gigabytes
        for tmp_name in (
            "matte_temp.mp4",
            "reframed_clip.mp4",
            "reframed_filter.txt",
            "depth_hero.ass",
            "foreground_captions.ass",
        ):
            try:
                (clip_dir / tmp_name).unlink(missing_ok=True)
            except OSError:
                pass
        gc.collect()
        if hw.cuda_available:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    t_clip_end = time.perf_counter()
    logger.info(
        "Clip %s DAG timings: barrier=%.2fs overlapped_dag=%.2fs director_layout=%.2fs stage7=%.2fs total=%.2fs bake_upfront=%s",
        cand.clip_id,
        t_after_barrier - t_clip_start,
        t_after_dag - t_after_barrier,
        t_after_layout - t_after_dag,
        t_clip_end - t_after_layout,
        t_clip_end - t_clip_start,
        bake_upfront,
    )

    return ProcessedClipOutput(
        clip_id=cand.clip_id,
        manifest=manifest,
        manifest_path=manifest_path,
        source_clip_path=source_clip_path,
        rendered_path=rendered_mp4_target,
        uploaded_keys=uploaded_keys,
    )


async def run_full_pipeline(
    job_id: str,
    source_type: str,
    source_value: str,
    target_clips: int = 5,
    max_duration_sec: float = HARD_MAX_CLIP_DURATION_SEC,
    pacing_mode: PacingMode = "auto_complete",
    stt_mode: STTMode = "auto_cheap",
    caption_preset: CaptionPreset = "hormozi_yellow",
    template_id: str | None = None,
    template_mode: str | None = None,
    preferred_template_ids: list[str] | None = None,
    plan_tier: str = "free",
    template_overrides: dict[str, Any] | None = None,
    brand_kit_id: str | None = None,
    depth_mode: DepthMode | None = None,
    include_nle_kit: bool = False,
    caption_script: CaptionScript = "original",
    show_hook_banner: bool = True,
    watermark: bool = False,
    enable_hook_reordering: bool = False,
    enable_silence_trimming: bool = False,
    enable_audio_polish: bool = True,
    enable_dereverb: bool = False,
    enable_jumpcuts: bool = False,
    enable_dynamic_zooms: bool = True,
    enable_sfx: bool = True,
    music_bed: str = "none",
    enable_broll: bool = False,
    custom_prompt: str | None = None,
    generate_episode_pack_flag: bool = False,
    bake_upfront: bool | None = None,
    settings: Settings | None = None,
    progress_cb: ProgressCallback | None = None,
    media_adapter: MediaSourceAdapter | None = None,
    stt_transport: httpx.AsyncBaseTransport | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    vlm_transport: httpx.AsyncBaseTransport | None = None,
    matting_backend: Any | None = None,
    user_id: str = "",
) -> tuple[MediaMetadata, TranscriptResult, list[ProcessedClipOutput], float]:
    """Execute Stages 1-3 sequentially and fan out Stages 4-7 across bounded clip workers."""
    settings = settings or get_settings()
    settings.ensure_dirs()
    hw = log_hardware_profile_once(settings)
    effective_max_dur = min(SAFE_RENDER_CEILING_SEC, max(10.0, float(max_duration_sec)))
    eff_bake_upfront = True if bake_upfront is None else bool(bake_upfront)
    job_dir = settings.jobs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    costs: list[float] = []
    cost_lock = threading.Lock()
    t_pipe_start = time.perf_counter()

    def _total_cost() -> float:
        with cost_lock:
            return round(sum(costs), 6)

    # Stage 1..3a: Audio-First Ingest + Parallel Video Download for URLs (unless long >90m VOD or mocked)
    use_audio_first = (
        source_type == "url"
        and media_adapter is None
        and ingest_media is _ORIG_INGEST_MEDIA
    )
    ep_pack_task: asyncio.Task[dict[str, Any] | None] | None = None

    if use_audio_first:
        await _emit(progress_cb, "ingesting", 10, "Downloading lightweight audio & metadata", 0.0)
        try:
            _audio_src, audio_mp3, src_meta_dict, raw_heatmap, est_dur = await asyncio.to_thread(
                acquire_url_audio_first,
                source_value,
                job_dir,
                settings.ytdlp_concurrent_fragments,
            )
        except Exception:
            use_audio_first = False

    if use_audio_first and est_dur > LONG_VOD_THRESHOLD_SEC:
        logger.info("Long VOD (>90m) detected (%.1fs); using peak pre-slicing ingest", est_dur)
        use_audio_first = False

    if use_audio_first:
        video_proc = spawn_parallel_video_download(
            source_value,
            job_dir / "source",
            concurrent_fragments=settings.ytdlp_concurrent_fragments,
            proxy_url=settings.ytdlp_proxy_url,
            cookies_path=settings.ytdlp_cookies_path,
        )
        try:
            await _emit(progress_cb, "transcribing", 25, "Transcribing audio while video downloads (-N 8)", _total_cost())
            transcript = await transcribe_and_analyze_audio(
                audio_mp3=audio_mp3,
                job_dir=job_dir,
                settings=settings,
                stt_mode=stt_mode,
                stt_transport=stt_transport,
            )
            if transcript.cost_usd > 0:
                with cost_lock:
                    costs.append(transcript.cost_usd)

            ep_costs: list[float] = []
            if (max(est_dur, transcript.duration) >= 120.0 or generate_episode_pack_flag) and transcript.words:
                ep_pack_task = asyncio.create_task(
                    generate_episode_pack(
                        transcript=transcript,
                        total_duration=max(est_dur, transcript.duration),
                        source_title=src_meta_dict.get("source_title", ""),
                        source_channel_name=src_meta_dict.get("source_channel_name", ""),
                        custom_prompt=custom_prompt,
                        settings=settings,
                        llm_transport=llm_transport,
                        cost_accumulator=ep_costs,
                    )
                )

            await _emit(progress_cb, "finding_hooks", 42, "Curating highlights & downloading 1080p stream", _total_cost())
            from worker.ingest import extract_heatmap_peaks

            heatmap_peaks = extract_heatmap_peaks(raw_heatmap)
            candidates = await curate_highlights(
                transcript=transcript,
                total_duration=max(est_dur, transcript.duration),
                target_clips=target_clips,
                settings=settings,
                llm_transport=llm_transport,
                vlm_transport=vlm_transport,
                pacing_mode=pacing_mode,
                enable_hook_reordering=enable_hook_reordering,
                heatmap_peaks=heatmap_peaks,
                source_video=None,
                cost_accumulator=costs,
                max_duration_sec=effective_max_dur,
                caption_script=caption_script,
                source_channel_name=src_meta_dict.get("source_channel_name", ""),
                source_category=src_meta_dict.get("source_category", ""),
                scraped_description_hashtags=src_meta_dict.get("scraped_description_hashtags") or [],
                scraped_video_tags=src_meta_dict.get("scraped_video_tags") or [],
                source_slice_offset_sec=0.0,
                custom_prompt=custom_prompt,
            )
            video_path = await asyncio.to_thread(resolve_parallel_video_download, video_proc, job_dir / "source")
            meta = await asyncio.to_thread(probe_media, video_path, heatmap_peaks, src_meta_dict)
        except BaseException:
            if ep_pack_task is not None and not ep_pack_task.done():
                ep_pack_task.cancel()
            terminate_subprocess_safely(video_proc)
            raise
    else:
        # Stage 1: Sequential Ingestion (local upload / R2 / >90m VOD / custom adapter)
        await _emit(progress_cb, "ingesting", 10, "Downloading media & extracting 16 kHz mono MP3", 0.0)
        video_path, meta, audio_mp3 = await asyncio.to_thread(
            ingest_media,
            source_type=source_type,
            source_value=source_value,
            job_dir=job_dir,
            adapter=media_adapter,
        )

        # Stage 2: Audio STT (batched CUDA faster-whisper or chunked OpenRouter) + RMS curves
        await _emit(progress_cb, "transcribing", 25, "Transcribing audio chunks & acoustic curves", _total_cost())
        transcript = await transcribe_and_analyze_audio(
            audio_mp3=audio_mp3,
            job_dir=job_dir,
            settings=settings,
            stt_mode=stt_mode,
            stt_transport=stt_transport,
        )
        if transcript.cost_usd > 0:
            with cost_lock:
                costs.append(transcript.cost_usd)

        ep_costs = []
        if (meta.duration >= 120.0 or generate_episode_pack_flag) and transcript.words:
            ep_pack_task = asyncio.create_task(
                generate_episode_pack(
                    transcript=transcript,
                    total_duration=meta.duration,
                    source_title=meta.source_title,
                    source_channel_name=meta.source_channel_name,
                    custom_prompt=custom_prompt,
                    settings=settings,
                    llm_transport=llm_transport,
                    cost_accumulator=ep_costs,
                )
            )

        # Stage 3: Story/Scene-Complete Highlight Curation & ±5s Scene-Snapped Clip-First Slicing
        await _emit(progress_cb, "finding_hooks", 42, "Curating highlights & story arcs", _total_cost())
        candidates = await curate_highlights(
            transcript=transcript,
            total_duration=meta.duration,
            target_clips=target_clips,
            settings=settings,
            llm_transport=llm_transport,
            vlm_transport=vlm_transport,
            pacing_mode=pacing_mode,
            enable_hook_reordering=enable_hook_reordering,
            heatmap_peaks=meta.heatmap_peaks,
            source_video=video_path,
            cost_accumulator=costs,
            max_duration_sec=effective_max_dur,
            caption_script=caption_script,
            source_channel_name=meta.source_channel_name,
            source_category=meta.source_category,
            scraped_description_hashtags=meta.scraped_description_hashtags,
            scraped_video_tags=meta.scraped_video_tags,
            source_slice_offset_sec=meta.source_slice_offset_sec,
            custom_prompt=custom_prompt,
        )

    t_after_stages1_3 = time.perf_counter()
    sliced = await asyncio.to_thread(
        slice_winning_clips,
        source_video=video_path,
        candidates=candidates,
        transcript=transcript,
        job_dir=job_dir,
        has_audio=meta.has_audio,
        models_dir=settings.models_dir,
        total_duration=meta.duration,
        max_duration_sec=effective_max_dur,
        source_slice_offset_sec=meta.source_slice_offset_sec,
    )

    if not sliced:
        if ep_pack_task is not None and not ep_pack_task.done():
            ep_pack_task.cancel()
        await _emit(progress_cb, "completed", 100, "No usable clips produced", _total_cost())
        return meta, transcript, [], _total_cost()

    # Stages 4-7 bounded parallel fan-out (workers=1 locally, workers=3-6 on NVIDIA GPU)
    total_clips = len(sliced)
    silence_ms = 400 if enable_silence_trimming else 0
    main_loop = asyncio.get_running_loop()

    def _threadsafe_progress(stage: str, progress: int, message: str) -> None:
        if progress_cb is None:
            return
        try:
            fut = asyncio.run_coroutine_threadsafe(
                _emit(progress_cb, stage, progress, message, _total_cost()),
                main_loop,
            )
            fut.result(timeout=15.0)
        except Exception as exc:
            logger.debug("Progress dispatch skipped (%s)", exc)

    from worker.templates import normalize_template_selection

    eff_mode, effective_template_id, eff_preferred = normalize_template_selection(
        template_mode=template_mode,
        template_id=template_id,
        preferred_template_ids=preferred_template_ids,
        caption_preset=caption_preset,
    )
    worker_count = min(max(1, hw.clip_render_workers), total_clips)

    def _execute_clip_fanout() -> list[ProcessedClipOutput]:
        indexed_outputs: dict[int, ProcessedClipOutput] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as pool:
            fut_to_idx = {
                pool.submit(
                    _process_single_clip_sync,
                    idx=idx,
                    total_clips=total_clips,
                    job_id=job_id,
                    user_id=user_id,
                    cand=cand,
                    source_clip_path=source_clip_path,
                    transcript=transcript,
                    caption_preset=caption_preset,
                    template_id=effective_template_id,
                    template_mode=eff_mode,
                    preferred_template_ids=eff_preferred,
                    plan_tier=plan_tier,
                    source_category=meta.source_category or "",
                    template_overrides=template_overrides,
                    brand_kit_id=brand_kit_id,
                    depth_mode=depth_mode or settings.depth_mode,
                    include_nle_kit=include_nle_kit,
                    caption_script=caption_script,
                    show_hook_banner=show_hook_banner,
                    watermark=watermark,
                    silence_ms=silence_ms,
                    enable_audio_polish=enable_audio_polish,
                    enable_dereverb=enable_dereverb,
                    enable_jumpcuts=enable_jumpcuts,
                    enable_dynamic_zooms=enable_dynamic_zooms,
                    enable_sfx=enable_sfx,
                    music_bed=music_bed,
                    enable_broll=enable_broll,
                    bake_upfront=eff_bake_upfront,
                    settings=settings,
                    hw=hw,
                    vlm_transport=vlm_transport,
                    llm_transport=llm_transport,
                    matting_backend=matting_backend,
                    cost_lock=cost_lock,
                    costs=costs,
                    thread_progress=_threadsafe_progress,
                ): idx
                for idx, (cand, source_clip_path) in enumerate(sliced)
            }
            for fut in concurrent.futures.as_completed(fut_to_idx):
                c_idx = fut_to_idx[fut]
                clip_id = sliced[c_idx][0].clip_id
                try:
                    indexed_outputs[c_idx] = fut.result()
                except Exception as exc:
                    logger.exception(
                        "Clip %s failed inside parallel fan-out (%s); isolating and continuing sibling clips",
                        clip_id,
                        exc,
                    )
        return [indexed_outputs[i] for i in sorted(indexed_outputs.keys())]

    results = await asyncio.to_thread(_execute_clip_fanout)
    if ep_pack_task is not None:
        try:
            transcript.episode_pack = await ep_pack_task
            if ep_costs:
                with cost_lock:
                    costs.extend(ep_costs)
        except Exception as ep_exc:
            logger.warning("Async episode pack skipped (%s)", ep_exc)
    logger.info(
        "Job %s pipeline timing: stages1_3=%.2fs fanout_and_render=%.2fs total=%.2fs clips=%d bake_upfront=%s",
        job_id,
        t_after_stages1_3 - t_pipe_start,
        time.perf_counter() - t_after_stages1_3,
        time.perf_counter() - t_pipe_start,
        len(results),
        eff_bake_upfront,
    )
    await _emit(progress_cb, "packaging", 98, f"Packaging {len(results)} clips & deliverables", _total_cost())
    await _emit(progress_cb, "completed", 100, f"Generated {len(results)} vertical clips", _total_cost())
    return meta, transcript, results, _total_cost()


def rerender_clip(
    job_id: str,
    clip_id: str,
    updated_manifest: ClipManifest,
    settings: Settings | None = None,
) -> Path:
    """Selective re-render directly from updated manifest.json without re-running AI stages."""
    settings = settings or get_settings()
    clip_dir = settings.jobs_dir / job_id / "clips" / clip_id
    source_clip = clip_dir / "source_clip.mp4"
    if not source_clip.exists():
        raise FileNotFoundError(f"Source clip missing for {job_id}/{clip_id}: {source_clip}")

    manifest_path = clip_dir / "manifest.json"
    rendered_path = clip_dir / "rendered.mp4"
    has_existing_thumbs = (clip_dir / "thumb_candidate_1.jpg").exists()
    updated_manifest.save(manifest_path)
    render_clip_from_manifest(
        manifest=updated_manifest,
        source_clip_path=source_clip,
        output_mp4_path=rendered_path,
        settings=settings,
        generate_thumbnails=not has_existing_thumbs,
    )
    updated_manifest.save(manifest_path)
    return rendered_path


def bake_clip(
    job_id: str,
    clip_id: str,
    updated_manifest: ClipManifest,
    settings: Settings | None = None,
) -> tuple[Path, bool, list[list[float]]]:
    """Deferred HD Bake using retained clean_reframed.mp4 and cached depth_matte.mp4 when covered."""
    settings = settings or get_settings()
    clip_dir = settings.jobs_dir / job_id / "clips" / clip_id
    manifest_path = clip_dir / "manifest.json"
    updated_manifest.save(manifest_path)
    rendered_path, used_fast, rematted = bake_clip_from_clean_plate(
        manifest=updated_manifest,
        clip_dir=clip_dir,
        settings=settings,
    )
    updated_manifest.save(manifest_path)
    return rendered_path, used_fast, rematted
