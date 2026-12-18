"""End-to-end Clip-First 7-stage pipeline orchestrator with bounded GPU parallel clip fan-out."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import httpx

from backend.config import (
    HARD_MAX_CLIP_DURATION_SEC,
    SAFE_RENDER_CEILING_SEC,
    CaptionScript,
    PacingMode,
    STTMode,
    Settings,
    get_settings,
)
from worker.aligner import align_clip_words
from worker.camera_smoother import solve_camera_shots
from worker.captions import transliterate_words_to_hinglish
from worker.hardware import HardwareProfile, detect_hardware_profile, log_hardware_profile_once
from worker.highlights import HighlightCandidate, curate_highlights, slice_winning_clips
from worker.ingest import MediaMetadata, MediaSourceAdapter, ingest_media, probe_media
from worker.layout_router import route_shot_layouts
from worker.manifest import (
    AudioConfig,
    CaptionPreset,
    CaptionsConfig,
    ClipManifest,
    EngineMetadata,
    ThumbnailConfig,
    VideoDimensions,
)
from worker.renderer import render_clip_from_manifest
from worker.shots import detect_shots
from worker.tracker import track_shot_speakers
from worker.transcribe import TranscriptResult, transcribe_and_analyze_audio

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
    caption_script: CaptionScript,
    show_hook_banner: bool,
    watermark: bool,
    silence_ms: int,
    settings: Settings,
    hw: HardwareProfile,
    vlm_transport: httpx.AsyncBaseTransport | None,
    llm_transport: httpx.AsyncBaseTransport | None,
    cost_lock: threading.Lock,
    costs: list[float],
    thread_progress: Callable[[str, int, str], None],
) -> ProcessedClipOutput:
    """Execute Stages 4-7 (+ parallel R2 asset upload if enabled) for one clip inside its own worker thread."""
    clip_dir = source_clip_path.parent
    clip_meta = probe_media(source_clip_path)

    base_pct = 50 + int((idx / max(1, total_clips)) * 45)
    thread_progress(
        "analyzing_layouts",
        base_pct,
        f"Analyzing layouts & speakers ({idx + 1}/{total_clips})",
    )

    # Stage 4: Shot Boundary Detection on source_clip.mp4
    shots, sbd_engine = detect_shots(
        clip_path=source_clip_path,
        fps=clip_meta.fps,
        duration=clip_meta.duration,
        models_dir=settings.models_dir,
    )

    clip_local_costs: list[float] = []

    # Stage 5: Shot-by-Shot Qwen VLM Layout Routing (thread-local asyncio loop)
    layout_decisions, vlm_engine = asyncio.run(
        route_shot_layouts(
            clip_path=source_clip_path,
            shots=shots,
            settings=settings,
            vlm_transport=vlm_transport,
            cost_accumulator=clip_local_costs,
        )
    )

    # Stage 6a: Active Speaker Face Tracking (batched CUDA if hw.vision_batch_size > 1)
    tracks_by_shot, fd_engine, asd_engine = track_shot_speakers(
        clip_path=source_clip_path,
        shots=shots,
        fps=clip_meta.fps,
        models_dir=settings.models_dir,
        hw=hw,
    )

    # Stage 6b: Language-Aware Per-Clip Alignment + Optional Hinglish Transliteration
    aligned_words, align_engine = align_clip_words(
        clip_path=source_clip_path,
        clip_words=cand.clip_words,
        language=transcript.language,
    )
    if caption_script == "hinglish":
        aligned_words = asyncio.run(
            transliterate_words_to_hinglish(
                aligned_words,
                settings=settings,
                transport=llm_transport,
                cost_accumulator=clip_local_costs,
            )
        )

    if clip_local_costs:
        with cost_lock:
            costs.extend(clip_local_costs)

    # Stage 6c: 5-Rule Camera Smoothing
    local_peaks = [
        int(round(p - cand.source_start))
        for p in transcript.peak_seconds
        if cand.source_start <= p <= cand.source_end
    ]
    shot_specs = solve_camera_shots(
        shots=shots,
        layout_decisions=layout_decisions,
        tracks_by_shot=tracks_by_shot,
        src_w=clip_meta.width,
        src_h=clip_meta.height,
        fps=clip_meta.fps,
        peak_seconds=local_peaks,
    )

    thread_progress(
        "rendering",
        min(96, base_pct + int(22 / max(1, total_clips))),
        f"Rendering clip {idx + 1}/{total_clips} ({cand.clip_id})",
    )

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
            script=caption_script,
            enabled=True,
            words=aligned_words,
        ),
        audio=AudioConfig(target_lufs=-14.0, silence_trim_ms=silence_ms),
        metadata=EngineMetadata(
            shot_detector=sbd_engine,
            layout_router=vlm_engine,
            face_detector=fd_engine,
            active_speaker_detector=asd_engine,
            aligner=align_engine,
        ),
    )

    e100_lo = max(0, int(round(cand.source_start * 10)))
    e100_hi = min(len(transcript.energy_100ms), int(round(cand.source_end * 10)) + 1)
    clip_energy_100ms = transcript.energy_100ms[e100_lo:e100_hi] if transcript.energy_100ms else []

    manifest_path = manifest.save(clip_dir / "manifest.json")
    rendered_path = render_clip_from_manifest(
        manifest=manifest,
        source_clip_path=source_clip_path,
        output_mp4_path=clip_dir / "rendered.mp4",
        settings=settings,
        generate_thumbnails=True,
        tracks_by_shot=tracks_by_shot,
        energy_100ms=clip_energy_100ms,
        watermark=watermark,
        ffmpeg_threads=hw.ffmpeg_threads_per_worker,
    )
    manifest.save(manifest_path)

    uploaded_keys: dict[str, str] = {}
    from backend.storage.manager import get_storage_backend

    storage = get_storage_backend(settings)
    if storage.backend_name == "r2":
        t_text = clip_dir / "thumbnail_text.jpg"
        t_clean = clip_dir / "thumbnail_clean.jpg"
        uploaded_keys = storage.upload_clip_assets(
            user_id or "default",
            job_id,
            cand.clip_id,
            rendered_path,
            t_text if t_text.exists() else None,
            t_clean if t_clean.exists() else None,
        )

    return ProcessedClipOutput(
        clip_id=cand.clip_id,
        manifest=manifest,
        manifest_path=manifest_path,
        source_clip_path=source_clip_path,
        rendered_path=rendered_path,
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
    caption_script: CaptionScript = "original",
    show_hook_banner: bool = True,
    watermark: bool = False,
    enable_hook_reordering: bool = False,
    enable_silence_trimming: bool = False,
    settings: Settings | None = None,
    progress_cb: ProgressCallback | None = None,
    media_adapter: MediaSourceAdapter | None = None,
    stt_transport: httpx.AsyncBaseTransport | None = None,
    llm_transport: httpx.AsyncBaseTransport | None = None,
    vlm_transport: httpx.AsyncBaseTransport | None = None,
    user_id: str = "",
) -> tuple[MediaMetadata, TranscriptResult, list[ProcessedClipOutput], float]:
    """Execute Stages 1-3 sequentially and fan out Stages 4-7 across bounded clip workers."""
    settings = settings or get_settings()
    settings.ensure_dirs()
    hw = log_hardware_profile_once(settings)
    effective_max_dur = min(SAFE_RENDER_CEILING_SEC, max(10.0, float(max_duration_sec)))
    job_dir = settings.jobs_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    costs: list[float] = []
    cost_lock = threading.Lock()

    def _total_cost() -> float:
        with cost_lock:
            return round(sum(costs), 6)

    # Stage 1: Sequential Ingestion (extract 16 kHz mono MP3 + YouTube heatmap peaks)
    await _emit(progress_cb, "ingesting", 10, "Ingesting media & extracting 16 kHz mono MP3", 0.0)
    video_path, meta, audio_mp3 = ingest_media(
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

    # Stage 3: Story/Scene-Complete Highlight Curation & ±5s Scene-Snapped Clip-First Slicing
    await _emit(progress_cb, "finding_hooks", 42, "Finding complete story arcs & slicing clips", _total_cost())
    candidates: list[HighlightCandidate] = await curate_highlights(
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
    )
    sliced = slice_winning_clips(
        source_video=video_path,
        candidates=candidates,
        transcript=transcript,
        job_dir=job_dir,
        has_audio=meta.has_audio,
        models_dir=settings.models_dir,
        total_duration=meta.duration,
        max_duration_sec=effective_max_dur,
    )

    if not sliced:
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
                    caption_script=caption_script,
                    show_hook_banner=show_hook_banner,
                    watermark=watermark,
                    silence_ms=silence_ms,
                    settings=settings,
                    hw=hw,
                    vlm_transport=vlm_transport,
                    llm_transport=llm_transport,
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
