"""Decoupled Modal 1.0+ Cloud GPU Architecture for Clipu.

Architecture:
  1. CPU Orchestrator (`orchestrate_job`, CPU=2.0, RAM=4GB, scaledown_window=10):
       Stages 0-3b ONLY (audio-first + concurrent yt-dlp -N 8, STT, async Episode Pack,
       DeepSeek highlight curation, CFR clip slicing to /scratch/{job_id}/clips/).
       Commits `job_scratch_vol`, packs winning clips into k=2..3 mini-batches,
       and fans out via `ClipuGPUWorker().process_clip_batch.map(...)`.
  2. L4 GPU Worker (`ClipuGPUWorker`, GPU="L4", CPU=4.0, RAM=16GB, scaledown_window=5, max_containers=4):
       Preloads MIT YuNet, TransNetV2, Apache-2.0 NeuFlow v2, MIT BiRefNet-matting (N=1),
       and MIT BiRefNet_lite-matting (Adaptive N=2) once into VRAM at `@modal.enter()`.
       Processes clip mini-batches saturating dual NVENC (`ffmpeg_sem=2`, `matte_sem=2`, `api_sem=8`)
       with 540p PyAV BT.709 unified CV pass + GPU NeuFlow/FP16 guided filter, uploading assets to R2.
  3. Interactive GPU Worker (`ClipuInteractiveWorker`, GPU="L4", scaledown_window=10):
       Serves fast ~2-6s on-demand `bake_clip` and async `build_nle_kit` without cold GPU starts.
  4. Web API ASGI (`web_api`, scaledown_window=60) + Daily Scratch Cleanup Cron (`0 3 * * *`).

Commands:
  modal run modal_app.py::warmup_model_cache
  modal deploy modal_app.py
"""

from __future__ import annotations

import asyncio
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Sequence

try:
    import modal
except ImportError:
    modal = None  # Allows local syntax validation and `local_amd` execution without modal installed

APP_NAME = "clipu-cloud"
MODEL_CACHE_MOUNT = "/models"
JOB_SCRATCH_MOUNT = "/scratch"


def pack_clip_batches(items: Sequence[Any], target_batch_size: int | None = None) -> list[list[Any]]:
    """Pack winning clips into k=2..3 mini-batches so 6 clips hit 2 L4 containers instead of 6."""
    seq = list(items)
    if not seq:
        return []
    if target_batch_size is not None:
        k = max(1, int(target_batch_size))
    else:
        # k=3 when >=5 clips (e.g. 5->[3,2], 6->[3,3], 9->[3,3,3]), k=2 for <=4 clips
        k = 3 if len(seq) >= 5 else 2
    return [seq[i : i + k] for i in range(0, len(seq), k)]


if modal is not None:
    model_cache_vol = modal.Volume.from_name("clipu-model-cache", create_if_missing=True)
    job_scratch_vol = modal.Volume.from_name("clipu-job-scratch", create_if_missing=True)
    clipu_secret = modal.Secret.from_name("clipu-secrets")

    cpu_image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("ffmpeg", "libgl1", "libglib2.0-0", "fontconfig", "curl", "unzip")
        .run_commands("curl -fsSL https://deno.land/install.sh | DENO_INSTALL=/usr/local sh || true")
        .pip_install_from_requirements("requirements.txt")
        .add_local_dir("backend", remote_path="/app/backend")
        .add_local_dir("worker", remote_path="/app/worker")
        .add_local_dir("assets/fonts", remote_path="/app/assets/fonts")
        .add_local_dir("assets/watermark", remote_path="/app/assets/watermark")
        .add_local_dir("assets/emojis", remote_path="/app/assets/emojis")
    )

    gpu_image = (
        modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04", add_python="3.11")
        .apt_install("ffmpeg", "libgl1", "libglib2.0-0", "fontconfig", "git", "libsndfile1", "curl")
        .pip_install_from_requirements("requirements-gpu.txt")
        .run_commands(
            "git clone --depth 1 https://github.com/neufieldrobotics/NeuFlow_v2.git /opt/NeuFlow_v2 || true"
        )
        .add_local_dir("backend", remote_path="/app/backend")
        .add_local_dir("worker", remote_path="/app/worker")
        .add_local_dir("assets/fonts", remote_path="/app/assets/fonts")
        .add_local_dir("assets/watermark", remote_path="/app/assets/watermark")
        .add_local_dir("assets/emojis", remote_path="/app/assets/emojis")
    )

    app = modal.App(APP_NAME)

    def _configure_env(is_gpu: bool) -> Any:
        import sys

        if "/app" not in sys.path:
            sys.path.insert(0, "/app")
        os.environ["COMPUTE_MODE"] = "modal_cuda" if is_gpu else os.environ.get("COMPUTE_MODE", "local_amd")
        os.environ["STORAGE_DIR"] = JOB_SCRATCH_MOUNT
        os.environ["MODEL_CACHE_DIR"] = MODEL_CACHE_MOUNT
        os.environ["MODELS_DIR"] = MODEL_CACHE_MOUNT
        os.environ["ASSETS_FONTS_DIR"] = "/app/assets/fonts"
        os.environ["TORCH_HOME"] = f"{MODEL_CACHE_MOUNT}/torch_hub"
        os.environ["HF_HOME"] = f"{MODEL_CACHE_MOUNT}/hf"
        from backend.config import get_settings

        get_settings.cache_clear()
        return get_settings()

    @app.function(
        image=gpu_image,
        timeout=1800,
        volumes={MODEL_CACHE_MOUNT: model_cache_vol},
    )
    def warmup_model_cache() -> dict[str, str]:
        """Pre-download all commercial-safe weights once onto clipu-model-cache Volume."""
        settings = _configure_env(is_gpu=True)
        cache_root = Path(MODEL_CACHE_MOUNT)
        cache_root.mkdir(parents=True, exist_ok=True)
        status: dict[str, str] = {}

        from huggingface_hub import snapshot_download
        from worker.tracker import ensure_yunet_model

        for repo in ("ZhengPeng7/BiRefNet-matting", "ZhengPeng7/BiRefNet_lite-matting"):
            dest = cache_root / "birefnet" / repo.split("/")[-1]
            dest.mkdir(parents=True, exist_ok=True)
            snapshot_download(repo_id=repo, local_dir=str(dest))
            status[repo] = str(dest)

        # Cache Apache-2.0 NeuFlow v2 weights into /models/neuflow/
        nf_dir = cache_root / "neuflow"
        nf_dir.mkdir(parents=True, exist_ok=True)
        opt_ckpt = Path("/opt/NeuFlow_v2/neuflow_mixed.pth")
        target_ckpt = nf_dir / "neuflow_mixed.pth"
        if opt_ckpt.is_file() and not target_ckpt.exists():
            shutil.copy2(opt_ckpt, target_ckpt)
        status["neuflow_v2"] = str(target_ckpt if target_ckpt.exists() else nf_dir)

        yunet_path = ensure_yunet_model(cache_root, auto_download=True)
        status["yunet"] = str(yunet_path or "missing")

        import torch

        torch.hub.set_dir(str(cache_root / "torch_hub"))
        torch.hub.load("snakers4/silero-vad", "silero_vad", force_reload=False, onnx=True)
        status["silero_vad"] = "cached"

        try:
            from transnetv2_pytorch import TransNetV2

            _ = TransNetV2().eval()
            status["transnetv2"] = "cached"
        except Exception as exc:
            status["transnetv2"] = f"skipped:{exc}"

        model_cache_vol.commit()
        return status

    @app.function(
        image=cpu_image,
        cpu=2.0,
        memory=4096,
        scaledown_window=10,
        timeout=1800,
        volumes={JOB_SCRATCH_MOUNT: job_scratch_vol},
        secrets=[clipu_secret],
    )
    async def orchestrate_job(payload: dict[str, Any]) -> dict[str, Any]:
        """CPU Orchestrator: Stages 0-3b (audio-first, STT, async Pack, DeepSeek, CFR slice) + L4 fan-out."""
        settings = _configure_env(is_gpu=False)
        job_id = str(payload["job_id"])
        source_type = str(payload.get("source_type", "url"))
        source_value = str(payload["source_value"])
        target_clips = int(payload.get("target_clips", 5))
        bake_upfront = bool(payload.get("bake_upfront", False))
        job_dir = Path(JOB_SCRATCH_MOUNT) / "jobs" / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        from worker.highlights import curate_highlights, generate_episode_pack, slice_winning_clips
        from worker.ingest import (
            acquire_url_audio_first,
            ingest_media,
            probe_media,
            resolve_parallel_video_download,
            spawn_parallel_video_download,
            terminate_subprocess_safely,
        )
        from worker.transcribe import transcribe_and_analyze_audio

        video_proc = None
        ep_pack_task: asyncio.Task[dict[str, Any] | None] | None = None
        try:
            if source_type == "url":
                _a_src, audio_mp3, src_meta_dict, raw_heatmap, _est_dur = await asyncio.to_thread(
                    acquire_url_audio_first, source_value, job_dir
                )
                video_proc, dl_target = spawn_parallel_video_download(
                    source_value,
                    job_dir,
                    concurrent_fragments=settings.ytdlp_concurrent_fragments,
                )
                transcript = await transcribe_and_analyze_audio(
                    audio_mp3=audio_mp3,
                    job_dir=job_dir,
                    settings=settings,
                    stt_mode=str(payload.get("stt_mode", "auto_cheap")),
                )
                ep_pack_task = asyncio.create_task(
                    generate_episode_pack(
                        transcript=transcript,
                        language=transcript.language,
                        settings=settings,
                        source_title=str(src_meta_dict.get("title", "")),
                    )
                )
                candidates, _ = await curate_highlights(
                    transcript=transcript,
                    target_clips=target_clips,
                    min_duration_sec=float(payload.get("min_duration_sec", 12.0)),
                    max_duration_sec=float(payload.get("max_duration_sec", 174.0)),
                    pacing_mode=str(payload.get("pacing_mode", "auto_complete")),  # type: ignore[arg-type]
                    settings=settings,
                    user_prompt=payload.get("user_prompt"),
                    retention_heatmap=raw_heatmap,
                )
                video_path, meta = await asyncio.to_thread(
                    resolve_parallel_video_download, video_proc, dl_target, source_value
                )
            else:
                video_path, meta, audio_mp3 = await asyncio.to_thread(
                    ingest_media, source_type, source_value, job_dir
                )
                transcript = await transcribe_and_analyze_audio(
                    audio_mp3=audio_mp3,
                    job_dir=job_dir,
                    settings=settings,
                    stt_mode=str(payload.get("stt_mode", "auto_cheap")),
                )
                ep_pack_task = asyncio.create_task(
                    generate_episode_pack(
                        transcript=transcript,
                        language=transcript.language,
                        settings=settings,
                    )
                )
                candidates, _ = await curate_highlights(
                    transcript=transcript,
                    target_clips=target_clips,
                    min_duration_sec=float(payload.get("min_duration_sec", 12.0)),
                    max_duration_sec=float(payload.get("max_duration_sec", 174.0)),
                    pacing_mode=str(payload.get("pacing_mode", "auto_complete")),  # type: ignore[arg-type]
                    settings=settings,
                    user_prompt=payload.get("user_prompt"),
                )

            sliced = await asyncio.to_thread(
                slice_winning_clips,
                source_video=video_path,
                candidates=candidates,
                transcript=transcript,
                job_dir=job_dir,
                source_fps=meta.fps,
                models_dir=settings.models_dir,
            )

            # Commit sliced CFR clips + audio energy curves before fanning out GPU batches
            job_scratch_vol.commit()

            clip_items = [
                {
                    "job_id": job_id,
                    "clip_id": cand.clip_id,
                    "source_clip_path": str(c_path),
                    "candidate_json": cand.model_dump(mode="json"),
                    "transcript_language": transcript.language,
                    "energy_100ms": transcript.energy_timeline,
                    "template_id": str(payload.get("template_id", "auto")),
                    "depth_render_mode": str(payload.get("depth_render_mode", "hero_only")),
                    "caption_script": str(payload.get("caption_script", "original")),
                    "watermark": bool(payload.get("watermark", False)),
                    "bake_upfront": bake_upfront,
                    "user_id": str(payload.get("user_id", "")),
                    "source_duration": meta.duration,
                }
                for cand, c_path in sliced
            ]
            batches = pack_clip_batches(clip_items)
            batch_payloads = [{"job_id": job_id, "clips": b} for b in batches]
            gpu_worker = ClipuGPUWorker()
            all_clip_results: list[dict[str, Any]] = []
            for batch_res in gpu_worker.process_clip_batch.map(batch_payloads):
                all_clip_results.extend(batch_res)

            ep_pack = await ep_pack_task if ep_pack_task is not None else None
            return {
                "job_id": job_id,
                "render_state": "baked_current" if bake_upfront else "preview_ready",
                "episode_pack": ep_pack,
                "clips": all_clip_results,
            }
        except Exception:
            if video_proc is not None:
                terminate_subprocess_safely(video_proc)
            if ep_pack_task is not None and not ep_pack_task.done():
                ep_pack_task.cancel()
            raise
        finally:
            shutil.rmtree(job_dir, ignore_errors=True)
            job_scratch_vol.commit()

    @app.cls(
        image=gpu_image,
        gpu="L4",
        cpu=4.0,
        memory=16384,
        scaledown_window=5,
        max_containers=4,
        timeout=900,
        volumes={MODEL_CACHE_MOUNT: model_cache_vol, JOB_SCRATCH_MOUNT: job_scratch_vol},
        secrets=[clipu_secret],
    )
    @modal.concurrent(max_inputs=2)
    class ClipuGPUWorker:
        @modal.enter()
        def preload_models(self) -> None:
            t0 = time.perf_counter()
            self.settings = _configure_env(is_gpu=True)
            import torch

            from worker.gpu_postprocess import NeuFlowV2Stabilizer
            from worker.matting import BiRefNetBackend
            from worker.tracker import ensure_yunet_model, YuNetFaceDetector

            cache_root = Path(MODEL_CACHE_MOUNT)
            yunet_path = ensure_yunet_model(cache_root, auto_download=True)
            self.yunet = YuNetFaceDetector(yunet_path) if yunet_path else None
            self.neuflow = NeuFlowV2Stabilizer(model_cache_dir=cache_root)
            self.birefnet_hero = BiRefNetBackend(depth_mode="selective_burst", model_cache_dir=cache_root)
            self.birefnet_lite = BiRefNetBackend(depth_mode="full_clip", model_cache_dir=cache_root)
            try:
                from transnetv2_pytorch import TransNetV2

                self.transnet = TransNetV2().eval().cuda() if torch.cuda.is_available() else None
            except Exception:
                self.transnet = None

            if torch.cuda.is_available():
                free_mb, total_mb = (v // (1024 * 1024) for v in torch.cuda.mem_get_info())
                print(
                    f"[ClipuGPUWorker] Preloaded YuNet/TransNetV2/NeuFlowV2/BiRefNet in "
                    f"{time.perf_counter() - t0:.2f}s (VRAM free={free_mb}MB / total={total_mb}MB)"
                )

        @modal.method()
        def process_clip_batch(self, batch_payload: dict[str, Any]) -> list[dict[str, Any]]:
            """Process a mini-batch of 2-3 clips saturating dual L4 NVENC + R2 uploads."""
            job_scratch_vol.reload()
            settings = _configure_env(is_gpu=True)
            from backend.storage.manager import get_storage_backend
            from worker.hardware import detect_hardware_profile, resolve_modal_gpu_concurrency

            hw = detect_hardware_profile(settings)
            limits = resolve_modal_gpu_concurrency(hw)
            ffmpeg_sem = threading.Semaphore(limits["ffmpeg_sem"])
            matte_sem = threading.Semaphore(limits["matte_sem"])
            storage = get_storage_backend(settings)

            def _run_one(item: dict[str, Any]) -> dict[str, Any]:
                from worker.aligner import align_clip_words
                from worker.camera_smoother import solve_camera_shots
                from worker.director import plan_clip_templates
                from worker.highlights import HighlightCandidate
                from worker.ingest import probe_media
                from worker.layout_router import assess_clip_headroom_portrait, route_shot_layouts
                from worker.manifest import (
                    AudioConfig,
                    CaptionsConfig,
                    ClipManifest,
                    EngineMetadata,
                    ThumbnailConfig,
                    VideoDimensions,
                )
                from worker.renderer import render_clip_from_manifest
                from worker.unified_cv import run_unified_cv_pass

                cand = HighlightCandidate.model_validate(item["candidate_json"])
                clip_src = Path(item["source_clip_path"])
                clip_dir = clip_src.parent
                clip_meta = probe_media(clip_src)

                cv_res = run_unified_cv_pass(
                    clip_src,
                    fps_sample_tracker=30.0,
                    num_vlm_keyframes=10,
                    use_transnet_gpu=True,
                    models_dir=settings.models_dir,
                    hw=hw,
                    face_detector_override=self.yunet,
                    transnet_model_override=self.transnet,
                )
                aligned_words, align_eng = align_clip_words(
                    clip_path=clip_src,
                    clip_words=cand.clip_words,
                    language=str(item.get("transcript_language", "en")),
                    use_wav2vec2=True,
                    device="cuda",
                )
                layout_decs, vlm_eng = asyncio.run(
                    route_shot_layouts(
                        clip_path=clip_src,
                        shots=cv_res.shots,
                        settings=settings,
                        pre_sampled_keyframes=cv_res.keyframes,
                        pre_sampled_heuristic_decisions=cv_res.heuristic_decisions,
                    )
                )
                has_headroom = assess_clip_headroom_portrait(layout_decs, cv_res.tracks_by_shot, clip_meta.height)
                shot_specs = solve_camera_shots(
                    shots=cv_res.shots,
                    layout_decisions=layout_decs,
                    tracks_by_shot=cv_res.tracks_by_shot,
                    src_w=clip_meta.width,
                    src_h=clip_meta.height,
                    fps=clip_meta.fps,
                )
                depth_render_mode = str(item.get("depth_render_mode", "hero_only"))
                backend_sel = self.birefnet_lite if depth_render_mode == "full_behind" else self.birefnet_hero
                tpl_plan, hero_beats, _ = asyncio.run(
                    plan_clip_templates(
                        words=aligned_words,
                        shots=shot_specs,
                        language=str(item.get("transcript_language", "en")),
                        hook_title=cand.hook_title,
                        requested_template_id=str(item.get("template_id", "auto")),
                        has_headroom_portrait=has_headroom,
                        settings=settings,
                    )
                )
                manifest = ClipManifest(
                    clip_id=cand.clip_id,
                    job_id=str(item["job_id"]),
                    language=str(item.get("transcript_language", "en")),
                    source_video=VideoDimensions(width=clip_meta.width, height=clip_meta.height, fps=clip_meta.fps),
                    output_video=VideoDimensions(width=1080, height=1920, fps=min(60.0, clip_meta.fps)),
                    depth_render_mode=depth_render_mode,  # type: ignore[arg-type]
                    depth_mode="full_clip" if depth_render_mode == "full_behind" else "selective_burst",
                    has_headroom_portrait=has_headroom,
                    watermark=bool(item.get("watermark", False)),
                    depth_hero_beats=hero_beats,
                    shots=shot_specs,
                    captions=CaptionsConfig(
                        template_id=tpl_plan.primary_template_id,
                        words=aligned_words,
                        template_plan=tpl_plan,
                    ),
                    audio=AudioConfig(loudnorm_lufs=-14.0),
                    thumbnail=ThumbnailConfig(thumbnail_text=cand.thumbnail_text or cand.hook_title),
                    metadata=EngineMetadata(
                        shot_detector=cv_res.shot_engine,
                        face_detector=cv_res.face_engine,
                        asd_engine=cv_res.asd_engine,
                        aligner=align_eng,
                        layout_vlm=vlm_eng,
                    ),
                )
                bake_upfront = bool(item.get("bake_upfront", False))
                with ffmpeg_sem:
                    with matte_sem:
                        out_media = render_clip_from_manifest(
                            manifest=manifest,
                            source_clip_path=clip_src,
                            output_mp4_path=clip_dir / "rendered.mp4",
                            settings=settings,
                            generate_thumbnails=True,
                            tracks_by_shot=cv_res.tracks_by_shot,
                            energy_100ms=item.get("energy_100ms"),
                            watermark=manifest.watermark,
                            ffmpeg_threads=2,
                            matting_backend=backend_sel,
                            bake_upfront=bake_upfront,
                        )
                manifest_path = manifest.save(clip_dir / "manifest.json")

                uploaded_keys: dict[str, str] = {}
                if storage.backend_name == "r2" and item.get("user_id"):
                    uploaded_keys = storage.upload_clip_assets(
                        user_id=str(item["user_id"]),
                        job_id=str(item["job_id"]),
                        clip_id=cand.clip_id,
                        rendered_mp4=(clip_dir / "rendered.mp4") if bake_upfront else out_media,
                        thumb_text=clip_dir / "thumbnail_text.jpg",
                        thumb_clean=clip_dir / "thumbnail_clean.jpg",
                    )

                return {
                    "clip_id": cand.clip_id,
                    "render_state": "baked_current" if bake_upfront else "preview_ready",
                    "manifest_path": str(manifest_path),
                    "media_path": str(out_media),
                    "uploaded_keys": uploaded_keys,
                }

            clips = list(batch_payload.get("clips") or [])
            with ThreadPoolExecutor(max_workers=max(1, min(3, len(clips)))) as pool:
                results = list(pool.map(_run_one, clips))
            job_scratch_vol.commit()
            return results

    @app.cls(
        image=gpu_image,
        gpu="L4",
        cpu=4.0,
        memory=16384,
        scaledown_window=10,
        max_containers=4,
        timeout=600,
        volumes={MODEL_CACHE_MOUNT: model_cache_vol, JOB_SCRATCH_MOUNT: job_scratch_vol},
        secrets=[clipu_secret],
    )
    @modal.concurrent(max_inputs=2)
    class ClipuInteractiveWorker:
        @modal.enter()
        def warm_interactive(self) -> None:
            self.settings = _configure_env(is_gpu=True)
            from worker.matting import BiRefNetBackend

            cache_root = Path(MODEL_CACHE_MOUNT)
            self.birefnet_hero = BiRefNetBackend(depth_mode="selective_burst", model_cache_dir=cache_root)
            self.birefnet_lite = BiRefNetBackend(depth_mode="full_clip", model_cache_dir=cache_root)

        @modal.method()
        def bake_clip(self, payload: dict[str, Any]) -> dict[str, Any]:
            job_scratch_vol.reload()
            settings = _configure_env(is_gpu=True)
            from worker.manifest import ClipManifest
            from worker.pipeline import bake_clip as _local_bake_clip

            manifest = ClipManifest.model_validate(payload["manifest_json"])
            backend = self.birefnet_lite if manifest.depth_render_mode == "full_behind" else self.birefnet_hero
            rendered, used_fast, rematted = _local_bake_clip(
                str(payload["job_id"]),
                str(payload["clip_id"]),
                manifest,
                settings=settings,
                matting_backend=backend,
            )
            job_scratch_vol.commit()
            return {"rendered_path": str(rendered), "used_fast": used_fast, "rematted": rematted}

        @modal.method()
        def build_nle_kit(self, payload: dict[str, Any]) -> dict[str, Any]:
            job_scratch_vol.reload()
            settings = _configure_env(is_gpu=True)
            from worker.manifest import ClipManifest
            from worker.nle_export import generate_nle_kit_for_clip

            job_id = str(payload["job_id"])
            clip_id = str(payload["clip_id"])
            clip_dir = Path(JOB_SCRATCH_MOUNT) / "jobs" / job_id / "clips" / clip_id
            manifest = ClipManifest.model_validate(payload["manifest_json"])
            artifacts = generate_nle_kit_for_clip(
                manifest=manifest,
                source_clip_path=clip_dir / "source_clip.mp4",
                clip_dir=clip_dir,
                slug=str(payload.get("slug", clip_id)),
                settings=settings,
                matting_backend=self.birefnet_lite,
            )
            job_scratch_vol.commit()
            return {
                "clean_mp4": str(artifacts.clean_mp4),
                "luma_matte_mp4": str(artifacts.luma_matte_mp4),
                "captions_srt": str(artifacts.captions_srt),
                "captions_ass": str(artifacts.captions_ass),
                "depth_hero_ass": str(artifacts.depth_hero_ass),
                "guide_txt": str(artifacts.guide_txt),
                "matting_backend": artifacts.matting_backend,
            }

    @app.function(
        image=cpu_image,
        cpu=1.0,
        memory=2048,
        scaledown_window=60,
        secrets=[clipu_secret],
        volumes={JOB_SCRATCH_MOUNT: job_scratch_vol},
    )
    @modal.asgi_app()
    def web_api():
        _configure_env(is_gpu=False)
        os.environ["COMPUTE_MODE"] = "modal_cuda"
        os.environ["MODAL_REMOTE_DISPATCH"] = "true"
        from backend.main import create_app

        return create_app()

    @app.function(
        image=cpu_image,
        cpu=1.0,
        memory=1024,
        scaledown_window=5,
        schedule=modal.Cron("0 3 * * *"),
        volumes={JOB_SCRATCH_MOUNT: job_scratch_vol},
    )
    def cleanup_stale_scratch() -> int:
        _configure_env(is_gpu=False)
        cutoff = time.time() - 24 * 3600
        jobs_root = Path(JOB_SCRATCH_MOUNT) / "jobs"
        removed = 0
        if jobs_root.is_dir():
            for child in jobs_root.iterdir():
                try:
                    if child.is_dir() and child.stat().st_mtime < cutoff:
                        shutil.rmtree(child, ignore_errors=True)
                        removed += 1
                except Exception:
                    pass
        job_scratch_vol.commit()
        return removed
else:
    app = None
