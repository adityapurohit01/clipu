"""Modal NVIDIA L4 GPU deployment adapter reusing the ClipForge worker/ modules.

Deploy with:
    modal deploy modal_worker.py

Run a remote job via Modal:
    modal run modal_worker.py --job-id job_modal_01 --source-url "https://youtu.be/..." --target-clips 5
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

try:
    import modal
except ImportError:
    modal = None  # Allows local syntax/import verification without modal installed


def _build_modal_app():
    if modal is None:
        return None

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("ffmpeg", "libgl1", "libglib2.0-0", "fontconfig")
        .pip_install_from_requirements("requirements.txt")
        .add_local_dir("backend", remote_path="/app/backend")
        .add_local_dir("worker", remote_path="/app/worker")
        .add_local_dir("assets", remote_path="/app/assets")
    )

    volume = modal.Volume.from_name("clipforge-storage", create_if_missing=True)
    app = modal.App("clipforge-cuda-worker", image=image)

    @app.function(
        gpu="L4",
        timeout=1800,
        volumes={"/storage": volume},
        secrets=[modal.Secret.from_name("clipforge-openrouter")],
        env={
            "COMPUTE_MODE": "modal_cuda",
            "STORAGE_DIR": "/storage",
            "ASSETS_FONTS_DIR": "/app/assets/fonts",
            "MODELS_DIR": "/app/assets/models",
        },
    )
    def process_video_job(
        job_id: str,
        source_type: str,
        source_value: str,
        target_clips: int = 6,
        target_clip_length: int = 45,
        caption_preset: str = "hormozi_yellow",
        enable_hook_reordering: bool = True,
        enable_silence_trimming: bool = False,
    ) -> dict[str, Any]:
        import sys

        if "/app" not in sys.path:
            sys.path.insert(0, "/app")

        from backend.config import get_settings
        from worker.pipeline import run_full_pipeline

        get_settings.cache_clear()
        settings = get_settings()

        meta, _transcript, outputs, total_cost = asyncio.run(
            run_full_pipeline(
                job_id=job_id,
                source_type=source_type,
                source_value=source_value,
                target_clips=target_clips,
                target_clip_length=target_clip_length,
                caption_preset=caption_preset,  # type: ignore[arg-type]
                enable_hook_reordering=enable_hook_reordering,
                enable_silence_trimming=enable_silence_trimming,
                settings=settings,
            )
        )
        volume.commit()
        return {
            "job_id": job_id,
            "compute_mode": os.environ.get("COMPUTE_MODE", "modal_cuda"),
            "openrouter_cost_usd": total_cost,
            "source_resolution": f"{meta.width}x{meta.height}",
            "clips": [
                {
                    "clip_id": o.clip_id,
                    "virality_score": o.manifest.virality_score,
                    "manifest_path": str(o.manifest_path),
                    "rendered_path": str(o.rendered_path),
                }
                for o in outputs
            ],
        }

    @app.function(
        gpu="L4",
        timeout=600,
        volumes={"/storage": volume},
        env={
            "COMPUTE_MODE": "modal_cuda",
            "STORAGE_DIR": "/storage",
            "ASSETS_FONTS_DIR": "/app/assets/fonts",
        },
    )
    def rerender_clip_modal(job_id: str, clip_id: str, manifest_json: dict[str, Any]) -> str:
        import sys

        if "/app" not in sys.path:
            sys.path.insert(0, "/app")

        from backend.config import get_settings
        from worker.manifest import ClipManifest
        from worker.pipeline import rerender_clip

        get_settings.cache_clear()
        manifest = ClipManifest.model_validate(manifest_json)
        out_path: Path = rerender_clip(job_id, clip_id, manifest, settings=get_settings())
        volume.commit()
        return str(out_path)

    return app


app = _build_modal_app()
