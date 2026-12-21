"""Hardware capability detection & auto-scaled parallelism profile (CPU/iGPU vs Cloud NVIDIA GPU)."""

from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from backend.config import Settings, get_settings

logger = logging.getLogger(__name__)

_LOGGED_PROFILES: set[tuple[Any, ...]] = set()


@dataclass(frozen=True)
class HardwareProfile:
    video_encoder: str  # "h264_nvenc" | "h264_amf" | "libx264"
    stt_device: str  # "cuda" | "cpu"
    cuda_available: bool
    cuda_vram_mb: int
    onnx_providers: list[str]
    cpu_count: int
    clip_render_workers: int
    stt_batch_size: int
    vision_batch_size: int
    upload_workers: int
    ffmpeg_threads_per_worker: int
    matting_backend: str = "MODNetBackend"

    def parallelism_dict(self) -> dict[str, int]:
        return {
            "clip_render_workers": self.clip_render_workers,
            "stt_batch_size": self.stt_batch_size,
            "vision_batch_size": self.vision_batch_size,
            "upload_workers": self.upload_workers,
            "ffmpeg_threads_per_worker": self.ffmpeg_threads_per_worker,
        }

    def to_health_dict(self) -> dict[str, Any]:
        return {
            "video_encoder": self.video_encoder,
            "stt_device": self.stt_device,
            "cuda_available": self.cuda_available,
            "cuda_vram_mb": self.cuda_vram_mb,
            "onnx_providers": list(self.onnx_providers),
            "cpu_count": self.cpu_count,
            "matting_backend": self.matting_backend,
            "parallelism": self.parallelism_dict(),
        }


def _probe_ffmpeg_encoder_runtime(encoder_name: str) -> bool:
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=128x128:r=10:d=0.2",
                "-c:v",
                encoder_name,
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _probe_cuda_hardware() -> tuple[bool, int]:
    """Detect CUDA device availability and total VRAM in MB without crashing on CPU machines."""
    try:
        import torch  # type: ignore

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            props = torch.cuda.get_device_properties(0)
            vram_mb = int(props.total_memory // (1024 * 1024))
            return True, vram_mb
    except Exception:
        pass

    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0].strip()
            vram_mb = int(float(first_line))
            if vram_mb > 0:
                return True, vram_mb
    except Exception:
        pass

    return False, 0


def _probe_onnx_providers(compute_mode: str, cuda_available: bool) -> list[str]:
    try:
        import onnxruntime as ort

        available = list(ort.get_available_providers())
    except Exception:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"] if cuda_available else ["CPUExecutionProvider"]

    if cuda_available and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if compute_mode == "modal_cuda" and "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if "DmlExecutionProvider" in available:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _probe_video_encoder(compute_mode: str, cuda_available: bool) -> str:
    if (cuda_available or compute_mode == "modal_cuda") and _probe_ffmpeg_encoder_runtime("h264_nvenc"):
        return "h264_nvenc"
    if compute_mode == "local_amd" and _probe_ffmpeg_encoder_runtime("h264_amf"):
        return "h264_amf"
    return "libx264"


def resolve_hardware_profile(
    *,
    video_encoder: str,
    stt_device: str,
    cuda_available: bool,
    cuda_vram_mb: int,
    onnx_providers: list[str],
    cpu_count: int,
    storage_backend: str = "local",
    clip_render_workers_override: int = 0,
    stt_batch_size_override: int = 0,
    vision_batch_size_override: int = 0,
) -> HardwareProfile:
    """Compute HardwareProfile & bounded parallelism cleanly from detected capabilities and overrides."""
    cpus = max(1, int(cpu_count or 1))

    if clip_render_workers_override > 0:
        render_workers = int(clip_render_workers_override)
    elif video_encoder == "h264_nvenc" and cuda_vram_mb >= 20000:
        # 4 on small/medium boxes, scaling up to min(6, cpus) when CPU cores allow
        render_workers = max(4, min(6, cpus))
    elif video_encoder == "h264_nvenc" and cuda_vram_mb >= 10000:
        render_workers = 3
    elif video_encoder == "h264_nvenc":
        render_workers = 2
    else:
        render_workers = 1

    if stt_batch_size_override > 0:
        stt_batch = int(stt_batch_size_override)
    elif stt_device == "cuda" and cuda_vram_mb >= 12000:
        stt_batch = 16
    elif stt_device == "cuda":
        stt_batch = 8
    else:
        stt_batch = 1

    if vision_batch_size_override > 0:
        vision_batch = int(vision_batch_size_override)
    elif "CUDAExecutionProvider" in onnx_providers:
        vision_batch = 16
    else:
        vision_batch = 1

    upload_workers = 4 if (storage_backend or "").strip().lower() == "r2" else 1
    ffmpeg_threads = max(1, cpus // max(1, render_workers))
    matting_backend = (
        "BiRefNetBackend"
        if (
            cuda_available
            or video_encoder == "h264_nvenc"
            or "CUDAExecutionProvider" in onnx_providers
        )
        else "MODNetBackend"
    )

    return HardwareProfile(
        video_encoder=video_encoder,
        stt_device=stt_device,
        cuda_available=cuda_available,
        cuda_vram_mb=max(0, int(cuda_vram_mb)),
        onnx_providers=list(onnx_providers),
        cpu_count=cpus,
        clip_render_workers=render_workers,
        stt_batch_size=stt_batch,
        vision_batch_size=vision_batch,
        upload_workers=upload_workers,
        ffmpeg_threads_per_worker=ffmpeg_threads,
        matting_backend=matting_backend,
    )


@lru_cache(maxsize=4)
def _cached_hardware_probe(compute_mode: str) -> tuple[str, str, bool, int, tuple[str, ...], int]:
    cuda_avail, vram_mb = _probe_cuda_hardware()
    onnx_provs = _probe_onnx_providers(compute_mode, cuda_avail)
    encoder = _probe_video_encoder(compute_mode, cuda_avail)
    stt_dev = "cuda" if cuda_avail else "cpu"
    cpus = max(1, os.cpu_count() or 4)
    return encoder, stt_dev, cuda_avail, vram_mb, tuple(onnx_provs), cpus


def clear_hardware_cache() -> None:
    _cached_hardware_probe.cache_clear()
    try:
        from worker.compute_adapter import get_compute_profile

        get_compute_profile.cache_clear()
    except Exception:
        pass


def detect_hardware_profile(settings: Settings | None = None) -> HardwareProfile:
    """Detect hardware (cached probe) and apply `.env` parallelism & storage overrides."""
    cfg = settings or get_settings()
    encoder, stt_dev, cuda_avail, vram_mb, onnx_provs, cpus = _cached_hardware_probe(cfg.compute_mode)
    return resolve_hardware_profile(
        video_encoder=encoder,
        stt_device=stt_dev,
        cuda_available=cuda_avail,
        cuda_vram_mb=vram_mb,
        onnx_providers=list(onnx_provs),
        cpu_count=cpus,
        storage_backend=cfg.storage_backend,
        clip_render_workers_override=cfg.clip_render_workers,
        stt_batch_size_override=cfg.stt_batch_size,
        vision_batch_size_override=cfg.vision_batch_size,
    )


def log_hardware_profile_once(settings: Settings | None = None) -> HardwareProfile:
    hw = detect_hardware_profile(settings)
    key = (
        hw.video_encoder,
        hw.stt_device,
        hw.cuda_vram_mb,
        hw.clip_render_workers,
        hw.stt_batch_size,
        hw.vision_batch_size,
        hw.upload_workers,
        hw.ffmpeg_threads_per_worker,
    )
    if key not in _LOGGED_PROFILES:
        _LOGGED_PROFILES.add(key)
        logger.info(
            "Clipu HardwareProfile: encoder=%s stt_device=%s vram_mb=%d cpus=%d "
            "parallelism={clip_render_workers=%d, stt_batch_size=%d, vision_batch_size=%d, "
            "upload_workers=%d, ffmpeg_threads_per_worker=%d}",
            hw.video_encoder,
            hw.stt_device,
            hw.cuda_vram_mb,
            hw.cpu_count,
            hw.clip_render_workers,
            hw.stt_batch_size,
            hw.vision_batch_size,
            hw.upload_workers,
            hw.ffmpeg_threads_per_worker,
        )
    return hw


def resolve_modal_gpu_concurrency(hw: HardwareProfile | None = None) -> dict[str, int]:
    """Return bounded semaphores tuned to saturate L4 dual NVENC without OOM."""
    profile = hw or detect_hardware_profile()
    if profile.cuda_available and profile.cuda_vram_mb >= 20000:
        return {"ffmpeg_sem": 2, "matte_sem": 2, "api_sem": 8}
    if profile.cuda_available:
        return {"ffmpeg_sem": 2, "matte_sem": 1, "api_sem": 6}
    return {"ffmpeg_sem": 1, "matte_sem": 1, "api_sem": 3}
