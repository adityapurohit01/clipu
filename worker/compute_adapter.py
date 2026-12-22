"""Compute environment adapter for local AMD (DirectML/CPU) vs Modal CUDA."""

from __future__ import annotations

import logging
import os
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

logger = logging.getLogger(__name__)

ComputeMode = Literal["local_amd", "modal_cuda"]


@dataclass(frozen=True)
class EncoderSelection:
    codec: str
    args: list[str]


@dataclass(frozen=True)
class ComputeProfile:
    mode: ComputeMode
    max_clip_concurrency: int
    face_detect_fps: float
    onnx_providers: list[str]
    torch_device: str
    encoder: EncoderSelection


def _probe_ffmpeg_encoder(encoder_name: str, extra_args: list[str] | None = None) -> bool:
    """Verify at runtime whether FFmpeg can actually initialize a hardware encoder."""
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
                *(extra_args or ["-c:v", encoder_name]),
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


def probe_ffmpeg_capabilities() -> dict[str, bool]:
    """Check whether ffmpeg binary, libass (ass filter), and h264_amf are available."""
    ffmpeg_ok = False
    libass_ok = False
    try:
        v_proc = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=8)
        ffmpeg_ok = v_proc.returncode == 0
    except Exception:
        ffmpeg_ok = False

    if ffmpeg_ok:
        try:
            f_proc = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True, timeout=8)
            libass_ok = f_proc.returncode == 0 and (" ass " in f_proc.stdout or "\n" in f_proc.stdout and " ass " in f_proc.stdout.replace("\t", " "))
        except Exception:
            libass_ok = False

    amf_ok = _probe_ffmpeg_encoder("h264_amf") if ffmpeg_ok else False
    return {
        "ffmpeg_ok": ffmpeg_ok,
        "libass": libass_ok,
        "h264_amf": amf_ok,
    }


def _select_onnx_providers(mode: ComputeMode) -> list[str]:
    try:
        import onnxruntime as ort

        available = ort.get_available_providers()
    except Exception:
        return ["CPUExecutionProvider"]

    if mode == "modal_cuda":
        if "CUDAExecutionProvider" in available:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        return ["CPUExecutionProvider"]

    # local_amd: prefer DirectML if available, always fall back to CPUExecutionProvider
    if "DmlExecutionProvider" in available:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


@lru_cache(maxsize=4)
def get_compute_profile(mode_override: str | None = None) -> ComputeProfile:
    raw_mode = (mode_override or os.environ.get("COMPUTE_MODE", "local_amd")).strip().lower()
    mode: ComputeMode = "modal_cuda" if raw_mode == "modal_cuda" else "local_amd"

    from worker.hardware import detect_hardware_profile

    hw = detect_hardware_profile()
    onnx_providers = _select_onnx_providers(mode)

    if mode == "modal_cuda" or (mode_override is None and hw.cuda_available and hw.video_encoder == "h264_nvenc"):
        if hw.video_encoder == "h264_nvenc" or _probe_ffmpeg_encoder("h264_nvenc"):
            encoder = EncoderSelection(
                codec="h264_nvenc",
                args=["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20", "-pix_fmt", "yuv420p"],
            )
            workers = max(2, hw.clip_render_workers) if hw.clip_render_workers > 1 else 4
            return ComputeProfile(
                mode="modal_cuda" if mode == "modal_cuda" else mode,
                max_clip_concurrency=workers,
                face_detect_fps=30.0,
                onnx_providers=onnx_providers,
                torch_device="cuda",
                encoder=encoder,
            )
        if mode == "modal_cuda":
            logger.warning("modal_cuda requested but h264_nvenc unavailable; falling back to libx264")
            encoder = EncoderSelection(
                codec="libx264",
                args=["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"],
            )
            return ComputeProfile(
                mode="modal_cuda",
                max_clip_concurrency=max(1, hw.clip_render_workers),
                face_detect_fps=30.0,
                onnx_providers=onnx_providers,
                torch_device="cuda" if hw.cuda_available else "cpu",
                encoder=encoder,
            )

    # local_amd mode: strictly 1 clip at a time on iGPU/CPU, 12 FPS face sampling, capped h264_amf -> libx264 fallback
    amf_qvbr_args = [
        "-c:v", "h264_amf", "-quality", "balanced", "-profile:v", "high",
        "-rc", "qvbr", "-qvbr_quality_level", "23",
        "-b:v", "8M", "-maxrate", "12M", "-bufsize", "16M", "-pix_fmt", "yuv420p",
    ]
    amf_vbr_args = [
        "-c:v", "h264_amf", "-quality", "balanced", "-profile:v", "high",
        "-rc", "vbr_peak", "-b:v", "8M", "-maxrate", "12M", "-bufsize", "16M", "-pix_fmt", "yuv420p",
    ]
    if _probe_ffmpeg_encoder("h264_amf", amf_qvbr_args):
        encoder = EncoderSelection(codec="h264_amf", args=amf_qvbr_args)
    elif _probe_ffmpeg_encoder("h264_amf", amf_vbr_args):
        encoder = EncoderSelection(codec="h264_amf", args=amf_vbr_args)
    elif _probe_ffmpeg_encoder("h264_amf"):
        encoder = EncoderSelection(
            codec="h264_amf",
            args=["-c:v", "h264_amf", "-quality", "balanced", "-rc", "cbr", "-b:v", "8M", "-pix_fmt", "yuv420p"],
        )
    else:
        logger.info("h264_amf unavailable or failed runtime probe; falling back to libx264")
        encoder = EncoderSelection(
            codec="libx264",
            args=["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"],
        )

    return ComputeProfile(
        mode="local_amd",
        max_clip_concurrency=1,
        face_detect_fps=12.0,
        onnx_providers=onnx_providers,
        torch_device="cpu",
        encoder=encoder,
    )


def should_dispatch_to_modal(settings: Any | None = None) -> bool:
    """Return True only when COMPUTE_MODE=modal_cuda, MODAL_REMOTE_DISPATCH=true, and `modal` is installed."""
    mode = (
        getattr(settings, "compute_mode", None) or os.environ.get("COMPUTE_MODE", "local_amd")
    ).strip().lower()
    if mode != "modal_cuda":
        return False
    flag = os.environ.get("MODAL_REMOTE_DISPATCH", "").strip().lower() in {"1", "true", "yes", "on"}
    if not flag:
        return False
    try:
        import modal  # noqa: F401

        return True
    except ImportError:
        return False


def dispatch_modal_job(payload: dict[str, Any]) -> dict[str, Any]:
    """Dispatch whole-video orchestration cleanly to Modal CPU Orchestrator (`clipu-cloud`)."""
    import modal

    app_name = os.environ.get("MODAL_APP_NAME", "clipu-cloud").strip() or "clipu-cloud"
    fn = modal.Function.from_name(app_name, "orchestrate_job")
    return fn.remote(payload)


def dispatch_modal_bake(payload: dict[str, Any]) -> dict[str, Any]:
    """Dispatch fast NVENC studio bake to warmed Modal L4 interactive worker (`clipu-cloud`)."""
    import modal

    app_name = os.environ.get("MODAL_APP_NAME", "clipu-cloud").strip() or "clipu-cloud"
    worker_cls = modal.Cls.from_name(app_name, "ClipuInteractiveWorker")
    return worker_cls().bake_clip.remote(payload)


def dispatch_modal_nle_kit(payload: dict[str, Any]) -> dict[str, Any]:
    """Dispatch GPU NLE kit generation to warmed Modal L4 interactive worker (`clipu-cloud`)."""
    import modal

    app_name = os.environ.get("MODAL_APP_NAME", "clipu-cloud").strip() or "clipu-cloud"
    worker_cls = modal.Cls.from_name(app_name, "ClipuInteractiveWorker")
    return worker_cls().build_nle_kit.remote(payload)
