"""Commercial-safe pluggable portrait matting backends (MIT BiRefNet GPU + Apache-2.0 MODNet local)."""

from __future__ import annotations

import logging
import os
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from backend.config import Settings, get_settings
from worker.hardware import HardwareProfile, detect_hardware_profile
from worker.manifest import DepthHeroBeat

logger = logging.getLogger(__name__)

_MATTING_SESSION_LOCK = threading.Lock()
_MATTING_SINGLETONS: dict[tuple[str, str, str], "MattingBackend"] = {}
_MATTING_SEMAPHORES: dict[int, threading.Semaphore] = {}

# Strictly reject non-commercial / GPL matting or depth models
DISALLOWED_MATTING_MODELS: tuple[str, ...] = (
    "rvm",
    "robustvideomatting",
    "robust_video_matting",
    "matanyone",
    "bria",
    "rmbg",
    "briaai",
    "scrfd",
    "depth-anything-v2-large",
    "depth_anything_v2_large",
    "depth-anything-v2-base",
    "depth_anything_v2_base",
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def assert_commercial_safe_model(model_identifier: str) -> None:
    low = (model_identifier or "").strip().lower()
    for blocked in DISALLOWED_MATTING_MODELS:
        if blocked in low:
            raise ValueError(
                f"Disallowed non-commercial/GPL matting model {model_identifier!r}. "
                "Clipu permits only MIT (BiRefNet) or Apache-2.0 (MODNet) weights."
            )


@dataclass
class MattingResult:
    succeeded: bool
    backend_name: str
    license_name: str
    total_frames: int
    frames_inferred: int
    alphas: list[np.ndarray | None] = field(default_factory=list)
    active_frame_indices: list[int] = field(default_factory=list)
    reason: str = ""


class MattingBackend(ABC):
    """Abstract commercial-safe portrait matting backend."""

    backend_name: str = "MattingBackend"
    license_name: str = "MIT"
    model_id: str = ""
    input_size: tuple[int, int] = (512, 512)

    @abstractmethod
    def is_available(self) -> bool: ...

    @abstractmethod
    def predict_alpha(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Predict raw float32 [0, 1] alpha probability matte at model output resolution."""
        ...

    def predict_burst(self, frames_bgr: list[np.ndarray]) -> list[np.ndarray]:
        return [self.predict_alpha(f) for f in frames_bgr]


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits.astype(np.float32), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class BiRefNetBackend(MattingBackend):
    """MIT-licensed Cloud NVIDIA GPU tiered matting backend.

    Tier A (`selective_burst` Hero Words): ZhengPeng7/BiRefNet-matting (1024x1024, N=1 every frame).
    Tier B (`full_clip` Full Behind): ZhengPeng7/BiRefNet_lite-matting (768/1024, Adaptive N=2 + NeuFlow+FGF).
    Supports PyTorch FP16 HuggingFace weights in VRAM as primary, plus optional ONNX Runtime fallback.
    """

    backend_name = "BiRefNetBackend"
    license_name = "MIT"

    def __init__(
        self,
        *,
        depth_mode: str = "selective_burst",
        model_cache_dir: Path | None = None,
        onnx_providers: Sequence[str] | None = None,
        model_path: Path | None = None,
        lite_input_size: int | None = None,
        use_torch_compile: bool | None = None,
        torch_model_override: Any | None = None,
    ) -> None:
        self.depth_mode = depth_mode or "selective_burst"
        self.is_lite_tier = self.depth_mode == "full_clip"
        self.tier_skip_n = 2 if self.is_lite_tier else 1

        env_lite_sz = int(os.environ.get("BIREFNET_LITE_SIZE", "1024") or 1024)
        sz_lite = max(512, min(1024, int(lite_input_size or env_lite_sz)))
        self.input_size = (sz_lite, sz_lite) if self.is_lite_tier else (1024, 1024)
        self.model_id = (
            "ZhengPeng7/BiRefNet_lite-matting"
            if self.is_lite_tier
            else "ZhengPeng7/BiRefNet-matting"
        )
        assert_commercial_safe_model(self.model_id)

        cache_root = model_cache_dir or get_settings().model_cache_dir
        self.cache_dir = Path(cache_root) / "birefnet"
        self.hf_local_dir = self.cache_dir / (
            "BiRefNet_lite-matting" if self.is_lite_tier else "BiRefNet-matting"
        )
        self.providers = list(onnx_providers or ["CUDAExecutionProvider", "CPUExecutionProvider"])
        default_file = "birefnet_lite_matting.onnx" if self.is_lite_tier else "birefnet_matting.onnx"
        self.model_path = Path(model_path) if model_path is not None else (self.cache_dir / default_file)
        self.use_torch_compile = (
            bool(use_torch_compile)
            if use_torch_compile is not None
            else os.environ.get("BIREFNET_TORCH_COMPILE", "").strip().lower() in {"1", "true", "yes"}
        )
        self._session: Any = None
        self._torch_model: Any = torch_model_override

    @property
    def supports_gpu_vram(self) -> bool:
        return self._torch_model is not None or self.hf_local_dir.is_dir() or "CUDAExecutionProvider" in self.providers

    def is_available(self) -> bool:
        if self._torch_model is not None:
            return True
        if self.hf_local_dir.is_dir() and any(self.hf_local_dir.glob("*.safetensors")):
            return True
        if self.model_path.is_file() and self.model_path.stat().st_size > 10_000:
            return True
        try:
            import torch

            if torch.cuda.is_available():
                return True
        except Exception:
            pass
        return False

    def _get_torch_model(self) -> Any:
        if self._torch_model is not None:
            return self._torch_model
        with _MATTING_SESSION_LOCK:
            if self._torch_model is not None:
                return self._torch_model
            import torch
            from transformers import AutoModelForImageSegmentation

            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device == "cuda" else torch.float32
            src = str(self.hf_local_dir) if self.hf_local_dir.is_dir() else self.model_id
            model = AutoModelForImageSegmentation.from_pretrained(
                src,
                trust_remote_code=True,
                cache_dir=str(self.cache_dir),
            )
            model.to(device=device, dtype=dtype).eval()
            if self.use_torch_compile and device == "cuda" and hasattr(torch, "compile"):
                try:
                    model = torch.compile(model, mode="reduce-overhead")
                except Exception as exc:
                    logger.debug("BiRefNet torch.compile skipped (%s)", exc)
            self._torch_model = model
            return self._torch_model

    def _get_session(self) -> Any:
        if self._session is not None:
            return self._session
        with _MATTING_SESSION_LOCK:
            if self._session is not None:
                return self._session
            if not (self.model_path.is_file() and self.model_path.stat().st_size > 10_000):
                raise FileNotFoundError(
                    f"BiRefNet ONNX weights not found at {self.model_path}; download or mount MODEL_CACHE_DIR"
                )
            import onnxruntime as ort

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            sess_opts = ort.SessionOptions()
            providers = list(self.providers)
            if "CUDAExecutionProvider" in providers and "TensorrtExecutionProvider" in ort.get_available_providers():
                trt_opts = {
                    "trt_fp16_enable": True,
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": str(self.cache_dir / "trt_cache"),
                }
                providers = [("TensorrtExecutionProvider", trt_opts), *providers]
            self._session = ort.InferenceSession(str(self.model_path), sess_options=sess_opts, providers=providers)
            return self._session

    @staticmethod
    def preprocess(frame_bgr: np.ndarray, input_size: tuple[int, int] = (1024, 1024)) -> np.ndarray:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, input_size, interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        normed = (resized - IMAGENET_MEAN) / IMAGENET_STD
        nchw = np.transpose(normed, (2, 0, 1))[None, ...]
        return np.ascontiguousarray(nchw, dtype=np.float32)

    @staticmethod
    def postprocess(raw_output: np.ndarray) -> np.ndarray:
        arr = np.squeeze(np.asarray(raw_output, dtype=np.float32))
        if arr.ndim > 2:
            arr = arr[0]
        if float(arr.min()) < -0.05 or float(arr.max()) > 1.05:
            arr = _sigmoid(arr)
        return np.clip(arr, 0.0, 1.0).astype(np.float32)

    def predict_alpha_gpu(self, rgb_full_tensor: Any) -> Any:
        """Predict [0, 1] alpha directly in VRAM: input (B, 3, H, W) [0..1] -> output (B, 1, H, W)."""
        import torch
        import torch.nn.functional as F

        _b, _c, out_h, out_w = rgb_full_tensor.shape
        if self._torch_model is not None or not self.model_path.is_file():
            model = self._get_torch_model()
            device = next(model.parameters()).device if any(True for _ in model.parameters()) else rgb_full_tensor.device
            dtype = next(model.parameters()).dtype if any(True for _ in model.parameters()) else rgb_full_tensor.dtype
            mean_t = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=dtype).view(1, 3, 1, 1)
            std_t = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=dtype).view(1, 3, 1, 1)
            resized = F.interpolate(
                rgb_full_tensor.to(device=device, dtype=dtype),
                size=(self.input_size[1], self.input_size[0]),
                mode="bilinear",
                align_corners=False,
            )
            normed = (resized - mean_t) / std_t
            with torch.inference_mode():
                preds = model(normed)
                if isinstance(preds, (list, tuple)):
                    logits = preds[-1]
                elif hasattr(preds, "logits"):
                    logits = preds.logits
                else:
                    logits = preds
                if logits.ndim == 3:
                    logits = logits.unsqueeze(1)
                prob = logits.float().sigmoid() if (logits.min() < -0.05 or logits.max() > 1.05) else logits.float()
                up = F.interpolate(prob, size=(out_h, out_w), mode="bilinear", align_corners=False)
                return torch.clamp(up, 0.0, 1.0).to(dtype=rgb_full_tensor.dtype)

        # Fallback: run ONNX session and upload back to target device
        rgb_np = (rgb_full_tensor[0].detach().float().clamp(0.0, 1.0).cpu().numpy().transpose(1, 2, 0) * 255.0).astype(np.uint8)
        bgr_np = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
        alpha_np = self.predict_alpha(bgr_np)
        t = torch.from_numpy(alpha_np).to(device=rgb_full_tensor.device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        return F.interpolate(t, size=(out_h, out_w), mode="bilinear", align_corners=False).to(dtype=rgb_full_tensor.dtype)

    def predict_alpha(self, frame_bgr: np.ndarray) -> np.ndarray:
        if self._torch_model is not None or not self.model_path.is_file():
            try:
                import torch

                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                device = "cuda" if torch.cuda.is_available() else "cpu"
                dtype = torch.float16 if device == "cuda" else torch.float32
                t = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(device=device, dtype=dtype)
                alpha_t = self.predict_alpha_gpu(t)
                return np.clip(alpha_t[0, 0].float().cpu().numpy(), 0.0, 1.0).astype(np.float32)
            except Exception as exc:
                if not self.model_path.is_file():
                    raise
                logger.debug("BiRefNet PyTorch fallback to ONNX (%s)", exc)

        sess = self._get_session()
        inp_name = sess.get_inputs()[0].name
        tensor = self.preprocess(frame_bgr, self.input_size)
        outputs = sess.run(None, {inp_name: tensor})
        return self.postprocess(outputs[-1])


class MODNetBackend(MattingBackend):
    """Apache-2.0 Local Windows 11 DirectML / CPU portrait matting backend (512x512 ONNX)."""

    backend_name = "MODNetBackend"
    license_name = "Apache-2.0"

    def __init__(
        self,
        *,
        models_dir: Path | None = None,
        onnx_providers: Sequence[str] | None = None,
        model_path: Path | None = None,
    ) -> None:
        self.input_size = (512, 512)
        self.model_id = "ZHKKKe/MODNet-photographic-portrait-onnx"
        assert_commercial_safe_model(self.model_id)
        base_dir = Path(models_dir or get_settings().models_dir)
        self.providers = list(onnx_providers or ["DmlExecutionProvider", "CPUExecutionProvider"])
        self.model_path = Path(model_path) if model_path is not None else (base_dir / "modnet_photographic_portrait_matting.onnx")
        self._session: Any = None

    def is_available(self) -> bool:
        return self.model_path.is_file() and self.model_path.stat().st_size > 10_000

    def _get_session(self) -> Any:
        if self._session is not None:
            return self._session
        with _MATTING_SESSION_LOCK:
            if self._session is not None:
                return self._session
            if not self.is_available():
                raise FileNotFoundError(
                    f"MODNet ONNX weights not found at {self.model_path}; run scripts/download_models.py"
                )
            import onnxruntime as ort

            avail = set(ort.get_available_providers())
            filtered = [p for p in self.providers if p in avail] or ["CPUExecutionProvider"]
            self._session = ort.InferenceSession(str(self.model_path), providers=filtered)
            return self._session

    @staticmethod
    def preprocess(frame_bgr: np.ndarray, input_size: tuple[int, int] = (512, 512)) -> np.ndarray:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, input_size, interpolation=cv2.INTER_AREA).astype(np.float32)
        normed = (resized - 127.5) / 127.5
        nchw = np.transpose(normed, (2, 0, 1))[None, ...]
        return np.ascontiguousarray(nchw, dtype=np.float32)

    @staticmethod
    def postprocess(raw_output: np.ndarray) -> np.ndarray:
        arr = np.squeeze(np.asarray(raw_output, dtype=np.float32))
        if arr.ndim > 2:
            arr = arr[0]
        return np.clip(arr, 0.0, 1.0).astype(np.float32)

    def predict_alpha(self, frame_bgr: np.ndarray) -> np.ndarray:
        sess = self._get_session()
        inp_name = sess.get_inputs()[0].name
        tensor = self.preprocess(frame_bgr, self.input_size)
        outputs = sess.run(None, {inp_name: tensor})
        return self.postprocess(outputs[0])


def select_matting_backend(
    hw: HardwareProfile | None = None,
    settings: Settings | None = None,
    depth_mode: str = "selective_burst",
) -> MattingBackend:
    """Select commercial-safe BiRefNetBackend (CUDA GPU) or MODNetBackend (Windows DirectML / CPU)."""
    cfg = settings or get_settings()
    profile = hw or detect_hardware_profile(cfg)
    if profile.matting_backend == "BiRefNetBackend" or profile.cuda_available or "CUDAExecutionProvider" in profile.onnx_providers:
        return BiRefNetBackend(
            depth_mode=depth_mode,
            model_cache_dir=cfg.model_cache_dir,
            onnx_providers=profile.onnx_providers,
        )
    return MODNetBackend(
        models_dir=cfg.models_dir,
        onnx_providers=profile.onnx_providers,
    )


def get_matting_backend(
    hw: HardwareProfile | None = None,
    settings: Settings | None = None,
    depth_mode: str = "selective_burst",
) -> MattingBackend:
    """Thread-safe singleton accessor so concurrent clip workers never duplicate ONNX/TRT weights in RAM/VRAM."""
    cfg = settings or get_settings()
    profile = hw or detect_hardware_profile(cfg)
    key = (
        profile.matting_backend,
        depth_mode or "selective_burst",
        str(cfg.models_dir.resolve()),
    )
    existing = _MATTING_SINGLETONS.get(key)
    if existing is not None:
        return existing
    with _MATTING_SESSION_LOCK:
        existing = _MATTING_SINGLETONS.get(key)
        if existing is not None:
            return existing
        backend = select_matting_backend(hw=profile, settings=cfg, depth_mode=depth_mode)
        _MATTING_SINGLETONS[key] = backend
        return backend


def clear_matting_singletons() -> None:
    with _MATTING_SESSION_LOCK:
        _MATTING_SINGLETONS.clear()


def get_matting_semaphore(hw: HardwareProfile | None = None) -> threading.Semaphore:
    """Bound concurrent matting inference (max=1 on Windows 16GB/CPU/DirectML, max=2 on >=20GB L4 CUDA)."""
    profile = hw or detect_hardware_profile()
    cap = 2 if (profile.cuda_available and profile.cuda_vram_mb >= 20000) else 1
    with _MATTING_SESSION_LOCK:
        sem = _MATTING_SEMAPHORES.get(cap)
        if sem is None:
            sem = threading.Semaphore(cap)
            _MATTING_SEMAPHORES[cap] = sem
        return sem


def compute_active_beat_frame_indices(
    total_frames: int,
    fps: float,
    depth_hero_beats: Sequence[DepthHeroBeat],
    depth_mode: str = "selective_burst",
) -> list[int]:
    """Return frame indices requiring matting inference (strictly inside beats unless full_clip)."""
    if total_frames <= 0:
        return []
    if depth_mode == "full_clip":
        return list(range(total_frames))
    if not depth_hero_beats:
        return []

    safe_fps = max(1.0, float(fps or 30.0))
    active: set[int] = set()
    for beat in depth_hero_beats:
        if beat.promote_to_front or beat.end_sec <= beat.start_sec:
            continue
        f_start = max(0, int(np.floor(beat.start_sec * safe_fps)))
        f_end = min(total_frames - 1, int(np.ceil(beat.end_sec * safe_fps)))
        for idx in range(f_start, f_end + 1):
            active.add(idx)
    return sorted(active)


def run_selective_matting(
    frames_bgr: Sequence[np.ndarray],
    fps: float,
    depth_hero_beats: Sequence[DepthHeroBeat],
    backend: MattingBackend,
    depth_mode: str = "selective_burst",
    hw: HardwareProfile | None = None,
) -> MattingResult:
    """Run matting inference ONLY on frames inside depth_hero_beats (unless depth_mode=='full_clip')."""
    total = len(frames_bgr)
    active_indices = compute_active_beat_frame_indices(
        total_frames=total,
        fps=fps,
        depth_hero_beats=depth_hero_beats,
        depth_mode=depth_mode,
    )
    if not active_indices:
        return MattingResult(
            succeeded=False,
            backend_name=backend.backend_name,
            license_name=backend.license_name,
            total_frames=total,
            frames_inferred=0,
            alphas=[None] * total,
            active_frame_indices=[],
            reason="no_active_hero_beats",
        )

    alphas: list[np.ndarray | None] = [None] * total
    inferred_count = 0
    sem = get_matting_semaphore(hw)
    try:
        with sem:
            for idx in active_indices:
                raw_alpha = backend.predict_alpha(frames_bgr[idx])
                alphas[idx] = np.clip(np.asarray(raw_alpha, dtype=np.float32), 0.0, 1.0)
                inferred_count += 1
        return MattingResult(
            succeeded=True,
            backend_name=backend.backend_name,
            license_name=backend.license_name,
            total_frames=total,
            frames_inferred=inferred_count,
            alphas=alphas,
            active_frame_indices=active_indices,
            reason="ok",
        )
    except Exception as exc:
        logger.warning(
            "Portrait matting failed with %s (%s); gracefully degrading clip to foreground captions",
            backend.backend_name,
            exc,
        )
        return MattingResult(
            succeeded=False,
            backend_name=backend.backend_name,
            license_name=backend.license_name,
            total_frames=total,
            frames_inferred=inferred_count,
            alphas=[None] * total,
            active_frame_indices=[],
            reason=str(exc),
        )


def render_single_depth_preview_frame(
    frame_bgr: np.ndarray,
    *,
    hero_text: str,
    template_id: str = "eclipse_depth",
    backend: MattingBackend | None = None,
    settings: Settings | None = None,
) -> tuple[bytes, bool]:
    """Composite a 1-frame 540x960 depth behind-speaker preview JPEG for Free users before upgrading."""
    from PIL import Image, ImageDraw, ImageFont

    from worker.templates import get_template

    cfg = settings or get_settings()
    tpl = get_template(template_id)
    out_w, out_h = 540, 960
    sh, sw = frame_bgr.shape[:2]
    target_ratio = out_w / out_h
    src_ratio = sw / max(1, sh)
    if src_ratio > target_ratio:
        crop_w = int(round(sh * target_ratio))
        x0 = max(0, (sw - crop_w) // 2)
        cropped = frame_bgr[:, x0 : x0 + crop_w]
    else:
        crop_h = int(round(sw / target_ratio))
        y0 = max(0, (sh - crop_h) // 2)
        cropped = frame_bgr[y0 : y0 + crop_h, :]
    portrait_bgr = cv2.resize(cropped, (out_w, out_h), interpolation=cv2.INTER_AREA)

    chosen = backend or select_matting_backend(settings=cfg, depth_mode="selective_burst")
    used_real = False
    if backend is not None or chosen.is_available():
        try:
            raw_alpha = chosen.predict_alpha(portrait_bgr)
            alpha = cv2.resize(
                np.clip(np.asarray(raw_alpha, dtype=np.float32), 0.0, 1.0),
                (out_w, out_h),
                interpolation=cv2.INTER_LINEAR,
            )
            used_real = True
        except Exception as exc:
            logger.warning("Single-frame depth preview matte fallback (%s)", exc)
            alpha = np.zeros((out_h, out_w), dtype=np.float32)
    else:
        alpha = np.zeros((out_h, out_w), dtype=np.float32)

    if not used_real:
        # Clean centered portrait silhouette approximation when offline weights aren't cached yet
        cv2.ellipse(alpha, (out_w // 2, int(out_h * 0.60)), (int(out_w * 0.25), int(out_h * 0.36)), 0, 0, 360, 1.0, -1)
        alpha = cv2.GaussianBlur(alpha, (21, 21), 6.0)

    # Render bold hero word onto background frame using bundled OFL/Apache font
    bg_rgb = cv2.cvtColor(portrait_bgr, cv2.COLOR_BGR2RGB)
    pil_bg = Image.fromarray(bg_rgb)
    draw = ImageDraw.Draw(pil_bg)
    font_path = cfg.assets_fonts_dir / (
        "Anton-Regular.ttf" if tpl.template_id == "eclipse_depth" else "BebasNeue-Regular.ttf"
    )
    try:
        font = ImageFont.truetype(str(font_path), 118) if font_path.exists() else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()

    txt = (hero_text or "8 MONTHS").strip().upper()[:24]
    hero_hex = tpl.depth.hero_colors_hex[0] if tpl.depth else "#FEF08A"
    bbox = draw.textbbox((0, 0), txt, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = max(20, (out_w - tw) // 2)
    ty = max(120, int(out_h * 0.27) - th // 2)
    draw.text((tx + 2, ty + 3), txt, font=font, fill="#000000")
    draw.text((tx, ty), txt, font=font, fill=hero_hex)

    bg_with_text = np.asarray(pil_bg, dtype=np.float32)
    fg_rgb = bg_rgb.astype(np.float32)
    a3 = alpha[..., None]
    comp = np.clip(bg_with_text * (1.0 - a3) + fg_rgb * a3, 0, 255).astype(np.uint8)
    comp_bgr = cv2.cvtColor(comp, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", comp_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("Failed to encode depth preview JPEG")
    return encoded.tobytes(), used_real
