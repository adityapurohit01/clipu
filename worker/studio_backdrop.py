"""Streaming 4-Layer Virtual Studio Compositor with Anti-Sticker Edge Light-Wrap & Film Grain."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import cv2
import numpy as np

from worker.look_presets import RoomGradeConfig


def _hex_to_bgr_float(hex_color: str) -> np.ndarray:
    raw = (hex_color or "#4A0E1B").strip().lstrip("#")
    if len(raw) != 6:
        return np.array([27.0, 14.0, 74.0], dtype=np.float32)
    r = float(int(raw[0:2], 16))
    g = float(int(raw[2:4], 16))
    b = float(int(raw[4:6], 16))
    return np.array([b, g, r], dtype=np.float32)


@lru_cache(maxsize=16)
def _build_virtual_studio_bg_cached(h: int, w: int, bg_hex: str, vignette: float) -> np.ndarray:
    base = _hex_to_bgr_float(bg_hex).reshape(1, 1, 3)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx - w * 0.5) / max(1.0, w * 0.5)
    ny = (yy - h * 0.42) / max(1.0, h * 0.58)
    dist2 = np.clip(nx * nx + ny * ny, 0.0, 2.0)
    vig = np.clip(1.12 - vignette * 0.65 * dist2, 0.25, 1.15)[:, :, None]
    out = np.clip(base * vig, 0.0, 255.0).astype(np.float32)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=8)
def _cached_grain_tile(h: int, w: int) -> np.ndarray:
    rng = np.random.default_rng(1337)
    tile = rng.normal(0.0, 140.0, size=(h + 64, w + 64, 1)).astype(np.float32)
    tile.setflags(write=False)
    return tile


def _build_virtual_studio_bg(h: int, w: int, bg_hex: str, vignette: float) -> np.ndarray:
    return _build_virtual_studio_bg_cached(h, w, bg_hex, round(float(vignette), 4))


def _normalize_alpha(alpha_matte: np.ndarray, h: int, w: int) -> np.ndarray:
    a = np.asarray(alpha_matte, dtype=np.float32)
    if a.ndim == 3:
        a = a[:, :, 0]
    if a.max() > 1.01:
        a = a / 255.0
    if a.shape != (h, w):
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(a, 0.0, 1.0)


def compose_4layer_studio_frame(
    rgb_frame: np.ndarray,
    alpha_matte: np.ndarray,
    room_cfg: RoomGradeConfig | dict[str, Any],
    midground_rgba: np.ndarray | None = None,
    *,
    frame_idx: int = 0,
    input_is_rgb: bool = False,
) -> np.ndarray:
    """Composite 4 layers: (1) Background/Studio -> (2) Midground RGBA -> (3) Subject w/ Edge Light-Wrap -> (4) Grain.

    Expects uint8 frame (H, W, 3) in BGR by default (or RGB when input_is_rgb=True) and returns uint8 in the same color order.
    """
    cfg = room_cfg if isinstance(room_cfg, RoomGradeConfig) else RoomGradeConfig.model_validate(room_cfg)
    frame = np.asarray(rgb_frame, dtype=np.float32)
    h, w = frame.shape[:2]
    if input_is_rgb:
        frame = frame[:, :, ::-1]  # process in BGR internally

    alpha = _normalize_alpha(alpha_matte, h, w)
    inv_alpha = 1.0 - alpha

    # Layer 1: Background (original, grade_tint with radial vignette, or seamless virtual_studio)
    if cfg.mode == "virtual_studio":
        bg = _build_virtual_studio_bg(h, w, cfg.studio_bg_hex, cfg.studio_vignette)
    elif cfg.mode == "grade_tint" and cfg.tint_strength > 0.0:
        tint = _hex_to_bgr_float(cfg.tint_hex).reshape(1, 1, 3)
        k = float(cfg.tint_strength)
        bg = frame * (1.0 - k) + tint * k
        # Subtle darkened studio edge falloff so subject pops cleanly
        vig_strength = max(0.18, float(cfg.studio_vignette or 0.25))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        dist2 = np.clip(((xx - w * 0.5) / max(1.0, w * 0.5)) ** 2 + ((yy - h * 0.44) / max(1.0, h * 0.56)) ** 2, 0.0, 2.0)
        vig_map = np.clip(1.04 - vig_strength * 0.24 * dist2, 0.65, 1.05)[:, :, None]
        bg = bg * vig_map
    else:
        bg = frame.copy()

    # Layer 1B: Behind-subject warm cutout aura / radial spotlight halo (OrionEdits Aurora depth)
    halo_str = float(getattr(cfg, "ambient_halo_strength", 0.0) or 0.0)
    if halo_str > 0.01 and cfg.mode != "original" and float(alpha.max()) > 0.05 and float(alpha.min()) < 0.95:
        qh, qw = max(16, h // 4), max(16, w // 4)
        small_a = cv2.resize(alpha, (qw, qh), interpolation=cv2.INTER_AREA)
        dil_a = cv2.dilate(small_a, np.ones((7, 7), dtype=np.float32))
        bloom_s = cv2.GaussianBlur(dil_a, (0, 0), sigmaX=16.0, sigmaY=16.0)
        bloom = cv2.resize(bloom_s, (w, h), interpolation=cv2.INTER_LINEAR)
        halo_bgr = _hex_to_bgr_float(getattr(cfg, "ambient_halo_hex", "#F5C451") or "#F5C451").reshape(1, 1, 3)
        halo_mask = np.clip(bloom * (1.0 - alpha * 0.42) * halo_str * 0.68, 0.0, 0.55)[:, :, None]
        bg = np.clip(bg * (1.0 - halo_mask * 0.28) + halo_bgr * halo_mask, 0.0, 255.0)

    # Optional warm grade on subject + bg
    if abs(cfg.warm_grade) > 1e-4:
        wg = float(cfg.warm_grade)
        frame[:, :, 2] = np.clip(frame[:, :, 2] * (1.0 + wg * 0.45), 0.0, 255.0)
        frame[:, :, 0] = np.clip(frame[:, :, 0] * (1.0 - wg * 0.25), 0.0, 255.0)

    # Layer 2: Midground behind-head RGBA plate over Layer 1 background
    if midground_rgba is not None:
        mg = np.asarray(midground_rgba, dtype=np.float32)
        if mg.shape[:2] != (h, w):
            mg = cv2.resize(mg, (w, h), interpolation=cv2.INTER_LINEAR)
        mg_bgr = mg[:, :, :3][:, :, ::-1]
        mg_a = np.clip(mg[:, :, 3:4] / 255.0, 0.0, 1.0)
        bg = bg * (1.0 - mg_a) + mg_bgr * mg_a

    # Anti-Sticker Edge Light-Wrap + thin tinted rim highlight (downsampled blur for >5x speed)
    fg = frame
    wrap_strength = float(cfg.edge_light_wrap or 0.0)
    if wrap_strength > 0.0 and cfg.mode != "original":
        hw_s, hh_s = max(16, w // 2), max(16, h // 2)
        small_inv = cv2.resize(inv_alpha, (hw_s, hh_s), interpolation=cv2.INTER_AREA)
        blurred_inv_s = cv2.GaussianBlur(small_inv, (0, 0), sigmaX=3.5, sigmaY=3.5)
        blurred_inv = cv2.resize(blurred_inv_s, (w, h), interpolation=cv2.INTER_LINEAR)
        wrap_mask = np.clip(blurred_inv * alpha * wrap_strength * 2.2, 0.0, 0.55)[:, :, None]
        small_bg = cv2.resize(bg, (hw_s, hh_s), interpolation=cv2.INTER_AREA)
        bg_glow_s = cv2.GaussianBlur(small_bg, (0, 0), sigmaX=4.5, sigmaY=4.5)
        bg_glow = cv2.resize(bg_glow_s, (w, h), interpolation=cv2.INTER_LINEAR)
        fg = fg * (1.0 - wrap_mask) + bg_glow * wrap_mask

    if cfg.rim_light_px > 0 and cfg.mode != "original":
        k_sz = max(3, int(cfg.rim_light_px) * 2 + 1)
        eroded = cv2.erode(alpha, np.ones((k_sz, k_sz), dtype=np.float32))
        rim_mask = np.clip((alpha - eroded) * 0.65, 0.0, 0.65)[:, :, None]
        rim_bgr = _hex_to_bgr_float(cfg.rim_light_hex).reshape(1, 1, 3)
        fg = fg * (1.0 - rim_mask) + rim_bgr * rim_mask

    # Layer 3: Composite foreground subject over background + midground
    a3 = alpha[:, :, None]
    comp = bg * (1.0 - a3) + fg * a3

    # Layer 4: Moving film grain (O(1) slice from precomputed normal tile)
    if cfg.film_grain > 0.001:
        tile = _cached_grain_tile(h, w)
        sx = (int(frame_idx) * 19) % 64
        sy = (int(frame_idx) * 29) % 64
        noise = tile[sy : sy + h, sx : sx + w] * float(cfg.film_grain)
        comp = comp + noise

    out = np.clip(comp, 0.0, 255.0).astype(np.uint8)
    if input_is_rgb:
        out = out[:, :, ::-1]
    return np.ascontiguousarray(out)


def compose_4layer_studio_tensor(
    rgb_tensor: Any,
    alpha_tensor: Any,
    room_cfg: RoomGradeConfig | dict[str, Any],
    midground_rgba_tensor: Any | None = None,
    *,
    frame_idx: int = 0,
) -> Any:
    """Optional PyTorch CUDA/CPU tensor path for modal_cuda 4-layer virtual studio compositing."""
    import torch
    import torch.nn.functional as F

    cfg = room_cfg if isinstance(room_cfg, RoomGradeConfig) else RoomGradeConfig.model_validate(room_cfg)
    # Expect (1, 3, H, W) float [0..1] RGB and (1, 1, H, W) float [0..1]
    _, _, h, w = rgb_tensor.shape
    device = rgb_tensor.device
    dtype = rgb_tensor.dtype

    alpha = torch.clamp(alpha_tensor, 0.0, 1.0)
    inv_alpha = 1.0 - alpha

    if cfg.mode == "virtual_studio":
        bgr = _hex_to_bgr_float(cfg.studio_bg_hex) / 255.0
        rgb_bg = torch.tensor([bgr[2], bgr[1], bgr[0]], device=device, dtype=dtype).view(1, 3, 1, 1)
        yy = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype).view(1, 1, h, 1)
        xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype).view(1, 1, 1, w)
        vig = torch.clamp(1.12 - cfg.studio_vignette * 0.65 * (xx * xx + yy * yy), 0.25, 1.15)
        bg = torch.clamp(rgb_bg * vig, 0.0, 1.0)
    elif cfg.mode == "grade_tint" and cfg.tint_strength > 0.0:
        bgr = _hex_to_bgr_float(cfg.tint_hex) / 255.0
        tint = torch.tensor([bgr[2], bgr[1], bgr[0]], device=device, dtype=dtype).view(1, 3, 1, 1)
        bg = rgb_tensor * (1.0 - cfg.tint_strength) + tint * cfg.tint_strength
    else:
        bg = rgb_tensor

    halo_str = float(getattr(cfg, "ambient_halo_strength", 0.0) or 0.0)
    if halo_str > 0.01 and cfg.mode != "original":
        halo_bgr = _hex_to_bgr_float(getattr(cfg, "ambient_halo_hex", "#F5C451") or "#F5C451") / 255.0
        halo_rgb = torch.tensor([halo_bgr[2], halo_bgr[1], halo_bgr[0]], device=device, dtype=dtype).view(1, 3, 1, 1)
        bloom = F.avg_pool2d(alpha, kernel_size=31, stride=1, padding=15)
        halo_mask = torch.clamp(bloom * (1.0 - alpha * 0.42) * halo_str * 0.65, 0.0, 0.55)
        bg = torch.clamp(bg * (1.0 - halo_mask * 0.28) + halo_rgb * halo_mask, 0.0, 1.0)

    if midground_rgba_tensor is not None:
        mg_rgb = midground_rgba_tensor[:, :3]
        mg_a = torch.clamp(midground_rgba_tensor[:, 3:4], 0.0, 1.0)
        bg = bg * (1.0 - mg_a) + mg_rgb * mg_a

    fg = rgb_tensor
    if cfg.edge_light_wrap > 0.0 and cfg.mode != "original":
        blur_inv = F.avg_pool2d(inv_alpha, kernel_size=15, stride=1, padding=7)
        wrap_mask = torch.clamp(blur_inv * alpha * cfg.edge_light_wrap * 2.2, 0.0, 0.55)
        bg_glow = F.avg_pool2d(bg, kernel_size=15, stride=1, padding=7)
        fg = fg * (1.0 - wrap_mask) + bg_glow * wrap_mask

    comp = bg * (1.0 - alpha) + fg * alpha
    if cfg.film_grain > 0.001:
        gen = torch.Generator(device=device)
        gen.manual_seed(1337 + int(frame_idx))
        noise = torch.randn((1, 1, h, w), generator=gen, device=device, dtype=dtype) * (cfg.film_grain * 0.55)
        comp = comp + noise
    return torch.clamp(comp, 0.0, 1.0)
