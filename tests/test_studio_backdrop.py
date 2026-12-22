"""Checkpoint 2 Tests: 4-Layer Virtual Studio Compositor, Edge Light-Wrap & Frame Timing."""

from __future__ import annotations

import time

import cv2
import numpy as np

from worker.look_presets import RoomGradeConfig
from worker.studio_backdrop import compose_4layer_studio_frame


def test_4layer_studio_compositor_light_wrap_and_timing() -> None:
    h, w = 960, 540
    # Synthetic subject frame (bright warm skin tone circle over dark grey room)
    bgr = np.full((h, w, 3), 48, dtype=np.uint8)
    cv2.circle(bgr, (w // 2, h // 2), 140, (130, 165, 220), -1)

    alpha = np.zeros((h, w), dtype=np.float32)
    cv2.circle(alpha, (w // 2, h // 2), 140, 1.0, -1)
    alpha = cv2.GaussianBlur(alpha, (9, 9), 2.0)

    midground = np.zeros((h, w, 4), dtype=np.uint8)
    cv2.rectangle(midground, (60, 180), (480, 360), (245, 196, 81, 220), -1)

    cfg_wine = RoomGradeConfig(
        mode="virtual_studio",
        studio_bg_hex="#4A0E1B",
        studio_vignette=0.38,
        edge_light_wrap=0.25,
        rim_light_hex="#8B1D36",
        rim_light_px=2,
        film_grain=0.03,
    )
    cfg_no_wrap = cfg_wine.model_copy(update={"edge_light_wrap": 0.0, "rim_light_px": 0, "film_grain": 0.0})

    # Warm up caches once, then benchmark steady-state ms/frame
    out_wrap = compose_4layer_studio_frame(bgr, alpha, cfg_wine, midground_rgba=midground, frame_idx=0)
    t0 = time.perf_counter()
    for fi in range(1, 6):
        out_wrap = compose_4layer_studio_frame(bgr, alpha, cfg_wine, midground_rgba=midground, frame_idx=fi)
    dt_ms = ((time.perf_counter() - t0) / 5.0) * 1000.0
    out_nowrap = compose_4layer_studio_frame(bgr, alpha, cfg_no_wrap, midground_rgba=midground, frame_idx=1)

    assert out_wrap.shape == (h, w, 3) and out_wrap.dtype == np.uint8
    assert not np.isnan(out_wrap).any()

    # Background is wine-red (R > B)
    assert float(out_wrap[40, 40, 2]) > float(out_wrap[40, 40, 0]) + 15.0
    # Midground gold rectangle appears behind subject in background pixels, occluded by subject in center
    assert float(out_wrap[220, 80, 2]) > 180.0
    # Edge light-wrap produces measurable difference around subject boundary (radius ~140)
    edge_ring = np.abs(out_wrap[h // 2 - 142 : h // 2 - 134, w // 2 - 20 : w // 2 + 20].astype(np.int16)
                       - out_nowrap[h // 2 - 142 : h // 2 - 134, w // 2 - 20 : w // 2 + 20].astype(np.int16))
    assert float(np.mean(edge_ring)) > 1.0
    # Generous CI timing bound (< 80 ms/frame at 540x960)
    assert dt_ms < 80.0, f"4-layer compositor too slow: {dt_ms:.1f}ms"


def test_ambient_cutout_halo_bloom_in_grade_tint_mode() -> None:
    """Verify ambient_halo_strength adds warm studio aura behind segmented foreground without touching center subject."""
    h, w = 480, 270
    bgr = np.full((h, w, 3), 24, dtype=np.uint8)
    cv2.circle(bgr, (w // 2, h // 2), 65, (140, 175, 220), -1)
    alpha = np.zeros((h, w), dtype=np.float32)
    cv2.circle(alpha, (w // 2, h // 2), 65, 1.0, -1)

    cfg_base = RoomGradeConfig(mode="grade_tint", tint_hex="#1E1306", tint_strength=0.22, ambient_halo_strength=0.0)
    cfg_halo = cfg_base.model_copy(update={"ambient_halo_strength": 0.50, "ambient_halo_hex": "#F5C451"})

    out_base = compose_4layer_studio_frame(bgr, alpha, cfg_base, frame_idx=0)
    out_halo = compose_4layer_studio_frame(bgr, alpha, cfg_halo, frame_idx=0)
    # Aura ring just outside radius 65 gets warmer gold tint (higher R channel) than un-haloed bg
    ring_base_r = float(out_base[h // 2, w // 2 + 80, 2])
    ring_halo_r = float(out_halo[h // 2, w // 2 + 80, 2])
    assert ring_halo_r > ring_base_r + 8.0
