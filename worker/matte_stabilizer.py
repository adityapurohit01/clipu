"""5-Stage Portrait Matte Temporal Stabilizer & Occlusion Readability Guard."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from worker.manifest import DepthHeroBeat, ShotSpec

logger = logging.getLogger(__name__)

FLOW_DOWNSCALE_WIDTH = 540
FLOW_DOWNSCALE_HEIGHT = 960


@dataclass
class StabilizerResult:
    mattes_uint8: list[np.ndarray]  # Per-frame (H, W) uint8 full-range 0..255
    shot_cut_resets: int
    adjusted_beats: list[DepthHeroBeat]


def fast_guided_filter(
    guide_bgr: np.ndarray,
    src_alpha: np.ndarray,
    radius: int = 4,
    eps: float = 1e-4,
    subsample: int = 2,
) -> np.ndarray:
    """Edge-aware upsampling/refinement using cv2.ximgproc.guidedFilter or pure-OpenCV box-filter fallback."""
    guide_f = guide_bgr.astype(np.float32) / 255.0
    src_f = src_alpha.astype(np.float32)
    if src_f.shape[:2] != guide_f.shape[:2]:
        src_f = cv2.resize(src_f, (guide_f.shape[1], guide_f.shape[0]), interpolation=cv2.INTER_LINEAR)

    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "guidedFilter"):
        try:
            out = cv2.ximgproc.guidedFilter(guide=guide_f, src=src_f, radius=radius, eps=eps)
            return np.clip(out, 0.0, 1.0).astype(np.float32)
        except Exception:
            pass

    # Pure-OpenCV Fast Box-Filter Guided Filter (grayscale luminance guide for speed + RAM safety)
    gray = cv2.cvtColor(guide_f, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    s = max(1, int(subsample))
    small_w = max(8, w // s)
    small_h = max(8, h // s)
    sub_i = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
    sub_p = cv2.resize(src_f, (small_w, small_h), interpolation=cv2.INTER_AREA)

    k = max(3, (2 * max(1, radius // s)) + 1)
    ksize = (k, k)
    mean_i = cv2.boxFilter(sub_i, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(sub_p, cv2.CV_32F, ksize)
    mean_ii = cv2.boxFilter(sub_i * sub_i, cv2.CV_32F, ksize)
    mean_ip = cv2.boxFilter(sub_i * sub_p, cv2.CV_32F, ksize)

    var_i = mean_ii - mean_i * mean_i
    cov_ip = mean_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)

    up_a = cv2.resize(mean_a, (w, h), interpolation=cv2.INTER_LINEAR)
    up_b = cv2.resize(mean_b, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(up_a * gray + up_b, 0.0, 1.0).astype(np.float32)


def is_hard_shot_cut(
    prev_small_bgr: np.ndarray,
    curr_small_bgr: np.ndarray,
    mad_thresh: float = 0.18,
    hist_thresh: float = 0.35,
) -> bool:
    """Detect shot cuts using MAD + Bhattacharyya grayscale histogram distance."""
    prev_gray = cv2.cvtColor(prev_small_bgr, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_small_bgr, cv2.COLOR_BGR2GRAY)
    mad = float(np.mean(np.abs(curr_gray.astype(np.float32) - prev_gray.astype(np.float32))) / 255.0)
    if mad >= mad_thresh:
        return True
    h1 = cv2.calcHist([prev_gray], [0], None, [32], [0, 256])
    h2 = cv2.calcHist([curr_gray], [0], None, [32], [0, 256])
    cv2.normalize(h1, h1)
    cv2.normalize(h2, h2)
    bhatt = float(cv2.compareHist(h1, h2, cv2.HISTCMP_BHATTACHARYYA))
    return bhatt >= hist_thresh


def resolve_dis_flow_size(frame_w: int, frame_h: int) -> tuple[int, int]:
    """Return bounded 540x960 target resolution for CPU DIS optical flow."""
    if frame_w <= 0 or frame_h <= 0:
        return (FLOW_DOWNSCALE_WIDTH, FLOW_DOWNSCALE_HEIGHT)
    scale = min(
        1.0,
        FLOW_DOWNSCALE_WIDTH / float(frame_w),
        FLOW_DOWNSCALE_HEIGHT / float(frame_h),
    )
    if frame_w >= 1080 and frame_h >= 1920:
        return (FLOW_DOWNSCALE_WIDTH, FLOW_DOWNSCALE_HEIGHT)
    return (max(16, int(round(frame_w * scale))), max(16, int(round(frame_h * scale))))


def compute_scaled_dis_flow(
    prev_frame: np.ndarray,
    curr_frame: np.ndarray,
    flow_engine: Any,
    flow_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Compute DIS optical flow at reduced (540x960) resolution and scale vectors back to input resolution."""
    prev_gray = (
        cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        if prev_frame.ndim == 3
        else prev_frame
    )
    curr_gray = (
        cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
        if curr_frame.ndim == 3
        else curr_frame
    )
    full_h, full_w = prev_gray.shape[:2]
    target_w, target_h = flow_size or resolve_dis_flow_size(full_w, full_h)
    if (full_w, full_h) != (target_w, target_h):
        prev_small = cv2.resize(prev_gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
        curr_small = cv2.resize(curr_gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
    else:
        prev_small = prev_gray
        curr_small = curr_gray

    small_h, small_w = prev_small.shape[:2]
    flow_small = flow_engine.calc(prev_small, curr_small, None)
    if (small_w, small_h) == (full_w, full_h):
        return flow_small.astype(np.float32)

    flow_full = cv2.resize(flow_small, (full_w, full_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    flow_full[..., 0] *= float(full_w) / max(1, small_w)
    flow_full[..., 1] *= float(full_h) / max(1, small_h)
    return flow_full


def _warp_alpha_by_flow(
    prev_alpha: np.ndarray,
    prev_gray_small: np.ndarray,
    curr_gray_small: np.ndarray,
    flow_engine: Any,
    flow_size: tuple[int, int] = (FLOW_DOWNSCALE_WIDTH, FLOW_DOWNSCALE_HEIGHT),
) -> tuple[np.ndarray, np.ndarray]:
    """Warp prev_alpha using 540x960 DISOpticalFlow and return (warped_alpha, normalized_motion_weight)."""
    sh, sw = prev_gray_small.shape[:2]
    tw = min(sw, max(16, int(flow_size[0])))
    th = min(sh, max(16, int(flow_size[1])))
    if (sw, sh) != (tw, th):
        prev_in = cv2.resize(prev_gray_small, (tw, th), interpolation=cv2.INTER_AREA)
        curr_in = cv2.resize(curr_gray_small, (tw, th), interpolation=cv2.INTER_AREA)
    else:
        prev_in = prev_gray_small
        curr_in = curr_gray_small

    flow_small = flow_engine.calc(prev_in, curr_in, None)
    mh, mw = prev_alpha.shape[:2]
    esh, esw = prev_in.shape[:2]

    flow_full = cv2.resize(flow_small, (mw, mh), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    flow_full[..., 0] *= float(mw) / max(1, esw)
    flow_full[..., 1] *= float(mh) / max(1, esh)

    grid_x, grid_y = np.meshgrid(
        np.arange(mw, dtype=np.float32),
        np.arange(mh, dtype=np.float32),
    )
    map_x = grid_x - flow_full[..., 0]
    map_y = grid_y - flow_full[..., 1]
    warped = cv2.remap(
        prev_alpha.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    mag = np.sqrt(flow_full[..., 0] ** 2 + flow_full[..., 1] ** 2)
    # Static regions hold stronger EMA memory (w=0.45); fast-moving hands trust raw frame more (w->0.92)
    blend_w = np.clip(0.45 + 0.47 * (mag / 6.0), 0.45, 0.92).astype(np.float32)
    return np.clip(warped, 0.0, 1.0), blend_w


def _apply_choke_feather_fullrange(
    alpha_f: np.ndarray,
    choke_px: int = 0,
    feather_px: float = 1.5,
) -> np.ndarray:
    """Apply choke/dilate, Gaussian feather, noise clamp (<0.04->0, >0.96->1), and 0..255 uint8 remap."""
    out = np.clip(alpha_f, 0.0, 1.0).astype(np.float32)
    if choke_px != 0:
        k = abs(int(choke_px)) * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        if choke_px > 0:
            out = cv2.dilate(out, kernel, iterations=1)
        else:
            out = cv2.erode(out, kernel, iterations=1)

    if feather_px > 0.05:
        out = cv2.GaussianBlur(out, (0, 0), sigmaX=float(feather_px), sigmaY=float(feather_px))

    # Clamp residual matte background/foreground noise & map strictly to full-range 0..255
    remapped = np.where(
        out < 0.04,
        0.0,
        np.where(out > 0.96, 1.0, (out - 0.04) / 0.92),
    )
    return np.clip(np.round(remapped * 255.0), 0, 255).astype(np.uint8)


def evaluate_hero_beats_from_strip_lookup(
    beats: Sequence[DepthHeroBeat],
    fps: float,
    strip_lookup: Any,
    candidate_indices_for_span: Any,
    *,
    frame_w: int = 1080,
    frame_h: int = 1920,
    hero_band_h: int = 210,
    hero_y_min: int = 205,
    hero_y_max: int = 780,
) -> list[DepthHeroBeat]:
    """Shared Stage 5 Occlusion Readability Guard over each beat's glyph bounding box [tx0..tx1, gy0..gy1]."""
    if not beats:
        return []

    safe_fps = max(1.0, float(fps or 30.0))
    default_center_y = (hero_y_min + hero_y_max) // 2
    glyph_half_h = max(44, min(56, hero_band_h // 4))

    def _box_overlap_for_beat(indices: list[int], cy: int, text: str) -> tuple[float, float, float]:
        gy0 = max(0, cy - glyph_half_h)
        gy1 = min(frame_h, cy + glyph_half_h)
        if gy1 <= gy0 or not indices:
            return 0.0, 0.0, 0.0
        est_w = max(560, min(768, int(round(len((text or "").strip()) * 58))))
        tx0 = max(40, (frame_w - est_w) // 2)
        tx1 = min(frame_w - 40, tx0 + est_w)
        ratios: list[float] = []
        top_ratios: list[float] = []
        peak_col_win_ratios: list[float] = []
        top_h = max(14, int(round((gy1 - gy0) * 0.48)))
        for idx in indices:
            res = strip_lookup(idx, gy0, gy1, tx0, tx1)
            if res is None or res.size == 0:
                continue
            fg = (res > 127).astype(np.float32)
            ratios.append(float(np.mean(fg)))
            top_slice = fg[: min(top_h, fg.shape[0]), :]
            top_ratios.append(float(np.mean(top_slice)))
            # Column-wise top-65% vertical occlusion averaged over any 25% horizontal word window:
            # catches cases where the upper legible body of a whole word (e.g. "PANKHE") is buried behind the head.
            top_legible = fg[: max(12, int(round(fg.shape[0] * 0.65))), :]
            col_occ = np.mean(top_legible, axis=0)
            win = max(1, min(col_occ.size, col_occ.size // 4))
            if col_occ.size >= win and win > 1:
                csum = np.cumsum(np.insert(col_occ, 0, 0.0))
                win_means = (csum[win:] - csum[:-win]) / float(win)
                peak_col_win_ratios.append(float(np.max(win_means)))
            else:
                peak_col_win_ratios.append(ratios[-1])
        box_m = float(np.mean(ratios)) if ratios else 0.0
        top_m = float(np.mean(top_ratios)) if top_ratios else 0.0
        peak_win_m = float(np.percentile(peak_col_win_ratios, 75)) if peak_col_win_ratios else 0.0
        return box_m, top_m, peak_win_m

    adjusted: list[DepthHeroBeat] = []
    for beat in beats:
        nb = beat.model_copy()
        if nb.promote_to_front:
            adjusted.append(nb)
            continue

        f0 = max(0, int(np.floor(nb.start_sec * safe_fps)))
        f1 = int(np.ceil(nb.end_sec * safe_fps))
        indices = candidate_indices_for_span(f0, f1)
        if not indices:
            adjusted.append(nb)
            continue

        base_cy = max(hero_y_min, nb.y_pos if nb.y_pos is not None else default_center_y)
        base_ov, base_top, base_peak = _box_overlap_for_beat(indices, base_cy, nb.text)

        if base_ov < 0.05:
            nb.promote_to_front = True
            nb.y_pos = base_cy
        elif base_ov <= 0.30 and base_top <= 0.16 and base_peak <= 0.38:
            nb.y_pos = base_cy
        else:
            best_cy = base_cy
            best_ov = base_ov
            best_top = base_top
            best_peak = base_peak
            # Prefer fine upward crown-skimming placement down to hero_y_min where every word stays legible
            cand_deltas = list(range(-25, -400, -25)) + [25, 50]
            seen_cy: set[int] = set()
            for delta in cand_deltas:
                cand_cy = max(
                    hero_y_min,
                    min(hero_y_max - glyph_half_h, base_cy + delta),
                )
                if cand_cy in seen_cy:
                    continue
                seen_cy.add(cand_cy)
                ov, top_ov, peak_ov = _box_overlap_for_beat(indices, cand_cy, nb.text)
                if 0.05 <= ov <= 0.30 and top_ov <= 0.16 and peak_ov <= 0.38:
                    best_cy, best_ov, best_top, best_peak = cand_cy, ov, top_ov, peak_ov
                    break
                cur_cost = best_ov + best_top * 0.8 + best_peak * 0.8
                cand_cost = ov + top_ov * 0.8 + peak_ov * 0.8
                if cand_cost < cur_cost and ov >= 0.05:
                    best_cy, best_ov, best_top, best_peak = cand_cy, ov, top_ov, peak_ov

            nb.y_pos = best_cy
            if best_ov > 0.38 or best_top > 0.22 or best_peak > 0.44 or best_ov < 0.05:
                nb.promote_to_front = True

        adjusted.append(nb)
    return adjusted


def evaluate_and_adjust_hero_readability(
    mattes_uint8: Sequence[np.ndarray],
    fps: float,
    beats: Sequence[DepthHeroBeat],
    frame_w: int = 1080,
    frame_h: int = 1920,
    hero_band_h: int = 210,
    hero_y_min: int = 205,
    hero_y_max: int = 780,
) -> list[DepthHeroBeat]:
    """Stage 5 Occlusion Readability Guard on full uint8 mattes."""
    if not beats or not mattes_uint8:
        return [b.model_copy() for b in beats]

    total = len(mattes_uint8)

    def _lookup(idx: int, y0: int, y1: int, tx0: int, tx1: int) -> np.ndarray | None:
        if 0 <= idx < total:
            return mattes_uint8[idx][y0:y1, tx0:tx1]
        return None

    def _span(f0: int, f1: int) -> list[int]:
        s = max(0, f0)
        e = min(total - 1, f1)
        step = max(1, (e - s + 1) // 8)
        return list(range(s, e + 1, step))

    return evaluate_hero_beats_from_strip_lookup(
        beats,
        fps,
        _lookup,
        _span,
        frame_w=frame_w,
        frame_h=frame_h,
        hero_band_h=hero_band_h,
        hero_y_min=hero_y_min,
        hero_y_max=hero_y_max,
    )


def stabilize_matte_sequence(
    frames_bgr: Sequence[np.ndarray],
    raw_alphas: Sequence[np.ndarray | None],
    fps: float,
    beats: Sequence[DepthHeroBeat],
    shots: Sequence[ShotSpec] | None = None,
    matte_choke_px: int = 0,
    matte_feather_px: float = 1.5,
) -> StabilizerResult:
    """Run all 5 matte stabilization stages + occlusion readability guard across a clip frame sequence."""
    total = len(frames_bgr)
    if total == 0:
        return StabilizerResult(mattes_uint8=[], shot_cut_resets=0, adjusted_beats=list(beats))

    out_h, out_w = frames_bgr[0].shape[:2]
    flow_w, flow_h = resolve_dis_flow_size(out_w, out_h)
    dis_flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
    shot_cut_frames: set[int] = set()
    if shots:
        for s in shots[1:]:
            shot_cut_frames.add(max(0, int(round(s.start * max(1.0, fps)))))

    mattes_uint8: list[np.ndarray] = []
    prev_small_bgr: np.ndarray | None = None
    prev_flow_gray: np.ndarray | None = None
    prev_alpha_model: np.ndarray | None = None
    prev_idx = -2
    resets = 0

    for idx in range(total):
        frame = frames_bgr[idx]
        raw = raw_alphas[idx] if idx < len(raw_alphas) else None
        if raw is None:
            # Inactive non-hero frame -> all-foreground opaque white matte (overlay disabled anyway)
            mattes_uint8.append(np.full((out_h, out_w), 255, dtype=np.uint8))
            prev_alpha_model = None
            prev_small_bgr = None
            prev_flow_gray = None
            continue

        small_bgr = cv2.resize(frame, (192, 340), interpolation=cv2.INTER_AREA)
        flow_gray = cv2.cvtColor(
            cv2.resize(frame, (flow_w, flow_h), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )

        # Stage 1: Shot-Cut Hard Reset (or gap between selective bursts)
        cut_detected = False
        if prev_alpha_model is not None:
            if idx != prev_idx + 1 or idx in shot_cut_frames:
                cut_detected = True
            elif prev_small_bgr is not None and is_hard_shot_cut(prev_small_bgr, small_bgr):
                cut_detected = True

        if cut_detected:
            prev_alpha_model = None
            resets += 1

        # Stage 2: Optical-Flow-Warped Adaptive EMA (540x960 DIS flow)
        raw_f = np.clip(raw.astype(np.float32), 0.0, 1.0)
        if prev_alpha_model is not None and prev_flow_gray is not None and prev_alpha_model.shape == raw_f.shape:
            warped_prev, blend_w = _warp_alpha_by_flow(
                prev_alpha_model,
                prev_flow_gray,
                flow_gray,
                dis_flow,
                flow_size=(flow_w, flow_h),
            )
            stab_model = np.clip(blend_w * raw_f + (1.0 - blend_w) * warped_prev, 0.0, 1.0).astype(np.float32)
        else:
            stab_model = raw_f

        prev_alpha_model = stab_model
        prev_small_bgr = small_bgr
        prev_flow_gray = flow_gray
        prev_idx = idx

        # Stage 3: Edge-Aware Upsampling via Fast Guided Filter
        guided = fast_guided_filter(frame, stab_model, radius=4, eps=1e-4, subsample=2)

        # Stage 4: Choke / Feather / Full-Range 0..255 uint8 Remap
        u8 = _apply_choke_feather_fullrange(
            guided,
            choke_px=matte_choke_px,
            feather_px=matte_feather_px,
        )
        mattes_uint8.append(u8)

    # Stage 5: Occlusion Readability Guard per hero beat
    adjusted_beats = evaluate_and_adjust_hero_readability(
        mattes_uint8=mattes_uint8,
        fps=fps,
        beats=beats,
        frame_w=out_w,
        frame_h=out_h,
    )
    return StabilizerResult(
        mattes_uint8=mattes_uint8,
        shot_cut_resets=resets,
        adjusted_beats=adjusted_beats,
    )
