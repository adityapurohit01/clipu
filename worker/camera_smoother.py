"""Stage 6c: Cinematic 5-Rule Camera Path Solver & ShotSpec builder."""

from __future__ import annotations

import math
from typing import Any, Iterable

from worker.layout_router import ShotLayoutDecision, box_2d_to_pixels
from worker.look_presets import CameraPhysicsConfig
from worker.manifest import LayoutType, PaneKeyframe, PaneSpec, ShotSpec
from worker.shots import ShotBoundary
from worker.tracker import TrackedFace


def _clamp_crop_box(
    cx: float,
    cy: float,
    crop_w: int,
    crop_h: int,
    src_w: int,
    src_h: int,
    y_min_bound: int = 0,
    y_max_bound: int | None = None,
) -> list[int]:
    lo_y = max(0, int(y_min_bound))
    hi_y = min(src_h, int(y_max_bound)) if y_max_bound is not None else src_h
    if hi_y - lo_y < 16:
        lo_y, hi_y = 0, src_h
    act_h = hi_y - lo_y
    cw = max(2, min(src_w, crop_w))
    ch = max(2, min(act_h, crop_h))
    # Ensure even dimensions for YUV420p compatibility
    cw -= cw % 2
    ch -= ch % 2
    x1 = int(round(max(0.0, min(float(src_w - cw), cx - cw / 2.0))))
    y1 = int(round(max(float(lo_y), min(float(hi_y - ch), cy - ch / 2.0))))
    return [x1, y1, x1 + cw, y1 + ch]


def _target_crop_size_for_aspect(
    src_w: int,
    src_h: int,
    target_aspect: float,
) -> tuple[int, int]:
    """Compute largest even [crop_w, crop_h] inside src_w x src_h matching target_aspect."""
    src_aspect = src_w / max(1.0, float(src_h))
    if src_aspect >= target_aspect:
        ch = src_h
        cw = int(round(ch * target_aspect))
    else:
        cw = src_w
        ch = int(round(cw / target_aspect))
    cw = max(2, min(src_w, cw - (cw % 2)))
    ch = max(2, min(src_h, ch - (ch % 2)))
    return cw, ch


def split_shots_at_teaser_seam(
    shots: list[ShotBoundary],
    teaser_seam_sec: float | None,
    fps: float,
) -> list[ShotBoundary]:
    """Ensure a hard shot-cut reset at teaser_seam_sec so Rule 4 Cut Snap runs cleanly."""
    if teaser_seam_sec is None or teaser_seam_sec <= 0.15 or not shots:
        return shots
    out: list[ShotBoundary] = []
    safe_fps = max(1.0, float(fps or 30.0))
    for s in shots:
        if s.start + 0.15 < teaser_seam_sec < s.end - 0.15:
            seam_frame = max(s.start_frame + 1, min(s.end_frame - 1, int(round(teaser_seam_sec * safe_fps))))
            out.append(
                ShotBoundary(
                    shot_id=f"{s.shot_id}a",
                    start=round(s.start, 3),
                    end=round(teaser_seam_sec, 3),
                    start_frame=s.start_frame,
                    end_frame=seam_frame,
                )
            )
            out.append(
                ShotBoundary(
                    shot_id=f"{s.shot_id}b",
                    start=round(teaser_seam_sec, 3),
                    end=round(s.end, 3),
                    start_frame=seam_frame,
                    end_frame=s.end_frame,
                )
            )
        else:
            out.append(s)
    return out


def build_damped_impact_shake_filter(
    in_label: str,
    out_label: str,
    shake_times: Iterable[float],
    *,
    out_w: int = 1080,
    out_h: int = 1920,
    fps: float = 30.0,
) -> list[str]:
    """Build damped 6-frame micro-shake FFmpeg crop filter for impact beats (billboard/eclipse/spiral)."""
    times = [round(float(t), 3) for t in shake_times if float(t) >= 0.05]
    if not times:
        return [f"[{in_label}]null[{out_label}]"]
    dur = 6.0 / max(1.0, float(fps or 30.0))
    amp = 10
    pad_w = out_w + amp * 2
    pad_h = out_h + amp * 2
    terms_x = []
    terms_y = []
    for ts in times[:6]:
        cond = f"between(t,{ts:.3f},{ts + dur:.3f})"
        decay = f"(1-(t-{ts:.3f})/{dur:.3f})"
        terms_x.append(f"if({cond},{amp}*{decay}*sin(95*(t-{ts:.3f})),0)")
        terms_y.append(f"if({cond},{amp - 2}*{decay}*cos(80*(t-{ts:.3f})),0)")
    dx_expr = "+".join(terms_x)
    dy_expr = "+".join(terms_y)
    return [
        f"[{in_label}]scale={pad_w}:{pad_h}:flags=bilinear,"
        f"crop=w={out_w}:h={out_h}:x='{amp}+({dx_expr})':y='{amp}+({dy_expr})'[{out_label}]"
    ]


def _solve_single_pane_trajectory(
    shot: ShotBoundary,
    tracks: list[TrackedFace],
    src_w: int,
    src_h: int,
    fps: float,
    target_aspect: float,
    peak_seconds: Iterable[int],
    camera_physics: CameraPhysicsConfig | None = None,
    letterbox_bounds: tuple[int, int] | None = None,
) -> PaneSpec:
    """Apply all 5 cinematic camera rules per shot to compute a stationary or panning PaneSpec."""
    lo_y, hi_y = (
        (max(0, int(letterbox_bounds[0])), min(src_h, int(letterbox_bounds[1])))
        if letterbox_bounds is not None and (letterbox_bounds[1] - letterbox_bounds[0]) >= 32
        else (0, src_h)
    )
    active_h = max(2, hi_y - lo_y)
    crop_w, crop_h = _target_crop_size_for_aspect(src_w, active_h, target_aspect)
    sf, ef = max(0, shot.start_frame), max(shot.start_frame + 1, shot.end_frame)
    phys = camera_physics or CameraPhysicsConfig()

    if not tracks:
        box = _clamp_crop_box(src_w / 2.0, (lo_y + hi_y) / 2.0, crop_w, crop_h, src_w, src_h, lo_y, hi_y)
        return PaneSpec(mode="STATIONARY", crop_box=box, keyframes=[])

    # Rule 4 (Cut Snap): hard-reset active track selection at frame 0 of this shot,
    # preferring a track actually visible in the opening 0.6s so we never frame an empty spot.
    early_end = min(ef, sf + max(3, int(0.6 * fps)))
    visible_early = [
        t for t in tracks
        if any(sf <= kf <= early_end for kf in t.boxes_by_frame)
    ]
    if visible_early:
        active_track = max(
            visible_early,
            key=lambda t: sum(t.asd_scores_by_frame.get(kf, t.mean_score) for kf in t.boxes_by_frame if sf <= kf <= early_end)
            / max(1, sum(1 for kf in t.boxes_by_frame if sf <= kf <= early_end)),
        )
    else:
        active_track = tracks[0]
    sustained_challenger_id: int | None = None
    challenger_streak = 0
    hysteresis_frames = max(3, int(0.4 * fps))  # sustained window for 50% hysteresis

    raw_centers_x: list[float] = []
    raw_centers_y: list[float] = []

    for f_idx in range(sf, ef):
        inc_present = f_idx in active_track.boxes_by_frame
        inc_score = active_track.asd_scores_by_frame.get(f_idx, active_track.mean_score) if inc_present else 0.0
        best_cand = active_track
        best_score = inc_score

        for cand in tracks:
            if cand.track_id == active_track.track_id or f_idx not in cand.boxes_by_frame:
                continue
            cs = cand.asd_scores_by_frame.get(f_idx, cand.mean_score)
            # If incumbent exited frame, immediately yield to highest visible speaker;
            # otherwise require >=50% sticky speaker hysteresis.
            if (not inc_present and cs > best_score) or (inc_present and cs >= inc_score * 1.50 and cs > best_score):
                best_cand = cand
                best_score = cs

        if best_cand.track_id != active_track.track_id:
            if not inc_present:
                # Incumbent left frame: switch immediately without hysteresis delay
                active_track = best_cand
                sustained_challenger_id = None
                challenger_streak = 0
            else:
                if sustained_challenger_id == best_cand.track_id:
                    challenger_streak += 1
                else:
                    sustained_challenger_id = best_cand.track_id
                    challenger_streak = 1
                if challenger_streak >= hysteresis_frames:
                    active_track = best_cand
                    sustained_challenger_id = None
                    challenger_streak = 0
        else:
            sustained_challenger_id = None
            challenger_streak = 0

        # Use active track's box at f_idx, or nearest available frame in active track
        if f_idx in active_track.boxes_by_frame:
            bx1, by1, bx2, by2 = active_track.boxes_by_frame[f_idx]
        else:
            nearest_f = min(active_track.boxes_by_frame.keys(), key=lambda k: abs(k - f_idx))
            bx1, by1, bx2, by2 = active_track.boxes_by_frame[nearest_f]

        cx = (bx1 + bx2) / 2.0
        if phys.mode == "head_lock":
            # Lock YuNet face eye-center to (head_lock_eye_x, head_lock_eye_y) in crop
            eye_y = by1 + (by2 - by1) * 0.38
            eff_h_hl = crop_h / max(1.08, float(phys.overscan_zoom or 1.08))
            cy = eye_y + (0.50 - float(phys.head_lock_eye_y)) * eff_h_hl
        else:
            # Headroom offset: shift slightly down so head isn't clipped at top
            cy = (by1 + by2) / 2.0 + (by2 - by1) * 0.12
        raw_centers_x.append(cx)
        raw_centers_y.append(cy)

    # Rule 1 (3% Horizontal Dead Zone): classify low-movement shots as STATIONARY
    x_span = max(raw_centers_x) - min(raw_centers_x)
    dead_zone_px = 0.03 * src_w

    # Check if shot overlaps any acoustic peak for subtle 1.05x punch-in
    peak_set = set(peak_seconds)
    has_peak = any(int(shot.start) <= p <= int(shot.end) for p in peak_set)

    # Wide-stage portrait tightening: if speaker face is small (<11% of >=1080p height), gently zoom to waist-up framing
    med_face_h = float(
        sorted(
            (b[3] - b[1])
            for t in (active_track,)
            for b in t.boxes_by_frame.values()
            if len(b) == 4
        )[max(0, len(active_track.boxes_by_frame) // 2)]
    ) if active_track.boxes_by_frame else 0.0
    base_zoom = 1.22 if (src_h >= 1080 and 0.0 < med_face_h < 0.11 * src_h) else 1.0
    if phys.mode == "head_lock":
        base_zoom = max(base_zoom, max(1.08, float(phys.overscan_zoom or 1.08)))
    elif phys.overscan_zoom > 1.01:
        base_zoom = max(base_zoom, float(phys.overscan_zoom))

    if phys.mode == "gentle_sway":
        med_cx = float(sorted(raw_centers_x)[len(raw_centers_x) // 2])
        med_cy = float(sorted(raw_centers_y)[len(raw_centers_y) // 2])
        eff_w = int(round(crop_w / max(1.06, base_zoom)))
        eff_h = int(round(crop_h / max(1.06, base_zoom)))
        sway_amp = max(8.0, min(28.0, (src_w - eff_w) * 0.25))
        dur_s = max(0.5, float(shot.end - shot.start))
        n_kf = max(4, int(dur_s * 3))
        kfs = []
        for ki in range(n_kf + 1):
            t_rel = round((ki / n_kf) * dur_s, 3)
            sx = med_cx + sway_amp * math.sin(2.0 * math.pi * (t_rel / max(4.0, dur_s)))
            z_push = max(1.06, base_zoom) + 0.04 * (ki / max(1, n_kf))
            zw = int(round(crop_w / z_push))
            zh = int(round(crop_h / z_push))
            kfs.append(PaneKeyframe(t=t_rel, crop_box=_clamp_crop_box(sx, med_cy, zw, zh, src_w, src_h, lo_y, hi_y), zoom=round(z_push, 3)))
        return PaneSpec(mode="DYNAMIC_PAN", crop_box=kfs[0].crop_box, keyframes=kfs)

    if x_span <= dead_zone_px and not has_peak and phys.mode != "head_lock":
        med_cx = float(sorted(raw_centers_x)[len(raw_centers_x) // 2])
        med_cy = float(sorted(raw_centers_y)[len(raw_centers_y) // 2])
        eff_w = int(round(crop_w / base_zoom))
        eff_h = int(round(crop_h / base_zoom))
        box = _clamp_crop_box(med_cx, med_cy, eff_w, eff_h, src_w, src_h, lo_y, hi_y)
        kfs = [PaneKeyframe(t=0.0, crop_box=box, zoom=base_zoom)] if base_zoom > 1.01 else []
        return PaneSpec(mode="STATIONARY", crop_box=box, keyframes=kfs)

    # Rule 3 (Velocity Cap): smooth first, THEN apply strict <= 1.0 crop_width/sec cap (no 0.25x double damping)
    max_step_px = float(crop_w) / max(1.0, fps)
    smooth_x = [raw_centers_x[0]]
    smooth_y = [raw_centers_y[0]]
    for idx in range(1, len(raw_centers_x)):
        dx = raw_centers_x[idx] - smooth_x[-1]
        dy = raw_centers_y[idx] - smooth_y[-1]
        # Catch up faster when brisk walk pushes face toward crop boundary (>28% of crop_w offset)
        ema_alpha = 0.65 if abs(dx) > (crop_w * 0.28) else 0.35
        step_x = max(-max_step_px, min(max_step_px, dx * ema_alpha))
        step_y = max(-max_step_px * 0.5, min(max_step_px * 0.5, dy * 0.30))
        smooth_x.append(smooth_x[-1] + step_x)
        smooth_y.append(smooth_y[-1] + step_y)

    # Rule 5 (Sub-pixel panning + optional 1.05x smart punch-in on acoustic peak)
    base_eff_w = int(round(crop_w / base_zoom))
    base_eff_h = int(round(crop_h / base_zoom))
    base_box = _clamp_crop_box(smooth_x[0], smooth_y[0], base_eff_w, base_eff_h, src_w, src_h, lo_y, hi_y)
    keyframes: list[PaneKeyframe] = []
    kf_sec = 0.25 if x_span > (0.15 * src_w) else 0.5
    sample_interval = max(1, int(round(fps * kf_sec)))

    for offset in range(0, len(smooth_x), sample_interval):
        t_rel = round(offset / max(1.0, fps), 3)
        abs_sec = int(shot.start + t_rel)
        zoom = max(base_zoom, 1.05 if abs_sec in peak_set else 1.0)
        eff_w = int(round(crop_w / zoom))
        eff_h = int(round(crop_h / zoom))
        kf_box = _clamp_crop_box(smooth_x[offset], smooth_y[offset], eff_w, eff_h, src_w, src_h, lo_y, hi_y)
        keyframes.append(PaneKeyframe(t=t_rel, crop_box=kf_box, zoom=zoom))

    if keyframes and keyframes[-1].t < round((len(smooth_x) - 1) / max(1.0, fps), 3):
        t_end = round((len(smooth_x) - 1) / max(1.0, fps), 3)
        kf_end = _clamp_crop_box(smooth_x[-1], smooth_y[-1], base_eff_w, base_eff_h, src_w, src_h, lo_y, hi_y)
        keyframes.append(PaneKeyframe(t=t_end, crop_box=kf_end, zoom=base_zoom))

    return PaneSpec(mode="DYNAMIC_PAN", crop_box=base_box, keyframes=keyframes)


def _solve_split_panes(
    shot: ShotBoundary,
    tracks: list[TrackedFace],
    src_w: int,
    src_h: int,
) -> tuple[LayoutType, dict[str, PaneSpec]]:
    """Build 50/50 vertical stack (1080x960 top + 1080x960 bottom) or downgrade if <2 faces."""
    if len(tracks) < 2:
        return "TRACK", {}

    # Identify top active speakers with meaningful horizontal separation
    track_centers: list[tuple[float, float, TrackedFace]] = []
    for t in tracks[:5]:
        boxes = list(t.boxes_by_frame.values())
        if not boxes:
            continue
        med_x = float(sorted((b[0] + b[2]) / 2.0 for b in boxes)[len(boxes) // 2])
        med_y = float(sorted((b[1] + b[3]) / 2.0 for b in boxes)[len(boxes) // 2])
        med_h = float(sorted((b[3] - b[1]) for b in boxes)[len(boxes) // 2])
        track_centers.append((med_x, med_y + med_h * 0.14, t))
    if len(track_centers) < 2:
        return "TRACK", {}

    track_centers.sort(key=lambda item: item[0])
    left_cx, left_cy, left_track = track_centers[0]
    right_cx, right_cy, right_track = track_centers[-1]

    # Guard: if both speakers fit inside a single 9:16 crop (or too close to isolate), TRACK is better
    crop_w_full, _ = _target_crop_size_for_aspect(src_w, src_h, 9.0 / 16.0)
    sep = abs(right_cx - left_cx)
    if sep < crop_w_full * 0.72:
        return "TRACK", {}

    pane_aspect = 1080.0 / 960.0  # 1.125
    max_pw, max_ph = _target_crop_size_for_aspect(src_w, src_h, pane_aspect)
    # Keep SPLIT panes zoomed tight around each speaker so middle co-panelists aren't duplicated in both panes
    ideal_pw = min(max_pw, max(int(round(src_w * 0.36)), int(round(sep * 0.92))))
    ideal_pw = max(2, ideal_pw - (ideal_pw % 2))
    ideal_ph = max(2, int(round(ideal_pw / pane_aspect)))
    ideal_ph = min(src_h - (src_h % 2), ideal_ph - (ideal_ph % 2))
    ideal_pw = min(src_w - (src_w % 2), int(round(ideal_ph * pane_aspect)) - (int(round(ideal_ph * pane_aspect)) % 2))

    # Clamp horizontally away from the partner's face center when speakers sit close on a multi-seat bench
    mid_x = (left_cx + right_cx) / 2.0
    top_box = _clamp_crop_box(left_cx, left_cy, ideal_pw, ideal_ph, src_w, src_h)
    bot_box = _clamp_crop_box(right_cx, right_cy, ideal_pw, ideal_ph, src_w, src_h)
    if top_box[2] > right_cx - 40 and sep > ideal_pw * 0.55:
        shifted_x2 = max(ideal_pw, int(round(min(float(src_w), mid_x + ideal_pw * 0.2))))
        top_box = [shifted_x2 - ideal_pw, top_box[1], shifted_x2, top_box[3]]
    if bot_box[0] < left_cx + 40 and sep > ideal_pw * 0.55:
        shifted_x1 = min(src_w - ideal_pw, int(round(max(0.0, mid_x - ideal_pw * 0.2))))
        bot_box = [shifted_x1, bot_box[1], shifted_x1 + ideal_pw, bot_box[3]]

    return "SPLIT", {
        "top": PaneSpec(mode="STATIONARY", crop_box=top_box),
        "bottom": PaneSpec(mode="STATIONARY", crop_box=bot_box),
    }


def solve_camera_shots(
    shots: list[ShotBoundary],
    layout_decisions: dict[str, ShotLayoutDecision],
    tracks_by_shot: dict[str, list[TrackedFace]],
    src_w: int,
    src_h: int,
    fps: float,
    peak_seconds: Iterable[int] = (),
    target_aspect: float = 9.0 / 16.0,
    teaser_seam_sec: float | None = None,
    camera_physics: CameraPhysicsConfig | None = None,
    letterbox_bounds: tuple[int, int] | None = None,
) -> list[ShotSpec]:
    """Combine Stage 4 shots, Stage 5 VLM layouts, and Stage 6 tracks into ShotSpecs."""
    peak_list = list(peak_seconds)
    effective_shots = split_shots_at_teaser_seam(shots, teaser_seam_sec, fps)
    out_specs: list[ShotSpec] = []
    lb_lo, lb_hi = (
        (max(0, int(letterbox_bounds[0])), min(src_h, int(letterbox_bounds[1])))
        if letterbox_bounds is not None and (letterbox_bounds[1] - letterbox_bounds[0]) >= 32
        else (0, src_h)
    )

    for shot in effective_shots:
        decision = layout_decisions.get(shot.shot_id)
        layout: LayoutType = decision.layout if decision else "TRACK"
        tracks = tracks_by_shot.get(shot.shot_id, [])

        # Avoid <1.6s SPLIT layout whiplash between TRACK shots
        if layout == "SPLIT" and (shot.end - shot.start) < 1.6 and len(shots) > 1:
            layout = "TRACK"

        if layout == "SPLIT":
            resolved_layout, split_panes = _solve_split_panes(shot, tracks, src_w, src_h)
            if resolved_layout == "SPLIT":
                out_specs.append(
                    ShotSpec(
                        shot_id=shot.shot_id,
                        start=shot.start,
                        end=shot.end,
                        layout="SPLIT",
                        panes=split_panes,
                        caption_y=960,
                    )
                )
                continue
            layout = "TRACK"

        if layout == "SCREENCAST":
            # Top pane: slide/chart box_2d (or center-left wide crop); Bottom pane: presenter face
            if decision and decision.box_2d:
                top_box = box_2d_to_pixels(decision.box_2d, src_w, src_h)
            else:
                pw, ph = _target_crop_size_for_aspect(src_w, src_h, 1080.0 / 960.0)
                top_box = _clamp_crop_box(src_w * 0.45, src_h * 0.5, pw, ph, src_w, src_h)
            bottom_pane = _solve_single_pane_trajectory(
                shot, tracks, src_w, src_h, fps, target_aspect=1080.0 / 960.0, peak_seconds=peak_list
            )
            out_specs.append(
                ShotSpec(
                    shot_id=shot.shot_id,
                    start=shot.start,
                    end=shot.end,
                    layout="SCREENCAST",
                    panes={
                        "top": PaneSpec(mode="STATIONARY", crop_box=top_box),
                        "bottom": bottom_pane,
                    },
                    caption_y=1150,
                )
            )
            continue

        if layout == "GAMING":
            # Top pane: webcam facecam box_2d (or tracked face); Bottom pane: full gameplay center crop
            if decision and decision.box_2d:
                cam_box = box_2d_to_pixels(decision.box_2d, src_w, src_h)
                top_pane = PaneSpec(mode="STATIONARY", crop_box=cam_box)
            else:
                top_pane = _solve_single_pane_trajectory(
                    shot, tracks, src_w, src_h, fps, target_aspect=1080.0 / 960.0, peak_seconds=peak_list
                )
            gw, gh = _target_crop_size_for_aspect(src_w, src_h, 1080.0 / 960.0)
            gameplay_box = _clamp_crop_box(src_w / 2.0, src_h / 2.0, gw, gh, src_w, src_h)
            out_specs.append(
                ShotSpec(
                    shot_id=shot.shot_id,
                    start=shot.start,
                    end=shot.end,
                    layout="GAMING",
                    panes={
                        "top": top_pane,
                        "bottom": PaneSpec(mode="STATIONARY", crop_box=gameplay_box),
                    },
                    caption_y=1150,
                )
            )
            continue

        if layout == "WIDE_BLUR":
            # Full-width (or cleanly bounded wide graphic) foreground over blurred background.
            # Strip any static horizontal cinema letterbox bars cleanly!
            full_box = [0, lb_lo, src_w - (src_w % 2), lb_hi - ((lb_hi - lb_lo) % 2)]
            if decision and decision.box_2d:
                cand_box = box_2d_to_pixels(decision.box_2d, src_w, src_h)
                cand_box[1] = max(lb_lo, cand_box[1])
                cand_box[3] = min(lb_hi, cand_box[3])
                bw = cand_box[2] - cand_box[0]
                bh = cand_box[3] - cand_box[1]
                act_h = max(2, lb_hi - lb_lo)
                fg_box = cand_box if (bh >= act_h * 0.65 and bw >= src_w * 0.45) else full_box
            else:
                fg_box = full_box
            out_specs.append(
                ShotSpec(
                    shot_id=shot.shot_id,
                    start=shot.start,
                    end=shot.end,
                    layout="WIDE_BLUR",
                    panes={"main": PaneSpec(mode="STATIONARY", crop_box=fg_box)},
                    caption_y=1150,
                )
            )
            continue

        # Default: TRACK (full-height active speaker crop matching target_aspect)
        main_pane = _solve_single_pane_trajectory(
            shot,
            tracks,
            src_w,
            src_h,
            fps,
            target_aspect=target_aspect,
            peak_seconds=peak_list,
            camera_physics=camera_physics,
            letterbox_bounds=letterbox_bounds,
        )
        out_specs.append(
            ShotSpec(
                shot_id=shot.shot_id,
                start=shot.start,
                end=shot.end,
                layout="TRACK",
                panes={"main": main_pane},
                caption_y=1150,
            )
        )

    return out_specs
