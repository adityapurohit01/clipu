"""Single-decode 540p PyAV CV pass with explicit BT.709 colorspace feeding SBD, YuNet, and VLM keyframes."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import av
from av.video.reformatter import Colorspace, Interpolation
import cv2
import numpy as np

from worker.hardware import HardwareProfile, detect_hardware_profile
from worker.layout_router import ShotLayoutDecision
from worker.shots import ShotBoundary, detect_shots_from_frames_27x48
from worker.tracker import (
    FaceDetection,
    FaceDetectorBackend,
    TrackedFace,
    build_face_detector,
    build_tracks_from_detections,
)

logger = logging.getLogger(__name__)


@dataclass
class UnifiedCVResult:
    source_width: int
    source_height: int
    decoded_width: int
    decoded_height: int
    fps: float
    duration: float
    total_frames: int
    colorspace_used: str
    shots: list[ShotBoundary]
    shot_engine: str
    tracks_by_shot: dict[str, list[TrackedFace]]
    face_engine: str
    asd_engine: str
    keyframes: list[tuple[str, float, bytes]]
    heuristic_decisions: dict[str, ShotLayoutDecision] = field(default_factory=dict)
    frames_27x48: np.ndarray | None = None
    detections_by_frame: dict[int, list[FaceDetection]] = field(default_factory=dict)


def _even_dim(val: float) -> int:
    n = max(2, int(round(val)))
    return n if (n % 2 == 0) else max(2, n - 1)


def _resolve_bt709_src_colorspace(video_stream: Any, src_w: int, src_h: int) -> tuple[Colorspace, str]:
    cc = getattr(video_stream, "codec_context", None)
    raw_cs = getattr(cc, "colorspace", None)
    raw_prim = getattr(cc, "color_primaries", None)
    try:
        cs_val = int(raw_cs) if raw_cs is not None else 2
    except (TypeError, ValueError):
        cs_val = 2
    try:
        prim_val = int(raw_prim) if raw_prim is not None else 2
    except (TypeError, ValueError):
        prim_val = 2

    if cs_val == int(Colorspace.ITU709) or prim_val == 1:
        return Colorspace.ITU709, "itu709"
    if cs_val in (int(Colorspace.ITU601), 6) and max(src_w, src_h) < 720:
        return Colorspace.ITU601, "itu601"
    # HD (>=720p) with unspecified metadata defaults explicitly to ITU-R BT.709 (never BT.601 drift)
    if max(src_w, src_h) >= 720:
        return Colorspace.ITU709, "itu709"
    return Colorspace.ITU601, "itu601"


def _scale_detections(
    dets: list[FaceDetection],
    from_w: int,
    from_h: int,
    to_w: int,
    to_h: int,
) -> list[FaceDetection]:
    if not dets or (from_w == to_w and from_h == to_h):
        return dets
    sx = float(to_w) / float(max(1, from_w))
    sy = float(to_h) / float(max(1, from_h))
    scaled: list[FaceDetection] = []
    for d in dets:
        x1, y1, x2, y2 = d.bbox
        lmarks = (
            [(lx * sx, ly * sy) for lx, ly in d.landmarks_5pt]
            if d.landmarks_5pt is not None
            else None
        )
        scaled.append(
            FaceDetection(
                bbox=(x1 * sx, y1 * sy, x2 * sx, y2 * sy),
                confidence=d.confidence,
                mouth_mar=d.mouth_mar,
                crop_112=d.crop_112,
                landmarks_5pt=lmarks,
                bbox_norm=d.bbox_norm,
            )
        )
    return scaled


def _build_heuristic_decisions_from_detections(
    shots: list[ShotBoundary],
    detections_by_frame: dict[int, list[FaceDetection]],
    src_w: int,
) -> dict[str, ShotLayoutDecision]:
    decisions: dict[str, ShotLayoutDecision] = {}
    for shot in shots:
        two_hits = 0
        checked = 0
        for f_idx, dets in detections_by_frame.items():
            if shot.start_frame <= f_idx < shot.end_frame:
                checked += 1
                if len(dets) >= 2:
                    xs = sorted((d.bbox[0] + d.bbox[2]) * 0.5 for d in dets)
                    if (xs[-1] - xs[0]) > max(1.0, float(src_w)) * 0.35:
                        two_hits += 1
        ratio = (two_hits / checked) if checked > 0 else 0.0
        layout = "SPLIT" if ratio >= 0.5 else "TRACK"
        decisions[shot.shot_id] = ShotLayoutDecision(
            shot_id=shot.shot_id,
            layout=layout,  # type: ignore[arg-type]
            two_speakers_simultaneous_ratio=round(ratio, 2),
            has_headroom_portrait=(layout == "TRACK"),
            reason="unified_face_heuristic",
        )
    return decisions


def run_unified_cv_pass(
    video_path: Path,
    *,
    fps_sample_tracker: float = 12.0,
    num_vlm_keyframes: int = 10,
    use_transnet_gpu: bool = False,
    models_dir: Path | None = None,
    hw: HardwareProfile | None = None,
    face_detector_override: FaceDetectorBackend | None = None,
    transnet_model_override: Any | None = None,
    retain_transnet_buffer: bool = False,
) -> UnifiedCVResult:
    """Decode clip ONCE via PyAV at 540p BT.709 and fan frames simultaneously to SBD, YuNet tracker, and VLM."""
    t0 = time.perf_counter()
    hw_profile = hw or detect_hardware_profile()
    face_detector = face_detector_override or build_face_detector(models_dir)

    frames_27x48: list[np.ndarray] = []
    detections_by_frame: dict[int, list[FaceDetection]] = {}
    sampled_thumbs: dict[int, np.ndarray] = {}
    candidate_keyframes: list[tuple[int, float, bytes]] = []

    src_w = 0
    src_h = 0
    dec_w = 0
    dec_h = 0
    fps = 30.0
    duration = 0.0
    colorspace_used = "itu709"
    asd_scale = 1.0
    tracker_stride = 2

    with av.open(str(video_path)) as container:
        vs = container.streams.video[0]
        try:
            vs.thread_type = "AUTO"
        except Exception:
            pass

        cc = vs.codec_context
        src_w = int(getattr(cc, "width", 0) or getattr(vs, "width", 0) or 1920)
        src_h = int(getattr(cc, "height", 0) or getattr(vs, "height", 0) or 1080)
        avg_rate = float(vs.average_rate or vs.base_rate or 30.0)
        fps = avg_rate if avg_rate > 1.0 else 30.0
        est_frames = int(getattr(vs, "frames", 0) or 0)
        if vs.duration and vs.time_base:
            duration = float(vs.duration * vs.time_base)
        elif container.duration:
            duration = float(container.duration) / 1_000_000.0
        if est_frames <= 0 and duration > 0.0:
            est_frames = max(1, int(round(duration * fps)))
        est_frames = max(1, est_frames)

        target_h = 540 if src_h > 540 else _even_dim(src_h)
        target_w = _even_dim(src_w * (float(target_h) / float(max(1, src_h))))
        dec_w, dec_h = target_w, target_h

        retry_720_h = 720
        retry_720_w = _even_dim(src_w * (720.0 / float(max(1, src_h))))

        src_cs, colorspace_used = _resolve_bt709_src_colorspace(vs, src_w, src_h)
        tracker_stride = max(1, int(round(fps / max(1.0, float(fps_sample_tracker)))))

        # Evenly spaced VLM keyframe candidates covering full clip (plus frame 0)
        pool_target = max(1, min(est_frames, max(int(num_vlm_keyframes) + 4, 12)))
        kf_step = max(1, est_frames // pool_target)

        total_decoded = 0
        for f_idx, frame in enumerate(container.decode(video=0)):
            total_decoded += 1
            reformatted = frame.reformat(
                width=target_w,
                height=target_h,
                format="rgb24",
                src_colorspace=src_cs,
                dst_colorspace=Colorspace.DEFAULT,
                interpolation=Interpolation.BILINEAR,
            )
            rgb_540 = reformatted.to_ndarray()

            # Feed 1: Compact 27x48 RGB uint8 buffer for TransNetV2 GPU or inline SAD/hist SBD
            small_27x48 = cv2.resize(rgb_540, (48, 27), interpolation=cv2.INTER_AREA)
            frames_27x48.append(small_27x48)

            # Feed 2: Speaker detection at 10-15 FPS stride on 540p frame (+ 720p single-frame retry if >=1080p)
            if f_idx % tracker_stride == 0:
                bgr_540 = cv2.cvtColor(rgb_540, cv2.COLOR_RGB2BGR)
                dets_local = face_detector.detect_frame(bgr_540)
                det_src_w, det_src_h = target_w, target_h

                if not dets_local and (src_w >= 1080 or src_h >= 1080) and retry_720_h > target_h:
                    frame_720 = frame.reformat(
                        width=retry_720_w,
                        height=retry_720_h,
                        format="rgb24",
                        src_colorspace=src_cs,
                        dst_colorspace=Colorspace.DEFAULT,
                        interpolation=Interpolation.BILINEAR,
                    )
                    bgr_720 = cv2.cvtColor(frame_720.to_ndarray(), cv2.COLOR_RGB2BGR)
                    dets_local = face_detector.detect_frame(bgr_720)
                    det_src_w, det_src_h = retry_720_w, retry_720_h

                detections_by_frame[f_idx] = _scale_detections(
                    dets_local,
                    det_src_w,
                    det_src_h,
                    src_w,
                    src_h,
                )

                # Store lightweight <=480px thumb for ASD mouth ROI motion
                if target_w > 480:
                    asd_scale = 480.0 / float(src_w)
                    thumb_h = max(2, int(round(target_h * (480.0 / float(target_w)))))
                    sampled_thumbs[f_idx] = cv2.resize(bgr_540, (480, thumb_h), interpolation=cv2.INTER_AREA)
                else:
                    asd_scale = float(target_w) / float(max(1, src_w))
                    sampled_thumbs[f_idx] = bgr_540

            # Feed 3: Evenly spaced VLM keyframes encoded in-memory as JPEG
            if (f_idx % kf_step == 0 and len(candidate_keyframes) < pool_target + 4) or f_idx == 0:
                if f_idx == 0 or not candidate_keyframes or candidate_keyframes[-1][0] != f_idx:
                    bgr_kf = cv2.cvtColor(rgb_540, cv2.COLOR_RGB2BGR)
                    if target_w > 768:
                        kh = max(2, int(round(target_h * (768.0 / float(target_w)))))
                        bgr_kf = cv2.resize(bgr_kf, (768, kh), interpolation=cv2.INTER_AREA)
                    ok_jpg, enc = cv2.imencode(".jpg", bgr_kf, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                    if ok_jpg:
                        ts_sec = round(float(f_idx) / max(1.0, fps), 3)
                        candidate_keyframes.append((f_idx, ts_sec, enc.tobytes()))

    total_frames = max(1, len(frames_27x48))
    if duration <= 0.0:
        duration = round(total_frames / max(1.0, fps), 3)

    buf_27x48 = (
        np.stack(frames_27x48, axis=0).astype(np.uint8)
        if frames_27x48
        else np.zeros((1, 27, 48, 3), dtype=np.uint8)
    )

    shots, shot_engine = detect_shots_from_frames_27x48(
        buf_27x48,
        fps=fps,
        duration=duration,
        models_dir=models_dir,
        use_transnet_gpu=use_transnet_gpu,
        transnet_model=transnet_model_override,
    )

    # Map collected VLM keyframes cleanly onto detected shots (preserving exact (shot_id, ts, jpg) schema)
    selected_kfs: list[tuple[str, float, bytes]] = []
    if candidate_keyframes:
        # Ensure at least one keyframe per shot (closest to shot midpoint), then trim to num_vlm_keyframes
        chosen_indices: set[int] = set()
        for shot in shots:
            mid_f = (shot.start_frame + shot.end_frame) * 0.5
            best_i = min(range(len(candidate_keyframes)), key=lambda idx: abs(candidate_keyframes[idx][0] - mid_f))
            chosen_indices.add(best_i)
        if len(chosen_indices) < min(num_vlm_keyframes, len(candidate_keyframes)):
            step_c = max(1, len(candidate_keyframes) // max(1, num_vlm_keyframes))
            for idx in range(0, len(candidate_keyframes), step_c):
                chosen_indices.add(idx)
                if len(chosen_indices) >= num_vlm_keyframes:
                    break
        for idx in sorted(chosen_indices)[: max(1, num_vlm_keyframes)]:
            kf_frame, ts_sec, jpg = candidate_keyframes[idx]
            sid = shots[-1].shot_id
            for s in shots:
                if s.start_frame <= kf_frame < s.end_frame:
                    sid = s.shot_id
                    break
            selected_kfs.append((sid, ts_sec, jpg))

    tracks_by_shot, face_engine, asd_engine = build_tracks_from_detections(
        clip_path=video_path,
        shots=shots,
        fps=fps,
        total_frames=total_frames,
        detections_by_frame=detections_by_frame,
        sampled_thumbs=sampled_thumbs,
        sample_stride=tracker_stride,
        asd_scale=asd_scale,
        models_dir=models_dir,
        face_engine_name=face_detector.engine_name,
    )
    sampled_thumbs.clear()

    heuristic_decisions = _build_heuristic_decisions_from_detections(shots, detections_by_frame, src_w)
    logger.info(
        "Unified CV pass (%s %dx%d -> %dx%d %s, %d frames) finished in %.2fs [shots=%d:%s, face=%s, kfs=%d]",
        video_path.name,
        src_w,
        src_h,
        dec_w,
        dec_h,
        colorspace_used,
        total_decoded,
        time.perf_counter() - t0,
        len(shots),
        shot_engine,
        face_engine,
        len(selected_kfs),
    )

    return UnifiedCVResult(
        source_width=src_w,
        source_height=src_h,
        decoded_width=dec_w,
        decoded_height=dec_h,
        fps=fps,
        duration=duration,
        total_frames=total_frames,
        colorspace_used=colorspace_used,
        shots=shots,
        shot_engine=shot_engine,
        tracks_by_shot=tracks_by_shot,
        face_engine=face_engine,
        asd_engine=asd_engine,
        keyframes=selected_kfs,
        heuristic_decisions=heuristic_decisions,
        frames_27x48=buf_27x48 if retain_transnet_buffer else None,
        detections_by_frame=detections_by_frame,
    )
