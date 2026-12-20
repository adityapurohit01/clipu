"""Stage 4: Per-clip Shot Boundary Detection & Scene-Cut Boundary Snapping."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from backend.config import SAFE_RENDER_CEILING_SEC
from worker.compute_adapter import get_compute_profile
from worker.transcribe import TranscriptWord

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ShotBoundary:
    shot_id: str
    start: float
    end: float
    start_frame: int
    end_frame: int


class ShotDetector(ABC):
    @abstractmethod
    def detect(
        self,
        video_path: Path,
        fps: float,
        duration: float,
    ) -> tuple[list[ShotBoundary], str]:
        """Return contiguous shot boundaries and engine identifier."""


class TransNetV2ShotDetector(ShotDetector):
    """ONNX TransNetV2 shot boundary detector (48x27 RGB windows)."""

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path

    def detect(
        self,
        video_path: Path,
        fps: float,
        duration: float,
    ) -> tuple[list[ShotBoundary], str]:
        import onnxruntime as ort

        profile = get_compute_profile()
        session = ort.InferenceSession(str(self.model_path), providers=profile.onnx_providers)
        input_name = session.get_inputs()[0].name

        cap = cv2.VideoCapture(str(video_path))
        frames: list[np.ndarray] = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(cv2.resize(frame, (48, 27)), cv2.COLOR_BGR2RGB)
            frames.append(rgb)
        cap.release()

        total_frames = len(frames)
        if total_frames < 2:
            return [ShotBoundary("s1", 0.0, max(0.5, duration), 0, max(1, total_frames))], "transnetv2_onnx"

        arr = np.asarray(frames, dtype=np.float32)
        preds = np.zeros(total_frames, dtype=np.float32)

        win = 100
        step = 50
        for start_idx in range(0, total_frames, step):
            chunk = arr[start_idx : start_idx + win]
            pad_len = win - len(chunk)
            if pad_len > 0:
                pad_frame = np.repeat(chunk[-1:], pad_len, axis=0)
                chunk = np.concatenate([chunk, pad_frame], axis=0)
            out = session.run(None, {input_name: chunk[None, ...]})[0]
            single_probs = np.squeeze(out)
            valid = min(win, total_frames - start_idx)
            preds[start_idx : start_idx + valid] = np.maximum(
                preds[start_idx : start_idx + valid],
                single_probs[:valid],
            )

        cut_frames = [
            idx
            for idx in range(1, total_frames - 1)
            if preds[idx] >= 0.5 and preds[idx] >= preds[idx - 1]
        ]
        min_gap = max(1, int(0.6 * fps))
        filtered_cuts: list[int] = []
        last_cut = 0
        for cf in cut_frames:
            if cf - last_cut >= min_gap and (total_frames - cf) >= min_gap:
                filtered_cuts.append(cf)
                last_cut = cf

        boundaries = _cuts_to_boundaries(filtered_cuts, total_frames, fps, duration)
        return boundaries, "transnetv2_onnx"


class PySceneDetectShotDetector(ShotDetector):
    """Zero-download default SBD using PySceneDetect AdaptiveDetector."""

    def detect(
        self,
        video_path: Path,
        fps: float,
        duration: float,
    ) -> tuple[list[ShotBoundary], str]:
        from scenedetect import AdaptiveDetector, SceneManager, open_video

        video = open_video(str(video_path))
        total_frames = max(1, int(video.duration.frame_num))
        actual_fps = float(video.frame_rate or fps or 30.0)
        actual_dur = float(video.duration.seconds or duration or (total_frames / actual_fps))

        manager = SceneManager()
        manager.add_detector(
            AdaptiveDetector(adaptive_threshold=3.0, min_scene_len=max(10, int(0.6 * actual_fps)))
        )
        manager.detect_scenes(video, show_progress=False)
        scene_list = manager.get_scene_list()

        if not scene_list:
            return [
                ShotBoundary(
                    shot_id="s1",
                    start=0.0,
                    end=round(actual_dur, 3),
                    start_frame=0,
                    end_frame=total_frames,
                )
            ], "pyscenedetect_adaptive"

        boundaries: list[ShotBoundary] = []
        for idx, (start_tc, end_tc) in enumerate(scene_list, start=1):
            s_sec = round(float(start_tc.seconds), 3)
            e_sec = round(float(end_tc.seconds), 3)
            if idx == 1:
                s_sec = 0.0
            if idx == len(scene_list):
                e_sec = round(actual_dur, 3)
            if e_sec <= s_sec:
                continue
            boundaries.append(
                ShotBoundary(
                    shot_id=f"s{len(boundaries) + 1}",
                    start=s_sec,
                    end=e_sec,
                    start_frame=int(start_tc.frame_num),
                    end_frame=int(end_tc.frame_num),
                )
            )

        if not boundaries:
            boundaries = [ShotBoundary("s1", 0.0, round(actual_dur, 3), 0, total_frames)]
        return boundaries, "pyscenedetect_adaptive"


def _cuts_to_boundaries(
    cuts: list[int],
    total_frames: int,
    fps: float,
    duration: float,
) -> list[ShotBoundary]:
    pts = [0] + sorted(set(cuts)) + [total_frames]
    boundaries: list[ShotBoundary] = []
    for idx in range(len(pts) - 1):
        sf, ef = pts[idx], pts[idx + 1]
        if ef <= sf:
            continue
        s_sec = round(sf / fps, 3)
        e_sec = round(duration if idx == len(pts) - 2 else ef / fps, 3)
        boundaries.append(
            ShotBoundary(
                shot_id=f"s{len(boundaries) + 1}",
                start=s_sec,
                end=max(s_sec + 0.1, e_sec),
                start_frame=sf,
                end_frame=ef,
            )
        )
    return boundaries


def detect_shots(
    clip_path: Path,
    fps: float,
    duration: float,
    models_dir: Path | None = None,
) -> tuple[list[ShotBoundary], str]:
    """Detect shot boundaries per clip using TransNetV2 ONNX if present, else PySceneDetect."""
    if models_dir:
        transnet_path = models_dir / "transnetv2.onnx"
        if transnet_path.exists() and transnet_path.stat().st_size > 0:
            try:
                return TransNetV2ShotDetector(transnet_path).detect(clip_path, fps, duration)
            except Exception as exc:
                logger.warning("TransNetV2 ONNX failed (%s); falling back to PySceneDetect", exc)

    return PySceneDetectShotDetector().detect(clip_path, fps, duration)


def snap_boundaries_to_cuts(
    cuts: Sequence[float],
    rel_start: float,
    rel_end: float,
    buffer_duration: float,
    words_in_buffer: Sequence[TranscriptWord],
    max_clip_duration: float = SAFE_RENDER_CEILING_SEC,
) -> tuple[float, float, float, float]:
    """Pure boundary-snapping logic against detected shot cut timestamps.

    - Start snaps to a shot cut in [rel_start - 1.5, rel_start + 0.5] if it doesn't clip the opening word
      and doesn't push total duration over max_clip_duration.
    - End snaps to a shot cut in [rel_end - 0.5, rel_end + 2.5] if no new unrelated sentence starts before cut
      and (cut - snapped_start) <= max_clip_duration.
    """
    max_dur = min(SAFE_RENDER_CEILING_SEC, float(max_clip_duration))
    snapped_start = rel_start
    snapped_end = min(rel_end, rel_start + max_dur)

    # Identify opening spoken word inside [rel_start - 0.2, rel_end]
    opening_words = [w for w in words_in_buffer if w.end >= rel_start - 0.2 and w.start <= rel_end]
    first_word_start = opening_words[0].start if opening_words else None
    last_word_end = opening_words[-1].end if opening_words else rel_end

    start_candidates = [
        c
        for c in cuts
        if (rel_start - 1.5) <= c <= (rel_start + 0.5)
        and c >= 0.0
        and (first_word_start is None or c <= first_word_start - 0.04)
        and (snapped_end - c) <= max_dur
    ]
    if start_candidates:
        snapped_start = min(start_candidates, key=lambda c: abs(c - rel_start))

    max_allowed_end = min(buffer_duration, rel_end + 2.5, snapped_start + max_dur)
    end_candidates = [
        c
        for c in cuts
        if max(rel_end - 0.12, last_word_end - 0.02) <= c <= max_allowed_end
        and c > snapped_start + 2.0
    ]
    valid_end_candidates: list[float] = []
    for c in end_candidates:
        # Reject cut if >=2 new spoken words start after the clip's closing word before the cut
        intervening = [w for w in words_in_buffer if w.start >= last_word_end + 0.25 and w.start < c - 0.05]
        if len(intervening) >= 2:
            continue
        valid_end_candidates.append(c)

    if valid_end_candidates:
        snapped_end = min(valid_end_candidates, key=lambda c: abs(c - rel_end))

    # Hard ceiling guard
    if (snapped_end - snapped_start) > max_dur:
        snapped_end = round(snapped_start + max_dur, 3)

    snap_start_delta = round(snapped_start - rel_start, 3)
    snap_end_delta = round(snapped_end - rel_end, 3)
    return round(snapped_start, 3), round(snapped_end, 3), snap_start_delta, snap_end_delta


def refine_boundaries_to_scenes(
    buffered_clip_path: Path,
    rel_start: float,
    rel_end: float,
    buffer_duration: float,
    words_in_buffer: Sequence[TranscriptWord],
    fps: float,
    models_dir: Path | None = None,
    max_clip_duration: float = SAFE_RENDER_CEILING_SEC,
) -> tuple[float, float, float, float]:
    """Run Shot Boundary Detection on a ±5.0s buffered clip and snap start/end to scene cuts."""
    shots, _ = detect_shots(buffered_clip_path, fps=fps, duration=buffer_duration, models_dir=models_dir)
    cuts = sorted({round(s.start, 3) for s in shots if 0.05 < s.start < buffer_duration - 0.05})
    return snap_boundaries_to_cuts(
        cuts=cuts,
        rel_start=rel_start,
        rel_end=rel_end,
        buffer_duration=buffer_duration,
        words_in_buffer=words_in_buffer,
        max_clip_duration=max_clip_duration,
    )
