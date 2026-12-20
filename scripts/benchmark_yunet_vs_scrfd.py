"""Side-by-side benchmark harness for MIT OpenCV YuNet vs optional SCRFD on local MP4 clips.

Usage:
  python scripts/benchmark_yunet_vs_scrfd.py storage/jobs/job_3f6cb48b8a/clips/clp_01/source_clip.mp4
  ALLOW_NONCOMMERCIAL_SCRFD_BENCHMARK=true python scripts/benchmark_yunet_vs_scrfd.py clip1.mp4 clip2.mp4 --with-scrfd
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worker.shots import ShotBoundary  # noqa: E402
from worker.tracker import (  # noqa: E402
    FaceDetectorBackend,
    SCRFDOnnxDetector,
    YuNetFaceDetector,
    _bbox_iou,
    ensure_yunet_model,
    track_shot_speakers,
)


def _sample_frames(video_path: Path, max_frames: int = 150, stride: int = 3) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames: list[np.ndarray] = []
    idx = 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        if idx % max(1, stride) == 0:
            frames.append(frame)
        idx += 1
    cap.release()
    return frames, fps


def _evaluate_detector(detector: FaceDetectorBackend, frames: list[np.ndarray]) -> dict[str, object]:
    if not frames:
        return {"frames": 0, "detection_rate": 0.0, "fps": 0.0, "ms_per_frame": 0.0, "jitter_px": 0.0, "boxes": []}

    # Warmup 1 frame
    _ = detector.detect_frame(frames[0])

    all_dets = []
    t0 = time.perf_counter()
    for fr in frames:
        all_dets.append(detector.detect_frame(fr))
    elapsed = max(1e-6, time.perf_counter() - t0)

    detected_frames = sum(1 for ds in all_dets if ds)
    lmarks_hits = sum(1 for ds in all_dets if ds and ds[0].landmarks_5pt and len(ds[0].landmarks_5pt) == 5)
    primary_boxes: list[tuple[float, float, float, float] | None] = [
        ds[0].bbox if ds else None for ds in all_dets
    ]
    centers = [
        ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5) if b is not None else None for b in primary_boxes
    ]
    deltas = []
    prev_c = None
    for c in centers:
        if c is not None and prev_c is not None:
            deltas.append(float(np.hypot(c[0] - prev_c[0], c[1] - prev_c[1])))
        prev_c = c

    return {
        "frames": len(frames),
        "detected_frames": detected_frames,
        "detection_rate": detected_frames / len(frames),
        "landmark_rate": lmarks_hits / max(1, detected_frames),
        "fps": len(frames) / elapsed,
        "ms_per_frame": (elapsed / len(frames)) * 1000.0,
        "jitter_px": float(np.mean(deltas)) if deltas else 0.0,
        "boxes": primary_boxes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark MIT YuNet vs opt-in SCRFD on 1-3 local MP4 clips.")
    parser.add_argument("videos", nargs="*", help="1-3 local MP4 clip paths.")
    parser.add_argument("--models-dir", default="assets/models", help="Models directory path.")
    parser.add_argument("--max-frames", type=int, default=120, help="Max sampled frames per video.")
    parser.add_argument("--stride", type=int, default=3, help="Sample every N frames.")
    parser.add_argument("--with-scrfd", action="store_true", help="Also run opt-in SCRFD comparison if enabled & weights present.")
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    yunet_path = ensure_yunet_model(models_dir, auto_download=True)
    if yunet_path is None:
        print("ERROR: Could not locate or download YuNet ONNX model.")
        return 1
    yunet = YuNetFaceDetector(yunet_path)

    scrfd: SCRFDOnnxDetector | None = None
    if args.with_scrfd:
        allow_scrfd = os.environ.get("ALLOW_NONCOMMERCIAL_SCRFD_BENCHMARK", "").strip().lower() in {"1", "true", "yes"}
        scrfd_path = models_dir / "scrfd_2.5g_bnkps.onnx"
        if allow_scrfd and scrfd_path.exists():
            scrfd = SCRFDOnnxDetector(scrfd_path)
        else:
            print("[INFO] SCRFD skipped (requires ALLOW_NONCOMMERCIAL_SCRFD_BENCHMARK=true and scrfd_2.5g_bnkps.onnx)")

    video_paths = [Path(v) for v in args.videos[:3]]
    if not video_paths:
        candidates = sorted((ROOT / "storage" / "jobs").glob("*/clips/*/source_clip.mp4"))[:3]
        video_paths = candidates
    if not video_paths:
        print("No MP4 clips found. Pass 1-3 MP4 paths explicitly.")
        return 1

    print(f"Benchmarking YuNet model: {yunet_path.name} ({len(video_paths)} clip(s))")
    for vp in video_paths:
        frames, src_fps = _sample_frames(vp, max_frames=args.max_frames, stride=args.stride)
        ym = _evaluate_detector(yunet, frames)
        h, w = frames[0].shape[:2] if frames else (0, 0)
        cap_tr = cv2.VideoCapture(str(vp))
        total_f = int(cap_tr.get(cv2.CAP_PROP_FRAME_COUNT) or len(frames))
        cap_tr.release()
        tr_end = min(total_f, max(30, args.max_frames * max(1, args.stride)))
        tracks_map, _, _ = track_shot_speakers(
            clip_path=vp,
            shots=[ShotBoundary("s1", 0.0, tr_end / max(1.0, src_fps), 0, tr_end)],
            fps=src_fps,
            models_dir=models_dir,
            face_detector_override=yunet,
        )
        tr_jitter = 0.0
        if tracks_map.get("s1"):
            boxes = tracks_map["s1"][0].boxes_by_frame
            f_keys = sorted(boxes.keys())
            t_deltas = [
                float(np.hypot(
                    ((boxes[f2][0] + boxes[f2][2]) - (boxes[f1][0] + boxes[f1][2])) * 0.5,
                    ((boxes[f2][1] + boxes[f2][3]) - (boxes[f1][1] + boxes[f1][3])) * 0.5,
                ))
                for f1, f2 in zip(f_keys, f_keys[1:])
            ]
            tr_jitter = float(np.mean(t_deltas)) if t_deltas else 0.0
        print(
            f"\nClip: {vp} ({w}x{h} @ {src_fps:.1f}fps, sampled={ym['frames']})\n"
            f"  [YuNet] det_rate={ym['detection_rate']:.1%}, 5pt_lmarks={ym['landmark_rate']:.1%}, "
            f"speed={ym['fps']:.1f} fps ({ym['ms_per_frame']:.2f} ms/frame), "
            f"smooth_track_jitter={tr_jitter:.2f} px/frame, raw_top_step={ym['jitter_px']:.2f} px"
        )
        if scrfd is not None:
            sm = _evaluate_detector(scrfd, frames)
            ious = [
                _bbox_iou(yb, sb)
                for yb, sb in zip(ym["boxes"], sm["boxes"])
                if yb is not None and sb is not None
            ]
            mean_iou = float(np.mean(ious)) if ious else 0.0
            print(
                f"  [SCRFD] det_rate={sm['detection_rate']:.1%}, speed={sm['fps']:.1f} fps "
                f"({sm['ms_per_frame']:.2f} ms/frame), mean_step_jitter={sm['jitter_px']:.2f} px, "
                f"YuNet/SCRFD paired_IoU={mean_iou:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
