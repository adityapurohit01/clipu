"""Tests for Checkpoint 3: Commercial-safe MIT OpenCV YuNet face detection."""

from __future__ import annotations

import builtins
from pathlib import Path

import cv2
import numpy as np

from backend.config import get_settings
from worker import tracker as tracker_mod
from worker.shots import ShotBoundary
from worker.tracker import (
    FaceDetection,
    YuNetFaceDetector,
    build_face_detector,
    ensure_yunet_model,
    track_shot_speakers,
)


def test_default_face_detector_is_yunet_and_blocks_scrfd_without_flag(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("FACE_DETECTOR", raising=False)
    monkeypatch.delenv("ALLOW_NONCOMMERCIAL_SCRFD_BENCHMARK", raising=False)
    get_settings.cache_clear()
    cfg = get_settings()
    assert cfg.face_detector == "yunet"
    assert cfg.allow_noncommercial_scrfd_benchmark is False

    # Even if an old scrfd file exists next to yunet, default build_face_detector MUST return YuNet
    yunet_asset = Path("assets/models/face_detection_yunet_2026may.onnx")
    assert yunet_asset.exists(), "Expected cached face_detection_yunet_2026may.onnx in assets/models/"
    assert Path("assets/models/face_detection_yunet.LICENSE.txt").exists()

    fake_models = tmp_path / "models"
    fake_models.mkdir()
    (fake_models / "scrfd_2.5g_bnkps.onnx").write_bytes(b"fake-scrfd")
    (fake_models / "face_detection_yunet_2026may.onnx").write_bytes(yunet_asset.read_bytes())

    # Enforce zero insightface imports on the default path
    orig_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if "insightface" in name.lower():
            raise AssertionError("insightface must NEVER be imported on the default YuNet path")
        return orig_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    det_default = build_face_detector(fake_models)
    assert isinstance(det_default, YuNetFaceDetector)
    assert det_default.engine_name == "yunet_onnx"

    # Explicit FACE_DETECTOR=scrfd without opt-in flag MUST still block SCRFD and use YuNet
    det_blocked = build_face_detector(fake_models, face_detector="scrfd", allow_noncommercial_scrfd_benchmark=False)
    assert isinstance(det_blocked, YuNetFaceDetector)


def test_yunet_model_loading_and_5landmark_schema(tmp_path: Path):
    models_dir = Path("assets/models")
    resolved = ensure_yunet_model(models_dir, auto_download=False)
    assert resolved is not None and resolved.name == "face_detection_yunet_2026may.onnx"

    det = YuNetFaceDetector(resolved)
    assert det.engine_name == "yunet_onnx"

    sample_clip = Path("storage/jobs/job_3f6cb48b8a/clips/clp_01/source_clip.mp4")
    if sample_clip.exists():
        cap = cv2.VideoCapture(str(sample_clip))
        ok, frame = cap.read()
        cap.release()
        assert ok and frame is not None
        faces = det.detect_frame(frame)
        assert len(faces) >= 1
        top = faces[0]
        assert isinstance(top, FaceDetection)
        assert top.confidence >= 0.55
        assert top.landmarks_5pt is not None and len(top.landmarks_5pt) == 5
        assert top.bbox_norm is not None
        for coord in top.bbox_norm:
            assert 0.0 <= coord <= 1.0
        row = top.to_list()
        assert len(row) == 6
        x1, y1, x2, y2, score, lms = row
        assert 0.0 <= x1 < x2 <= frame.shape[1]
        assert 0.0 <= y1 < y2 <= frame.shape[0]
        assert score == top.confidence
        assert len(lms) == 5
        for lx, ly in lms:
            assert x1 <= lx <= x2 and y1 <= ly <= y2


def test_yunet_640px_and_720p_wide_shot_retry_normalization(tmp_path: Path):
    model_path = Path("assets/models/face_detection_yunet_2026may.onnx")
    det = YuNetFaceDetector(model_path)

    # Intercept ORT session to simulate 0 faces at 640x360 and 1 face at 1280x720 wide-shot retry
    seen_shapes: list[tuple[int, int]] = []

    class FakeSession:
        def get_inputs(self):
            class Inp:
                name = "input"
            return [Inp()]

        def run(self, _out_names, feed):
            blob = feed["input"]
            _, _, pad_h, pad_w = blob.shape
            seen_shapes.append((pad_w, pad_h))

            def zeros(stride: int, ch: int):
                return np.zeros((1, (pad_h // stride) * (pad_w // stride), ch), dtype=np.float32)

            cls_8, cls_16, cls_32 = zeros(8, 1), zeros(16, 1), zeros(32, 1)
            obj_8, obj_16, obj_32 = zeros(8, 1), zeros(16, 1), zeros(32, 1)
            bbox_8, bbox_16, bbox_32 = zeros(8, 4), zeros(16, 4), zeros(32, 4)
            kps_8, kps_16, kps_32 = zeros(8, 10), zeros(16, 10), zeros(32, 10)

            # First pass (640px wide -> pad_w=640, pad_h=384): return 0 detections
            # Retry pass (1280x720 -> pad_w=1280, pad_h=736): place distant face centered at (960, 360) => norm (0.75, 0.50)
            if pad_w == 1280:
                cols = pad_w // 8
                r, c = 45, 120  # 45*8 = 360 (half of visible 720!), 120*8 = 960 (0.75 of 1280!)
                idx = r * cols + c
                cls_8[0, idx, 0] = 0.95
                obj_8[0, idx, 0] = 0.95
                # width = exp(2.0)*8 ~= 59.1px, height = exp(2.2)*8 ~= 72.2px
                bbox_8[0, idx, :] = [0.0, 0.0, 2.0, 2.2]
                # 5 keypoints around center (120, 45) grid cell
                kps_8[0, idx, :] = [-1.5, -1.0, 1.5, -1.0, 0.0, 0.2, -1.2, 1.8, 1.2, 1.8]

            return [cls_8, cls_16, cls_32, obj_8, obj_16, obj_32, bbox_8, bbox_16, bbox_32, kps_8, kps_16, kps_32]

    det._use_ort = True
    det._ort_session = FakeSession()
    det._ort_input_name = "input"

    frame_1080p = np.zeros((1080, 1920, 3), dtype=np.uint8)
    faces = det.detect_frame(frame_1080p)

    # Confirm 640px primary pass ran first, then 1280x720 (32-padded to 1280x736) retry ran once
    assert seen_shapes == [(640, 384), (1280, 736)]
    assert len(faces) == 1
    f = faces[0]
    assert f.bbox_norm is not None
    cx_norm = (f.bbox_norm[0] + f.bbox_norm[2]) * 0.5
    cy_norm = (f.bbox_norm[1] + f.bbox_norm[3]) * 0.5
    assert abs(cx_norm - 0.75) < 0.01
    assert abs(cy_norm - 0.50) < 0.01

    # Confirm projected back cleanly to 1920x1080 frame coordinates (1440, 540)
    cx_1080 = (f.bbox[0] + f.bbox[2]) * 0.5
    cy_1080 = (f.bbox[1] + f.bbox[3]) * 0.5
    assert abs(cx_1080 - 1440.0) < 12.0
    assert abs(cy_1080 - 540.0) < 12.0
    assert f.landmarks_5pt is not None and len(f.landmarks_5pt) == 5
    # Center landmark (nose) should also sit near (1440, 540) in 1080p coordinates
    assert abs(f.landmarks_5pt[2][0] - 1440.0) < 12.0
    assert abs(f.landmarks_5pt[2][1] - 540.0) < 12.0


def test_track_shot_speakers_uses_yunet_by_default(monkeypatch):
    sample_clip = Path("storage/jobs/job_3f6cb48b8a/clips/clp_01/source_clip.mp4")
    if not sample_clip.exists():
        return
    monkeypatch.delenv("FACE_DETECTOR", raising=False)
    monkeypatch.delenv("ALLOW_NONCOMMERCIAL_SCRFD_BENCHMARK", raising=False)

    tracks_by_shot, fd_eng, _asd_eng = track_shot_speakers(
        clip_path=sample_clip,
        shots=[ShotBoundary(shot_id="s1", start=0.0, end=2.0, start_frame=0, end_frame=60)],
        fps=30.0,
        models_dir=Path("assets/models"),
    )
    assert fd_eng == "yunet_onnx"
    assert len(tracks_by_shot["s1"]) >= 1
    assert len(tracks_by_shot["s1"][0].boxes_by_frame) == 60
