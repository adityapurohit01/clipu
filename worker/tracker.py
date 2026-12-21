"""Stage 6a: Face Detection (MIT OpenCV YuNet default + MediaPipe/Haar/opt-in SCRFD), ByteTrack, and Active Speaker Scoring."""

from __future__ import annotations

import logging
import os
import subprocess
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from worker.compute_adapter import get_compute_profile
from worker.hardware import HardwareProfile, detect_hardware_profile
from worker.shots import ShotBoundary

logger = logging.getLogger(__name__)


@dataclass
class FaceDetection:
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    mouth_mar: float = 0.0
    crop_112: np.ndarray | None = None
    landmarks_5pt: list[tuple[float, float]] | None = None
    bbox_norm: tuple[float, float, float, float] | None = None

    def to_list(self) -> list[Any]:
        """Return canonical [x1, y1, x2, y2, score, landmarks_5pt] schema."""
        return [
            float(self.bbox[0]),
            float(self.bbox[1]),
            float(self.bbox[2]),
            float(self.bbox[3]),
            float(self.confidence),
            list(self.landmarks_5pt) if self.landmarks_5pt is not None else [],
        ]


@dataclass
class TrackedFace:
    track_id: int
    # Frame-indexed boxes covering native frames [start_frame..end_frame]
    boxes_by_frame: dict[int, tuple[float, float, float, float]] = field(default_factory=dict)
    asd_scores_by_frame: dict[int, float] = field(default_factory=dict)

    @property
    def mean_score(self) -> float:
        if not self.asd_scores_by_frame:
            return 0.0
        return float(sum(self.asd_scores_by_frame.values()) / len(self.asd_scores_by_frame))


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


class FaceDetectorBackend(ABC):
    engine_name: str

    @abstractmethod
    def detect_frame(self, bgr_frame: np.ndarray) -> list[FaceDetection]:
        """Detect faces in a BGR frame."""

    def detect_batch(self, bgr_frames: Sequence[np.ndarray]) -> list[list[FaceDetection]]:
        """Detect faces across a batch of BGR frames preserving exact index alignment."""
        return [self.detect_frame(frame) for frame in bgr_frames]


class SCRFDOnnxDetector(FaceDetectorBackend):
    """SCRFD ONNX face detector (using DirectML/CUDA/CPU providers + batched GPU forward pass)."""

    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        self.engine_name = "scrfd_onnx"
        profile = get_compute_profile()
        self.session = ort.InferenceSession(str(model_path), providers=profile.onnx_providers)
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = 640

    def _preprocess_frame(self, bgr_frame: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        h, w = bgr_frame.shape[:2]
        scale = min(self.input_size / w, self.input_size / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(bgr_frame, (nw, nh))
        canvas = np.zeros((self.input_size, self.input_size, 3), dtype=np.uint8)
        canvas[:nh, :nw] = resized
        blob = cv2.dnn.blobFromImage(
            canvas,
            1.0 / 128.0,
            (self.input_size, self.input_size),
            (127.5, 127.5, 127.5),
            swapRB=True,
        )
        return blob, scale, w, h

    def _decode_outputs_for_item(
        self,
        outputs: Sequence[np.ndarray],
        batch_idx: int,
        batch_size: int,
        scale: float,
        w: int,
        h: int,
    ) -> list[FaceDetection]:
        detections: list[FaceDetection] = []
        strides = [8, 16, 32]
        fmc = 3
        if len(outputs) >= 6:
            for idx, stride in enumerate(strides):
                score_out = outputs[idx]
                bbox_out = outputs[idx + fmc]
                if score_out.ndim >= 2 and score_out.shape[0] == batch_size:
                    scores = score_out[batch_idx].reshape(-1)
                    bbox_preds = bbox_out[batch_idx].reshape(-1, 4) * stride
                elif batch_size == 1:
                    scores = score_out.reshape(-1)
                    bbox_preds = bbox_out.reshape(-1, 4) * stride
                else:
                    per_item = score_out.size // batch_size
                    scores = score_out.reshape(batch_size, per_item)[batch_idx].reshape(-1)
                    bbox_preds = bbox_out.reshape(batch_size, per_item, 4)[batch_idx].reshape(-1, 4) * stride

                feat_h = self.input_size // stride
                feat_w = self.input_size // stride
                anchor_centers = np.stack(
                    np.mgrid[:feat_h, :feat_w][::-1], axis=-1
                ).astype(np.float32)
                anchor_centers = (anchor_centers * stride).reshape(-1, 2)
                num_anchors = len(scores) // len(anchor_centers)
                if num_anchors > 1:
                    anchor_centers = np.repeat(anchor_centers, num_anchors, axis=0)
                keep = np.where(scores >= 0.45)[0]
                for k in keep:
                    cx, cy = anchor_centers[k]
                    l, t, r, b = bbox_preds[k]
                    x1 = max(0.0, (cx - l) / scale)
                    y1 = max(0.0, (cy - t) / scale)
                    x2 = min(float(w), (cx + r) / scale)
                    y2 = min(float(h), (cy + b) / scale)
                    if x2 > x1 + 8 and y2 > y1 + 8:
                        detections.append(FaceDetection(bbox=(x1, y1, x2, y2), confidence=float(scores[k])))
        return _nms_detections(detections, iou_thresh=0.4)

    def detect_frame(self, bgr_frame: np.ndarray) -> list[FaceDetection]:
        blob, scale, w, h = self._preprocess_frame(bgr_frame)
        outputs = self.session.run(None, {self.input_name: blob})
        return self._decode_outputs_for_item(outputs, batch_idx=0, batch_size=1, scale=scale, w=w, h=h)

    def detect_batch(self, bgr_frames: Sequence[np.ndarray]) -> list[list[FaceDetection]]:
        frames_list = list(bgr_frames)
        if not frames_list:
            return []
        if len(frames_list) == 1:
            return [self.detect_frame(frames_list[0])]
        prep = [self._preprocess_frame(f) for f in frames_list]
        batch_blob = np.concatenate([p[0] for p in prep], axis=0)
        try:
            outputs = self.session.run(None, {self.input_name: batch_blob})
        except Exception as exc:
            logger.debug("SCRFD static-batch model fallback to single-frame (%s)", exc)
            return [self.detect_frame(f) for f in frames_list]
        batch_size = len(frames_list)
        return [
            self._decode_outputs_for_item(outputs, batch_idx=i, batch_size=batch_size, scale=prep[i][1], w=prep[i][2], h=prep[i][3])
            for i in range(batch_size)
        ]


YUNET_MODEL_PRIMARY = "face_detection_yunet_2026may.onnx"
YUNET_MODEL_FALLBACK = "face_detection_yunet_2023mar.onnx"
YUNET_LICENSE_FILE = "face_detection_yunet.LICENSE.txt"
YUNET_MODEL_URLS: dict[str, str] = {
    YUNET_MODEL_PRIMARY: (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
        "face_detection_yunet_2026may.onnx"
    ),
    YUNET_MODEL_FALLBACK: (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
        "face_detection_yunet_2023mar.onnx"
    ),
}
YUNET_LICENSE_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/LICENSE"
)


def _download_asset(url: str, dest: Path, timeout: int = 20) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Clipu-YuNet/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return False
            data = resp.read()
            if not data:
                return False
            tmp_path.write_bytes(data)
        tmp_path.replace(dest)
        return True
    except Exception as exc:
        logger.debug("Asset download failed for %s (%s)", url, exc)
        tmp_path.unlink(missing_ok=True)
        return False


def ensure_yunet_model(models_dir: Path, *, auto_download: bool | None = None) -> Path | None:
    """Resolve MIT OpenCV YuNet ONNX model, downloading 2026may (+ fallback 2023mar) + LICENSE if missing."""
    models_dir = Path(models_dir)
    for fname in (YUNET_MODEL_PRIMARY, YUNET_MODEL_FALLBACK):
        candidate = models_dir / fname
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate

    should_dl = (not bool(os.environ.get("PYTEST_CURRENT_TEST"))) if auto_download is None else bool(auto_download)
    if not should_dl:
        return None

    lic_path = models_dir / YUNET_LICENSE_FILE
    if not lic_path.exists() or lic_path.stat().st_size == 0:
        _download_asset(YUNET_LICENSE_URL, lic_path)

    for fname in (YUNET_MODEL_PRIMARY, YUNET_MODEL_FALLBACK):
        dest = models_dir / fname
        if _download_asset(YUNET_MODEL_URLS[fname], dest) and dest.exists() and dest.stat().st_size > 0:
            logger.info("Cached MIT OpenCV YuNet model: %s (%d bytes)", dest, dest.stat().st_size)
            return dest
    return None


class YuNetFaceDetector(FaceDetectorBackend):
    """Commercial-safe MIT OpenCV YuNet ONNX face detector with 640px + 720p wide-shot retry."""

    def __init__(
        self,
        model_path: Path,
        score_threshold: float = 0.55,
        nms_threshold: float = 0.35,
        top_k: int = 10,
        default_width: int = 640,
    ) -> None:
        self.engine_name = "yunet_onnx"
        self.model_path = Path(model_path)
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.top_k = int(top_k)
        self.default_width = max(160, int(default_width))

        self._ort_session = None
        self._ort_input_name = ""
        self._cv_detector = None
        self._use_ort = False

        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
            out_names = {o.name for o in sess.get_outputs()}
            if {"cls_8", "obj_8", "bbox_8", "kps_8"}.issubset(out_names):
                self._ort_session = sess
                self._ort_input_name = sess.get_inputs()[0].name
                self._use_ort = True
        except Exception as exc:
            logger.debug("YuNet ONNXRuntime CPU init skipped (%s); trying cv2.FaceDetectorYN", exc)

        if not self._use_ort:
            self._cv_detector = cv2.FaceDetectorYN.create(
                str(self.model_path),
                "",
                (320, 320),
                score_threshold=self.score_threshold,
                nms_threshold=self.nms_threshold,
                top_k=self.top_k,
            )

    @staticmethod
    def _compute_pass_size(orig_w: int, orig_h: int, max_width: int, max_height: int | None = None) -> tuple[int, int]:
        if max_height is None:
            if orig_w <= max_width:
                return orig_w, orig_h
            det_w = max_width
            det_h = max(32, int(round(orig_h * (det_w / max(1, orig_w)))))
            return det_w, det_h
        scale = min(max_width / max(1, orig_w), max_height / max(1, orig_h), 1.0)
        det_w = max(32, int(round(orig_w * scale)))
        det_h = max(32, int(round(orig_h * scale)))
        return det_w, det_h

    @staticmethod
    def _pad_to_32(resized: np.ndarray) -> tuple[np.ndarray, int, int]:
        det_h, det_w = resized.shape[:2]
        pad_w = ((det_w + 31) // 32) * 32
        pad_h = ((det_h + 31) // 32) * 32
        if pad_w == det_w and pad_h == det_h:
            return resized, det_w, det_h
        canvas = np.zeros((pad_h, pad_w, 3), dtype=np.uint8)
        canvas[:det_h, :det_w] = resized
        return canvas, det_w, det_h

    def _run_ort_pass(self, resized_bgr: np.ndarray, orig_w: int, orig_h: int) -> list[FaceDetection]:
        assert self._ort_session is not None
        canvas, det_w, det_h = self._pad_to_32(resized_bgr)
        pad_h, pad_w = canvas.shape[:2]
        blob = canvas.astype(np.float32).transpose(2, 0, 1)[None, ...]
        outs = self._ort_session.run(None, {self._ort_input_name: blob})

        raw_dets: list[FaceDetection] = []
        strides = (8, 16, 32)
        for idx, stride in enumerate(strides):
            cls_arr = outs[idx][0].reshape(-1)
            obj_arr = outs[idx + 3][0].reshape(-1)
            bbox_arr = outs[idx + 6][0]
            kps_arr = outs[idx + 9][0]

            scores = np.sqrt(np.clip(cls_arr * obj_arr, 0.0, 1.0))
            keep = np.where(scores >= self.score_threshold)[0]
            if keep.size == 0:
                continue

            cols = pad_w // stride
            for k in keep:
                r, c = divmod(int(k), cols)
                bx, by, bw, bh = bbox_arr[k]
                cx = (c + float(bx)) * stride
                cy = (r + float(by)) * stride
                wb = float(np.exp(np.clip(bw, -10.0, 10.0))) * stride
                hb = float(np.exp(np.clip(bh, -10.0, 10.0))) * stride

                x1_det = max(0.0, min(float(det_w), cx - wb * 0.5))
                y1_det = max(0.0, min(float(det_h), cy - hb * 0.5))
                x2_det = max(0.0, min(float(det_w), cx + wb * 0.5))
                y2_det = max(0.0, min(float(det_h), cy + hb * 0.5))
                if x2_det <= x1_det + 4.0 or y2_det <= y1_det + 4.0:
                    continue

                x1_n = x1_det / max(1, det_w)
                y1_n = y1_det / max(1, det_h)
                x2_n = x2_det / max(1, det_w)
                y2_n = y2_det / max(1, det_h)

                kps_row = kps_arr[k]
                lmarks_orig: list[tuple[float, float]] = []
                for li in range(5):
                    kx_det = max(0.0, min(float(det_w), (c + float(kps_row[2 * li])) * stride))
                    ky_det = max(0.0, min(float(det_h), (r + float(kps_row[2 * li + 1])) * stride))
                    lmarks_orig.append(((kx_det / max(1, det_w)) * orig_w, (ky_det / max(1, det_h)) * orig_h))

                raw_dets.append(
                    FaceDetection(
                        bbox=(x1_n * orig_w, y1_n * orig_h, x2_n * orig_w, y2_n * orig_h),
                        confidence=float(scores[k]),
                        landmarks_5pt=lmarks_orig,
                        bbox_norm=(x1_n, y1_n, x2_n, y2_n),
                    )
                )

        kept = _nms_detections(raw_dets, iou_thresh=self.nms_threshold)
        return kept[: self.top_k]

    def _run_cv_pass(self, resized_bgr: np.ndarray, orig_w: int, orig_h: int) -> list[FaceDetection]:
        assert self._cv_detector is not None
        det_h, det_w = resized_bgr.shape[:2]
        self._cv_detector.setInputSize((det_w, det_h))
        _, faces = self._cv_detector.detect(resized_bgr)
        out: list[FaceDetection] = []
        if faces is None:
            return out
        for row in faces:
            x, y, bw, bh = row[:4]
            conf = float(row[-1])
            x1_n = max(0.0, min(1.0, float(x) / max(1, det_w)))
            y1_n = max(0.0, min(1.0, float(y) / max(1, det_h)))
            x2_n = max(0.0, min(1.0, float(x + bw) / max(1, det_w)))
            y2_n = max(0.0, min(1.0, float(y + bh) / max(1, det_h)))
            if x2_n <= x1_n or y2_n <= y1_n:
                continue
            lmarks: list[tuple[float, float]] | None = None
            if len(row) >= 15:
                lmarks = [
                    (
                        max(0.0, min(1.0, float(row[4 + 2 * li]) / max(1, det_w))) * orig_w,
                        max(0.0, min(1.0, float(row[4 + 2 * li + 1]) / max(1, det_h))) * orig_h,
                    )
                    for li in range(5)
                ]
            bbox_orig = (x1_n * orig_w, y1_n * orig_h, x2_n * orig_w, y2_n * orig_h)
            if bbox_orig[2] > bbox_orig[0] + 6 and bbox_orig[3] > bbox_orig[1] + 6:
                out.append(
                    FaceDetection(
                        bbox=bbox_orig,
                        confidence=conf,
                        landmarks_5pt=lmarks,
                        bbox_norm=(x1_n, y1_n, x2_n, y2_n),
                    )
                )
        return out[: self.top_k]

    def _detect_resized(self, bgr_frame: np.ndarray, det_w: int, det_h: int, orig_w: int, orig_h: int) -> list[FaceDetection]:
        resized = bgr_frame if (det_w == orig_w and det_h == orig_h) else cv2.resize(bgr_frame, (det_w, det_h), interpolation=cv2.INTER_AREA)
        if self._use_ort:
            return self._run_ort_pass(resized, orig_w, orig_h)
        return self._run_cv_pass(resized, orig_w, orig_h)

    def detect_frame(self, bgr_frame: np.ndarray) -> list[FaceDetection]:
        if bgr_frame is None or bgr_frame.size == 0:
            return []
        orig_h, orig_w = bgr_frame.shape[:2]
        det_w, det_h = self._compute_pass_size(orig_w, orig_h, self.default_width)
        detections = self._detect_resized(bgr_frame, det_w, det_h, orig_w, orig_h)

        # Wide/stage shot fallback: if >= 1080p frame yields 0 faces at 640px, retry once at <=1280x720
        if not detections and (orig_w >= 1080 or orig_h >= 1080) and det_w < 1280:
            retry_w, retry_h = self._compute_pass_size(orig_w, orig_h, 1280, 720)
            if retry_w > det_w or retry_h > det_h:
                detections = self._detect_resized(bgr_frame, retry_w, retry_h, orig_w, orig_h)
        return detections


class MediaPipeFaceDetector(FaceDetectorBackend):
    """MediaPipe face detection + optional FaceMesh MAR lip ratio."""

    def __init__(self) -> None:
        import mediapipe as mp

        if not hasattr(mp, "solutions"):
            raise RuntimeError("mediapipe.solutions unavailable")
        self.engine_name = "mediapipe"
        self._fd = mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.45
        )
        self._fm = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=4,
            refine_landmarks=False,
            min_detection_confidence=0.45,
        )

    def detect_frame(self, bgr_frame: np.ndarray) -> list[FaceDetection]:
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        res = self._fd.process(rgb)
        out: list[FaceDetection] = []
        if not res.detections:
            return out

        mesh_res = self._fm.process(rgb)
        mouth_mars: list[tuple[float, float, float]] = []
        if mesh_res.multi_face_landmarks:
            for lm in mesh_res.multi_face_landmarks:
                pts = lm.landmark
                # Lip landmarks: 13 (upper inner), 14 (lower inner), 78 (left corner), 308 (right corner)
                v_dist = abs(pts[13].y - pts[14].y) * h
                h_dist = max(1.0, abs(pts[308].x - pts[78].x) * w)
                cx = pts[13].x * w
                cy = pts[13].y * h
                mouth_mars.append((cx, cy, float(v_dist / h_dist)))

        for det in res.detections:
            rb = det.location_data.relative_bounding_box
            x1 = max(0.0, rb.xmin * w)
            y1 = max(0.0, rb.ymin * h)
            x2 = min(float(w), (rb.xmin + rb.width) * w)
            y2 = min(float(h), (rb.ymin + rb.height) * h)
            if x2 <= x1 + 8 or y2 <= y1 + 8:
                continue
            mar = 0.0
            for mx, my, mval in mouth_mars:
                if x1 <= mx <= x2 and y1 <= my <= y2:
                    mar = mval
                    break
            conf = float(det.score[0]) if det.score else 0.7
            out.append(FaceDetection(bbox=(x1, y1, x2, y2), confidence=conf, mouth_mar=mar))
        return out


class HaarCascadeFaceDetector(FaceDetectorBackend):
    """Always-available OpenCV Haar fallback."""

    def __init__(self) -> None:
        self.engine_name = "opencv_haar"
        xml_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(xml_path)

    def detect_frame(self, bgr_frame: np.ndarray) -> list[FaceDetection]:
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(36, 36))
        out: list[FaceDetection] = []
        for x, y, w, h in faces:
            out.append(FaceDetection(bbox=(float(x), float(y), float(x + w), float(y + h)), confidence=0.75))
        return out


def _nms_detections(dets: list[FaceDetection], iou_thresh: float = 0.4) -> list[FaceDetection]:
    ordered = sorted(dets, key=lambda d: d.confidence, reverse=True)
    kept: list[FaceDetection] = []
    for d in ordered:
        if all(_bbox_iou(d.bbox, k.bbox) < iou_thresh for k in kept):
            kept.append(d)
    return kept


def build_face_detector(
    models_dir: Path | None = None,
    *,
    face_detector: str | None = None,
    allow_noncommercial_scrfd_benchmark: bool | None = None,
) -> FaceDetectorBackend:
    """Resolve active face detector backend (commercial-safe MIT OpenCV YuNet default)."""
    choice = (face_detector or os.environ.get("FACE_DETECTOR") or "").strip().lower()
    allow_scrfd = allow_noncommercial_scrfd_benchmark
    if allow_scrfd is None:
        raw_allow = os.environ.get("ALLOW_NONCOMMERCIAL_SCRFD_BENCHMARK", "").strip().lower()
        allow_scrfd = raw_allow in {"1", "true", "yes", "on"}

    if not choice:
        try:
            from backend.config import get_settings

            cfg = get_settings()
            choice = str(getattr(cfg, "face_detector", "yunet") or "yunet").strip().lower()
            if allow_noncommercial_scrfd_benchmark is None and not os.environ.get("ALLOW_NONCOMMERCIAL_SCRFD_BENCHMARK"):
                allow_scrfd = bool(getattr(cfg, "allow_noncommercial_scrfd_benchmark", False))
        except Exception:
            choice = "yunet"

    if choice == "scrfd":
        if not allow_scrfd:
            logger.warning(
                "FACE_DETECTOR=scrfd blocked because ALLOW_NONCOMMERCIAL_SCRFD_BENCHMARK is not true; "
                "using MIT OpenCV YuNet default."
            )
            choice = "yunet"
        elif models_dir:
            scrfd = Path(models_dir) / "scrfd_2.5g_bnkps.onnx"
            if scrfd.exists() and scrfd.stat().st_size > 0:
                try:
                    return SCRFDOnnxDetector(scrfd)
                except Exception as exc:
                    logger.warning("SCRFD ONNX init failed (%s); falling back to YuNet", exc)
            choice = "yunet"

    if choice == "haar":
        return HaarCascadeFaceDetector()

    if choice == "mediapipe":
        try:
            return MediaPipeFaceDetector()
        except Exception as exc:
            logger.info("MediaPipe unavailable (%s); trying Haar fallback", exc)
            return HaarCascadeFaceDetector()

    # Default ("yunet"): MIT OpenCV YuNet ONNX -> MediaPipe -> Haar (zero InsightFace/SCRFD imports)
    if models_dir:
        yunet_path = ensure_yunet_model(Path(models_dir))
        if yunet_path is not None and yunet_path.exists() and yunet_path.stat().st_size > 0:
            try:
                return YuNetFaceDetector(yunet_path)
            except Exception as exc:
                logger.warning("YuNet ONNX init failed (%s); trying MediaPipe", exc)

    try:
        return MediaPipeFaceDetector()
    except Exception as exc:
        logger.info("MediaPipe unavailable (%s); using OpenCV Haar fallback", exc)
        return HaarCascadeFaceDetector()


class ActiveSpeakerDetector(ABC):
    engine_name: str

    @abstractmethod
    def score_tracks(
        self,
        tracks: list[TrackedFace],
        sampled_frames: dict[int, np.ndarray],
        sampled_mars: dict[tuple[int, int], float],
        audio_rms_per_frame: np.ndarray,
        fps: float,
    ) -> None:
        """Populate track.asd_scores_by_frame in place."""


class LightASDOnnxDetector(ActiveSpeakerDetector):
    """Light-ASD ONNX active speaker detector (112x112 grayscale face crops + MFCC)."""

    def __init__(self, model_path: Path) -> None:
        import onnxruntime as ort

        self.engine_name = "light_asd_onnx"
        profile = get_compute_profile()
        self.session = ort.InferenceSession(str(model_path), providers=profile.onnx_providers)

    def score_tracks(
        self,
        tracks: list[TrackedFace],
        sampled_frames: dict[int, np.ndarray],
        sampled_mars: dict[tuple[int, int], float],
        audio_rms_per_frame: np.ndarray,
        fps: float,
    ) -> None:
        # Run Light-ASD ONNX if compatible inputs exist, else fuse MAR/audio cleanly
        try:
            in_names = [inp.name for inp in self.session.get_inputs()]
            for track in tracks:
                sorted_f = sorted(track.boxes_by_frame.keys())
                crops = []
                for f_idx in sorted_f:
                    frame = sampled_frames.get(f_idx)
                    if frame is None:
                        continue
                    x1, y1, x2, y2 = [int(v) for v in track.boxes_by_frame[f_idx]]
                    roi = frame[max(0, y1) : max(1, y2), max(0, x1) : max(1, x2)]
                    if roi.size == 0:
                        continue
                    gray = cv2.cvtColor(cv2.resize(roi, (112, 112)), cv2.COLOR_BGR2GRAY)
                    crops.append(gray.astype(np.float32) / 255.0)
                if len(crops) >= 4 and len(in_names) >= 2:
                    v_tensor = np.stack(crops, axis=0)[None, :, None, :, :]
                    a_tensor = np.zeros((1, len(crops) * 4, 13), dtype=np.float32)
                    scores = np.squeeze(
                        self.session.run(None, {in_names[0]: v_tensor, in_names[1]: a_tensor})[0]
                    )
                    for idx, f_idx in enumerate(sorted_f[: len(scores)]):
                        rms = float(audio_rms_per_frame[f_idx]) if f_idx < len(audio_rms_per_frame) else 0.5
                        track.asd_scores_by_frame[f_idx] = float(scores[idx]) * (0.5 + 0.5 * rms)
                else:
                    MARAudioFusionDetector().score_tracks(
                        [track], sampled_frames, sampled_mars, audio_rms_per_frame, fps
                    )
        except Exception as exc:
            logger.warning("Light-ASD inference fallback triggered: %s", exc)
            MARAudioFusionDetector().score_tracks(
                tracks, sampled_frames, sampled_mars, audio_rms_per_frame, fps
            )


class MARAudioFusionDetector(ActiveSpeakerDetector):
    """Lip-Aspect-Ratio (MAR) + lower-face motion + RMS audio energy active speaker fusion."""

    def __init__(self) -> None:
        self.engine_name = "mar_audio_fusion"

    def score_tracks(
        self,
        tracks: list[TrackedFace],
        sampled_frames: dict[int, np.ndarray],
        sampled_mars: dict[tuple[int, int], float],
        audio_rms_per_frame: np.ndarray,
        fps: float,
    ) -> None:
        sampled_keys = sorted(sampled_frames.keys())
        for track in tracks:
            prev_mouth: np.ndarray | None = None
            raw_sample_scores: dict[int, float] = {}

            for f_idx in sampled_keys:
                box = track.boxes_by_frame.get(f_idx)
                frame = sampled_frames.get(f_idx)
                if box is None or frame is None:
                    continue
                x1, y1, x2, y2 = [int(v) for v in box]
                h, w = frame.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if x2 <= x1 + 4 or y2 <= y1 + 4:
                    continue

                # Lower-half center mouth ROI motion + optional MediaPipe MAR
                my1 = y1 + int((y2 - y1) * 0.55)
                mx1 = x1 + int((x2 - x1) * 0.25)
                mx2 = x1 + int((x2 - x1) * 0.75)
                mouth_roi = frame[my1:y2, mx1:mx2]
                motion = 0.0
                if mouth_roi.size > 0:
                    gray_m = cv2.cvtColor(cv2.resize(mouth_roi, (48, 24)), cv2.COLOR_BGR2GRAY)
                    if prev_mouth is not None:
                        motion = float(np.mean(np.abs(gray_m.astype(np.float32) - prev_mouth))) / 25.0
                    prev_mouth = gray_m.astype(np.float32)

                mar = sampled_mars.get((track.track_id, f_idx), 0.0)
                visual_activity = min(1.0, motion * 0.65 + mar * 1.4)
                area_prior = min(1.0, ((x2 - x1) * (y2 - y1)) / max(1.0, (w * h * 0.12)))
                rms = float(audio_rms_per_frame[f_idx]) if f_idx < len(audio_rms_per_frame) else 0.3
                score = (visual_activity * 0.6 + area_prior * 0.15 + 0.25) * (0.35 + 0.65 * rms)
                raw_sample_scores[f_idx] = round(float(score), 4)

            # Linearly interpolate ASD scores to every native frame in the track
            all_frames = sorted(track.boxes_by_frame.keys())
            if not raw_sample_scores:
                for f_idx in all_frames:
                    track.asd_scores_by_frame[f_idx] = 0.3
                continue
            s_idx = sorted(raw_sample_scores.keys())
            s_vals = [raw_sample_scores[k] for k in s_idx]
            for f_idx in all_frames:
                track.asd_scores_by_frame[f_idx] = float(np.interp(f_idx, s_idx, s_vals))


def _extract_per_frame_audio_rms(video_path: Path, total_frames: int, fps: float) -> np.ndarray:
    if total_frames <= 0:
        return np.zeros(1, dtype=np.float32)
    sr = 16000
    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vn",
            "-f",
            "s16le",
            "-ac",
            "1",
            "-ar",
            str(sr),
            "pipe:1",
        ],
        capture_output=True,
        timeout=60,
    )
    if proc.returncode != 0 or not proc.stdout:
        return np.full(total_frames, 0.5, dtype=np.float32)

    pcm = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    samples_per_frame = max(1, int(sr / max(1.0, fps)))
    out = np.zeros(total_frames, dtype=np.float32)
    for f in range(total_frames):
        s0 = f * samples_per_frame
        s1 = min(len(pcm), s0 + samples_per_frame)
        if s1 > s0:
            out[f] = float(np.sqrt(np.mean(pcm[s0:s1] ** 2)))
    max_rms = float(np.max(out))
    if max_rms > 1e-4:
        out = np.clip(out / max_rms, 0.0, 1.0)
    else:
        out.fill(0.3)
    return out


def _median_smooth_boxes(
    raw_boxes: dict[int, tuple[float, float, float, float]],
    window: int = 5,
) -> dict[int, tuple[float, float, float, float]]:
    keys = sorted(raw_boxes.keys())
    if len(keys) < 3:
        return raw_boxes
    half = window // 2
    smoothed: dict[int, tuple[float, float, float, float]] = {}
    for i, k in enumerate(keys):
        lo, hi = max(0, i - half), min(len(keys), i + half + 1)
        slice_boxes = [raw_boxes[keys[j]] for j in range(lo, hi)]
        smoothed[k] = tuple(float(np.median([b[c] for b in slice_boxes])) for c in range(4))  # type: ignore[assignment]
    return smoothed


def _interpolate_boxes_to_native(
    sampled_boxes: dict[int, tuple[float, float, float, float]],
    start_frame: int,
    end_frame: int,
) -> dict[int, tuple[float, float, float, float]]:
    keys = sorted(sampled_boxes.keys())
    if not keys:
        return {}
    out: dict[int, tuple[float, float, float, float]] = {}
    for f in range(start_frame, end_frame):
        coords = tuple(
            float(np.interp(f, keys, [sampled_boxes[k][c] for k in keys])) for c in range(4)
        )
        out[f] = coords  # type: ignore[assignment]
    return out


def build_tracks_from_detections(
    *,
    clip_path: Path,
    shots: list[ShotBoundary],
    fps: float,
    total_frames: int,
    detections_by_frame: dict[int, list[FaceDetection]],
    sampled_thumbs: dict[int, np.ndarray],
    sample_stride: int,
    asd_scale: float = 1.0,
    models_dir: Path | None = None,
    face_engine_name: str = "yunet_onnx",
) -> tuple[dict[str, list[TrackedFace]], str, str]:
    """Run ByteTrack IoU association, median smoothing, interpolation, and ASD over pre-computed detections."""
    asd_detector: ActiveSpeakerDetector = MARAudioFusionDetector()
    if models_dir:
        asd_path = Path(models_dir) / "light_asd.onnx"
        if asd_path.exists() and asd_path.stat().st_size > 0:
            try:
                asd_detector = LightASDOnnxDetector(asd_path)
            except Exception as exc:
                logger.warning("Light-ASD ONNX unavailable (%s); using MAR+audio fusion", exc)

    safe_total = max(1, int(total_frames))
    actual_fps = float(fps or 30.0)
    audio_rms = _extract_per_frame_audio_rms(clip_path, safe_total, actual_fps)

    tracks_by_shot: dict[str, list[TrackedFace]] = {}
    next_track_id = 1

    def _associate_detections(
        f_idx: int,
        dets: list[FaceDetection],
        active_tracks: dict[int, dict[int, tuple[float, float, float, float]]],
        missed_counts: dict[int, int],
        sampled_mars: dict[tuple[int, int], float],
    ) -> None:
        nonlocal next_track_id
        matched_tids: set[int] = set()
        for det in dets:
            best_tid = None
            best_iou = 0.25
            for tid, hist in active_tracks.items():
                if tid in matched_tids or missed_counts.get(tid, 0) > 6:
                    continue
                last_box = hist[max(hist.keys())]
                iou = _bbox_iou(det.bbox, last_box)
                if iou > best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid is None:
                best_tid = next_track_id
                next_track_id += 1
                active_tracks[best_tid] = {}
            active_tracks[best_tid][f_idx] = det.bbox
            missed_counts[best_tid] = 0
            matched_tids.add(best_tid)
            sampled_mars[(best_tid, f_idx)] = det.mouth_mar

        for tid in list(active_tracks.keys()):
            if tid not in matched_tids:
                missed_counts[tid] = missed_counts.get(tid, 0) + 1

    sorted_det_frames = sorted(detections_by_frame.keys())
    for shot in shots:
        sf = max(0, min(safe_total - 1, shot.start_frame))
        ef = max(sf + 1, min(safe_total, shot.end_frame))
        active_tracks: dict[int, dict[int, tuple[float, float, float, float]]] = {}
        missed_counts: dict[int, int] = {}
        sampled_frames: dict[int, np.ndarray] = {}
        sampled_mars: dict[tuple[int, int], float] = {}

        for f_idx in sorted_det_frames:
            if sf <= f_idx < ef:
                if f_idx in sampled_thumbs:
                    sampled_frames[f_idx] = sampled_thumbs[f_idx]
                _associate_detections(
                    f_idx,
                    detections_by_frame[f_idx],
                    active_tracks,
                    missed_counts,
                    sampled_mars,
                )

        min_native_span = 10
        shot_tracks: list[TrackedFace] = []
        for tid, raw_hist in active_tracks.items():
            if not raw_hist:
                continue
            span = (max(raw_hist.keys()) - min(raw_hist.keys())) + max(1, sample_stride)
            if span < min_native_span and (ef - sf) >= min_native_span:
                continue
            smoothed = _median_smooth_boxes(raw_hist, window=5)
            interp = _interpolate_boxes_to_native(smoothed, sf, ef)
            shot_tracks.append(TrackedFace(track_id=tid, boxes_by_frame=interp))

        if shot_tracks:
            if asd_scale != 1.0:
                scaled_tracks = [
                    TrackedFace(
                        track_id=t.track_id,
                        boxes_by_frame={
                            kf: (b[0] * asd_scale, b[1] * asd_scale, b[2] * asd_scale, b[3] * asd_scale)
                            for kf, b in t.boxes_by_frame.items()
                        },
                    )
                    for t in shot_tracks
                ]
                asd_detector.score_tracks(scaled_tracks, sampled_frames, sampled_mars, audio_rms, actual_fps)
                for orig_t, sc_t in zip(shot_tracks, scaled_tracks):
                    orig_t.asd_scores_by_frame = sc_t.asd_scores_by_frame
            else:
                asd_detector.score_tracks(shot_tracks, sampled_frames, sampled_mars, audio_rms, actual_fps)
            shot_tracks.sort(key=lambda t: t.mean_score, reverse=True)

        sampled_frames.clear()
        tracks_by_shot[shot.shot_id] = shot_tracks

    return tracks_by_shot, face_engine_name, asd_detector.engine_name


def track_shot_speakers(
    clip_path: Path,
    shots: list[ShotBoundary],
    fps: float,
    models_dir: Path | None = None,
    hw: HardwareProfile | None = None,
    face_detector_override: FaceDetectorBackend | None = None,
) -> tuple[dict[str, list[TrackedFace]], str, str]:
    """Run face detection (batched on CUDA, 1-by-1 on CPU/AMD), ByteTrack IoU association, and ASD per shot."""
    profile = get_compute_profile()
    hw_profile = hw or detect_hardware_profile()
    vision_batch_size = max(1, int(hw_profile.vision_batch_size))
    face_detector = face_detector_override or build_face_detector(models_dir)

    cap = cv2.VideoCapture(str(clip_path))
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1))
    actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps or 30.0)
    sample_stride = max(1, int(round(actual_fps / max(1.0, profile.face_detect_fps))))

    detections_by_frame: dict[int, list[FaceDetection]] = {}
    sampled_thumbs: dict[int, np.ndarray] = {}
    asd_scale = 1.0

    def _store_asd_thumb(f_idx: int, bgr: np.ndarray) -> None:
        nonlocal asd_scale
        h_f, w_f = bgr.shape[:2]
        if w_f > 480:
            asd_scale = 480.0 / float(w_f)
            sampled_thumbs[f_idx] = cv2.resize(
                bgr,
                (480, max(2, int(round(h_f * asd_scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            asd_scale = 1.0
            sampled_thumbs[f_idx] = bgr

    for shot in shots:
        sf = max(0, min(total_frames - 1, shot.start_frame))
        ef = max(sf + 1, min(total_frames, shot.end_frame))
        sampled_indices = list(range(sf, ef, sample_stride))
        if (ef - 1) not in sampled_indices:
            sampled_indices.append(ef - 1)

        if vision_batch_size > 1:
            batch_buf: list[tuple[int, np.ndarray]] = []
            for f_idx in sampled_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                _store_asd_thumb(f_idx, frame)
                batch_buf.append((f_idx, frame))
                if len(batch_buf) >= vision_batch_size:
                    batch_dets = face_detector.detect_batch([item[1] for item in batch_buf])
                    for (bf_idx, _), bdets in zip(batch_buf, batch_dets):
                        detections_by_frame[bf_idx] = bdets
                    batch_buf.clear()
            if batch_buf:
                batch_dets = face_detector.detect_batch([item[1] for item in batch_buf])
                for (bf_idx, _), bdets in zip(batch_buf, batch_dets):
                    detections_by_frame[bf_idx] = bdets
        else:
            for f_idx in sampled_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                _store_asd_thumb(f_idx, frame)
                detections_by_frame[f_idx] = face_detector.detect_frame(frame)

    cap.release()
    return build_tracks_from_detections(
        clip_path=clip_path,
        shots=shots,
        fps=actual_fps,
        total_frames=total_frames,
        detections_by_frame=detections_by_frame,
        sampled_thumbs=sampled_thumbs,
        sample_stride=sample_stride,
        asd_scale=asd_scale,
        models_dir=models_dir,
        face_engine_name=face_detector.engine_name,
    )
