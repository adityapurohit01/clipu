"""Verification suite for GPU parallelism scaling, batched STT/vision, fan-out isolation & health."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.database import init_db, reset_db_globals
from backend.main import app
from backend.system.health import clear_health_cache
from worker.hardware import (
    HardwareProfile,
    clear_hardware_cache,
    detect_hardware_profile,
    resolve_hardware_profile,
)
from worker.highlights import HighlightCandidate
from worker.ingest import MediaMetadata
from worker.manifest import CaptionWord, EDLSegment, ShotSpec, VideoDimensions, ViralityAxes
from worker.pipeline import run_full_pipeline
from worker.shots import ShotBoundary
from worker.tracker import FaceDetection, FaceDetectorBackend, SCRFDOnnxDetector, track_shot_speakers
from worker.transcribe import TranscriptResult, TranscriptWord, transcribe_local_faster_whisper


def _make_synthetic_clip(path: Path, frames: int = 12, fps: int = 12) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    dur = max(1.0, frames / float(fps))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    raw_silent = path.with_name("silent_tmp.mp4")
    writer = cv2.VideoWriter(str(raw_silent), fourcc, float(fps), (320, 240))
    for i in range(frames):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        x0 = 40 + i * 12
        cv2.rectangle(frame, (x0, 40), (x0 + 60, 120), (200, 180, 160), -1)
        writer.write(frame)
    writer.release()

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(raw_silent),
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=44100:duration={dur}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
        timeout=60,
    )
    raw_silent.unlink(missing_ok=True)
    return path


def test_1_cpu_and_igpu_laptop_resolve_sequential_defaults():
    cpu_hw = resolve_hardware_profile(
        video_encoder="libx264",
        stt_device="cpu",
        cuda_available=False,
        cuda_vram_mb=0,
        onnx_providers=["CPUExecutionProvider"],
        cpu_count=16,
        storage_backend="local",
    )
    assert cpu_hw.clip_render_workers == 1
    assert cpu_hw.stt_batch_size == 1
    assert cpu_hw.vision_batch_size == 1
    assert cpu_hw.upload_workers == 1
    assert cpu_hw.ffmpeg_threads_per_worker == 16

    amd_hw = resolve_hardware_profile(
        video_encoder="h264_amf",
        stt_device="cpu",
        cuda_available=False,
        cuda_vram_mb=0,
        onnx_providers=["DmlExecutionProvider", "CPUExecutionProvider"],
        cpu_count=8,
        storage_backend="local",
    )
    assert amd_hw.clip_render_workers == 1
    assert amd_hw.stt_batch_size == 1
    assert amd_hw.vision_batch_size == 1
    assert amd_hw.upload_workers == 1
    assert amd_hw.ffmpeg_threads_per_worker == 8


def test_2_nvidia_l4_and_t4_unlock_gpu_parallelism_and_safe_threads():
    l4 = resolve_hardware_profile(
        video_encoder="h264_nvenc",
        stt_device="cuda",
        cuda_available=True,
        cuda_vram_mb=24576,
        onnx_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        cpu_count=8,
        storage_backend="r2",
    )
    assert l4.clip_render_workers >= 4
    assert l4.clip_render_workers == 6  # min(6, 8)
    assert l4.stt_batch_size == 16
    assert l4.vision_batch_size == 16
    assert l4.upload_workers == 4
    assert l4.ffmpeg_threads_per_worker == max(1, 8 // l4.clip_render_workers)

    # Tiny 4-vCPU L4 keeps >= 4 workers and >= 1 thread/worker
    l4_small_cpu = resolve_hardware_profile(
        video_encoder="h264_nvenc",
        stt_device="cuda",
        cuda_available=True,
        cuda_vram_mb=24576,
        onnx_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        cpu_count=4,
        storage_backend="r2",
    )
    assert l4_small_cpu.clip_render_workers == 4
    assert l4_small_cpu.ffmpeg_threads_per_worker == 1

    # T4 16 GB VRAM -> 3 clip workers, stt batch 16
    t4 = resolve_hardware_profile(
        video_encoder="h264_nvenc",
        stt_device="cuda",
        cuda_available=True,
        cuda_vram_mb=15360,
        onnx_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        cpu_count=6,
        storage_backend="local",
    )
    assert t4.clip_render_workers == 3
    assert t4.stt_batch_size == 16
    assert t4.vision_batch_size == 16
    assert t4.ffmpeg_threads_per_worker == 2

    # Env overrides respected when > 0
    overridden = resolve_hardware_profile(
        video_encoder="libx264",
        stt_device="cpu",
        cuda_available=False,
        cuda_vram_mb=0,
        onnx_providers=["CPUExecutionProvider"],
        cpu_count=8,
        clip_render_workers_override=2,
        stt_batch_size_override=4,
        vision_batch_size_override=8,
    )
    assert overridden.clip_render_workers == 2
    assert overridden.stt_batch_size == 4
    assert overridden.vision_batch_size == 8
    assert overridden.ffmpeg_threads_per_worker == 4


@pytest.mark.asyncio
async def test_3_parallel_clip_fanout_executes_concurrently_and_isolates_failure(tmp_path, monkeypatch):
    import worker.pipeline as pipe_mod

    src = _make_synthetic_clip(tmp_path / "src.mp4", frames=24, fps=12)

    gpu_hw = resolve_hardware_profile(
        video_encoder="h264_nvenc",
        stt_device="cuda",
        cuda_available=True,
        cuda_vram_mb=24576,
        onnx_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        cpu_count=8,
        storage_backend="local",
        clip_render_workers_override=4,
    )
    monkeypatch.setattr(pipe_mod, "log_hardware_profile_once", lambda _s=None: gpu_hw)

    def fake_ingest(source_type, source_value, job_dir, adapter=None):
        audio = job_dir / "audio_16k_mono.mp3"
        audio.write_bytes(b"mp3")
        return (
            Path(source_value),
            MediaMetadata(width=320, height=240, fps=12.0, duration=2.0, has_audio=True, video_codec="h264"),
            audio,
        )

    async def fake_transcribe(audio_mp3, job_dir, settings=None, stt_mode="auto_cheap", stt_transport=None):
        return TranscriptResult(
            words=[TranscriptWord(word="Hello", start=0.1, end=0.5)],
            segments=[],
            energy_timeline=[0.4, 0.5],
            peak_seconds=[],
            duration=2.0,
            language="en",
            cost_usd=0.001,
        )

    def _cand(idx: int) -> HighlightCandidate:
        return HighlightCandidate(
            clip_id=f"clp_{idx:02d}",
            segments=[EDLSegment(source_start=0.0, source_end=1.8, role="body")],
            virality_score=85,
            virality_reason="Great moment",
            virality_axes=ViralityAxes(),
            hook_title=f"Hook {idx}",
            social_caption=f"Caption {idx}",
            source_start=0.0,
            source_end=1.8,
            clip_words=[TranscriptWord(word="Hello", start=0.1, end=0.5)],
        )

    async def fake_curate(**kwargs):
        return [_cand(1), _cand(2), _cand(3), _cand(4)]

    def fake_slice(source_video, candidates, **kwargs):
        out = []
        for c in candidates:
            cdir = tmp_path / "jobs" / "job_fan" / "clips" / c.clip_id
            cdir.mkdir(parents=True, exist_ok=True)
            clip_p = cdir / "source_clip.mp4"
            clip_p.write_bytes(src.read_bytes())
            out.append((c, clip_p))
        return out

    async def fake_route(**kwargs):
        from worker.layout_router import ShotLayoutDecision

        return {"s1": ShotLayoutDecision(shot_id="s1", layout="TRACK")}, "mock_vlm"

    monkeypatch.setattr(pipe_mod, "ingest_media", fake_ingest)
    monkeypatch.setattr(pipe_mod, "transcribe_and_analyze_audio", fake_transcribe)
    monkeypatch.setattr(pipe_mod, "curate_highlights", fake_curate)
    monkeypatch.setattr(pipe_mod, "slice_winning_clips", fake_slice)
    monkeypatch.setattr(pipe_mod, "route_shot_layouts", fake_route)
    monkeypatch.setattr(pipe_mod, "detect_shots", lambda **kw: ([ShotBoundary("s1", 0.0, 1.8, 0, 21)], "mock_sbd"))
    monkeypatch.setattr(pipe_mod, "track_shot_speakers", lambda **kw: ({"s1": []}, "mock_fd", "mock_asd"))
    monkeypatch.setattr(
        pipe_mod,
        "align_clip_words",
        lambda **kw: ([CaptionWord(id="w1", word="Hello", start=0.1, end=0.5)], "mock_align"),
    )

    active_lock = threading.Lock()
    active_count = 0
    peak_concurrent = 0
    thread_ids_seen: set[int] = set()
    recorded_threads_param: list[int | None] = []
    progress_loop_threads: set[int] = set()
    main_thread_id = threading.get_ident()

    def fake_render(
        manifest,
        source_clip_path,
        output_mp4_path,
        settings=None,
        generate_thumbnails=True,
        tracks_by_shot=None,
        energy_100ms=None,
        watermark=False,
        ffmpeg_threads=None,
    ):
        nonlocal active_count, peak_concurrent
        with active_lock:
            active_count += 1
            peak_concurrent = max(peak_concurrent, active_count)
            thread_ids_seen.add(threading.get_ident())
            recorded_threads_param.append(ffmpeg_threads)
        try:
            time.sleep(0.15)
            if manifest.clip_id == "clp_02":
                raise RuntimeError("Simulated single-clip failure on clp_02")
            output_mp4_path.write_bytes(b"mp4")
            return output_mp4_path
        finally:
            with active_lock:
                active_count -= 1

    monkeypatch.setattr(pipe_mod, "render_clip_from_manifest", fake_render)

    async def progress_cb(stage, pct, msg, cost=0.0):
        # Must always execute safely on main asyncio event loop thread (never shared across worker threads)
        progress_loop_threads.add(threading.get_ident())

    settings = Settings(STORAGE_DIR=tmp_path)
    _meta, _tr, outputs, _cost = await run_full_pipeline(
        job_id="job_fan",
        source_type="upload",
        source_value=str(src),
        target_clips=4,
        settings=settings,
        progress_cb=progress_cb,
    )

    assert peak_concurrent >= 2
    assert len(thread_ids_seen) >= 2
    assert [o.clip_id for o in outputs] == ["clp_01", "clp_03", "clp_04"]
    assert all(t == gpu_hw.ffmpeg_threads_per_worker for t in recorded_threads_param)
    assert progress_loop_threads == {main_thread_id}


def test_4_batched_face_detection_matches_sequential_identical_frames(tmp_path):
    clip_p = _make_synthetic_clip(tmp_path / "faces.mp4", frames=10, fps=10)
    shots = [ShotBoundary("s1", 0.0, 1.0, 0, 10)]

    class _CountingDetector(FaceDetectorBackend):
        engine_name = "mock_batched_scrfd"

        def __init__(self) -> None:
            self.batch_sizes_called: list[int] = []

        def detect_frame(self, bgr_frame: np.ndarray) -> list[FaceDetection]:
            self.batch_sizes_called.append(1)
            ys, xs = np.where(bgr_frame[:, :, 0] > 150)
            if len(xs) == 0:
                return []
            return [
                FaceDetection(
                    bbox=(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())),
                    confidence=0.95,
                )
            ]

        def detect_batch(self, bgr_frames):
            stacked = np.stack(list(bgr_frames), axis=0)
            assert stacked.ndim == 4 and stacked.shape[0] == len(bgr_frames)
            self.batch_sizes_called.append(int(stacked.shape[0]))
            out = []
            for fr in bgr_frames:
                ys, xs = np.where(fr[:, :, 0] > 150)
                if len(xs) == 0:
                    out.append([])
                else:
                    out.append(
                        [
                            FaceDetection(
                                bbox=(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())),
                                confidence=0.95,
                            )
                        ]
                    )
            return out

    cpu_hw = resolve_hardware_profile(
        video_encoder="libx264",
        stt_device="cpu",
        cuda_available=False,
        cuda_vram_mb=0,
        onnx_providers=["CPUExecutionProvider"],
        cpu_count=4,
        vision_batch_size_override=1,
    )
    gpu_hw = resolve_hardware_profile(
        video_encoder="h264_nvenc",
        stt_device="cuda",
        cuda_available=True,
        cuda_vram_mb=24576,
        onnx_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        cpu_count=8,
        vision_batch_size_override=4,
    )

    det_seq = _CountingDetector()
    tracks_seq, _, _ = track_shot_speakers(clip_p, shots, fps=10.0, hw=cpu_hw, face_detector_override=det_seq)

    det_bat = _CountingDetector()
    tracks_bat, _, _ = track_shot_speakers(clip_p, shots, fps=10.0, hw=gpu_hw, face_detector_override=det_bat)

    assert all(b == 1 for b in det_seq.batch_sizes_called)
    assert any(b > 1 for b in det_bat.batch_sizes_called)
    assert len(tracks_seq["s1"]) == len(tracks_bat["s1"]) == 1
    assert tracks_seq["s1"][0].boxes_by_frame == tracks_bat["s1"][0].boxes_by_frame

    # Also verify SCRFDOnnxDetector.detect_batch stacks (B, 3, 640, 640) in one session.run call
    det = SCRFDOnnxDetector.__new__(SCRFDOnnxDetector)
    det.engine_name = "scrfd_onnx"
    det.input_name = "input.1"
    det.input_size = 640

    seen_shapes: list[tuple[int, ...]] = []

    class _FakeSession:
        def run(self, _out, feed):
            arr = feed["input.1"]
            seen_shapes.append(tuple(arr.shape))
            b = arr.shape[0]
            outs = []
            for stride in (8, 16, 32):
                n = (640 // stride) ** 2
                outs.append(np.zeros((b, n, 1), dtype=np.float32))
            for stride in (8, 16, 32):
                n = (640 // stride) ** 2
                outs.append(np.zeros((b, n, 4), dtype=np.float32))
            return outs

    det.session = _FakeSession()
    sample_imgs = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(5)]
    res_batch = det.detect_batch(sample_imgs)
    assert len(res_batch) == 5
    assert seen_shapes == [(5, 3, 640, 640)]


def test_batched_cuda_whisper_oom_retries_batch4_then_cpu_fallback(tmp_path, monkeypatch):
    calls: list[dict[str, Any]] = []

    class _FakeSeg:
        text = "Hello world"
        start = 0.0
        end = 1.0
        words = [types.SimpleNamespace(word="Hello", start=0.1, end=0.4)]

    class _FakeWhisperModel:
        def __init__(self, model_size, device="cpu", compute_type="int8"):
            self.device = device
            self.compute_type = compute_type
            calls.append({"init_device": device, "compute_type": compute_type})

        def transcribe(self, audio_path, **kwargs):
            calls.append({"method": "model.transcribe", "device": self.device, **kwargs})
            return [_FakeSeg()], types.SimpleNamespace(language="en")

    class _FakeBatchedPipeline:
        def __init__(self, model):
            self.model = model

        def transcribe(self, audio_path, batch_size=16, **kwargs):
            calls.append({"method": "batched.transcribe", "batch_size": batch_size, **kwargs})
            if batch_size == 16:
                raise RuntimeError("CUDA out of memory")
            if batch_size == 4:
                raise RuntimeError("CUDA OOM again at batch 4")
            return [_FakeSeg()], types.SimpleNamespace(language="en")

    fake_mod = types.ModuleType("faster_whisper")
    fake_mod.WhisperModel = _FakeWhisperModel
    fake_mod.BatchedInferencePipeline = _FakeBatchedPipeline
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_mod)

    dummy_audio = tmp_path / "a.mp3"
    dummy_audio.write_bytes(b"00")
    l4 = resolve_hardware_profile(
        video_encoder="h264_nvenc",
        stt_device="cuda",
        cuda_available=True,
        cuda_vram_mb=24576,
        onnx_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        cpu_count=8,
    )
    words, _segs, lang = transcribe_local_faster_whisper(dummy_audio, hw=l4)
    assert lang == "en" and words[0].word == "Hello"
    assert {"method": "batched.transcribe", "batch_size": 16, "word_timestamps": True, "language": None} in calls
    assert {"method": "batched.transcribe", "batch_size": 4, "word_timestamps": True, "language": None} in calls
    assert any(c.get("init_device") == "cpu" and c.get("compute_type") == "int8" for c in calls)


@pytest.mark.asyncio
async def test_5_system_health_exposes_hardware_parallelism(tmp_path, monkeypatch):
    await reset_db_globals()
    clear_health_cache()
    clear_hardware_cache()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path.as_posix()}/health_hw.db")
    monkeypatch.setenv("CLIP_RENDER_WORKERS", "0")
    monkeypatch.setenv("STT_BATCH_SIZE", "0")
    monkeypatch.setenv("VISION_BATCH_SIZE", "0")
    get_settings.cache_clear()
    await init_db()

    with TestClient(app) as client:
        res = client.get("/api/system/health")
        assert res.status_code == 200
        body = res.json()
        assert "hardware" in body
        hw = body["hardware"]
        assert "parallelism" in hw
        par = hw["parallelism"]
        assert par["clip_render_workers"] >= 1
        assert par["stt_batch_size"] >= 1
        assert par["vision_batch_size"] >= 1
        assert par["upload_workers"] >= 1
        assert par["ffmpeg_threads_per_worker"] >= 1

    clear_health_cache()
    clear_hardware_cache()
    await reset_db_globals()
