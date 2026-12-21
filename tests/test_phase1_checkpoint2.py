"""Checkpoint 2 tests: Audio-First cleanup, Async DAG overlap, NLE matte reuse, and bake_upfront=False."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
from fastapi.testclient import TestClient

import worker.pipeline as pipe_mod
from backend.api.downloads import clip_to_summary
from backend.config import get_settings
from backend.database import ClipRecord, reset_db_globals
from backend.main import create_app
from worker.hardware import HardwareProfile
from worker.ingest import MediaMetadata, probe_media, terminate_subprocess_safely
from worker.layout_router import ShotLayoutDecision
from worker.manifest import (
    CaptionsConfig,
    CaptionWord,
    ClipManifest,
    DepthHeroBeat,
    EngineMetadata,
    ShotSpec,
    VideoDimensions,
)
from worker.matting import MattingBackend
from worker.nle_export import _count_video_frames_ffprobe, generate_nle_kit_for_clip
from worker.pipeline import bake_clip, run_full_pipeline
from worker.renderer import _stream_depth_matte_to_mp4
from worker.shots import ShotBoundary
from worker.tracker import TrackedFace


def _make_synthetic_clip(path: Path, dur: float = 3.0, fps: int = 30) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size=320x240:rate={fps}:duration={dur}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=48000:duration={dur}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        "-ac",
        "2",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stderr
    return path


class _CountingMattingBackend(MattingBackend):
    backend_name = "CountingMock"
    license_name = "MIT"
    model_id = "mock"

    def __init__(self) -> None:
        self.single_calls = 0
        self.burst_calls = 0
        self.frames_inferred = 0

    def is_available(self) -> bool:
        return True

    def predict_alpha(self, frame_bgr: np.ndarray) -> np.ndarray:
        self.single_calls += 1
        self.frames_inferred += 1
        h, w = frame_bgr.shape[:2]
        out = np.zeros((h, w), dtype=np.float32)
        out[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = 1.0
        return out

    def predict_burst(self, frames_bgr: list[np.ndarray]) -> list[np.ndarray]:
        self.burst_calls += 1
        return [self.predict_alpha(f) for f in frames_bgr]


def test_parallel_download_subprocess_terminated_on_error(tmp_path: Path, monkeypatch):
    # Verify Task A failure cleanly terminates background yt-dlp subprocess
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    assert proc.poll() is None

    def fake_audio_first(_url: str, job_dir: Path, concurrent_fragments: int = 8):
        mp3 = job_dir / "audio_16k_mono.mp3"
        mp3.parent.mkdir(parents=True, exist_ok=True)
        mp3.write_bytes(b"ID3")
        return job_dir / "source" / "a.m4a", mp3, {"source_title": "T"}, [], 60.0

    def fake_spawn(*_args, **_kwargs):
        return proc

    async def failing_transcribe(*_args, **_kwargs):
        raise RuntimeError("Simulated STT failure")

    monkeypatch.setattr(pipe_mod, "acquire_url_audio_first", fake_audio_first)
    monkeypatch.setattr(pipe_mod, "spawn_parallel_video_download", fake_spawn)
    monkeypatch.setattr(pipe_mod, "transcribe_and_analyze_audio", failing_transcribe)

    settings = get_settings()
    settings = settings.model_copy(update={"storage_dir": tmp_path / "storage"})

    try:
        asyncio.run(
            run_full_pipeline(
                job_id="job_abort",
                source_type="url",
                source_value="https://youtu.be/dQw4w9WgXcQ",
                settings=settings,
            )
        )
        assert False, "Expected RuntimeError"
    except RuntimeError as exc:
        assert "Simulated STT failure" in str(exc)

    assert proc.poll() is not None, "Background download subprocess was not terminated cleanly!"


def test_async_episode_pack_and_overlapped_dag_barrier(tmp_path: Path, monkeypatch):
    src_mp4 = _make_synthetic_clip(tmp_path / "src.mp4", dur=3.0, fps=30)
    settings = get_settings().model_copy(update={"storage_dir": tmp_path / "storage", "compute_mode": "local_amd"})

    events: list[str] = []

    def fake_ingest(source_type, source_value, job_dir, adapter=None):
        mp3 = job_dir / "audio_16k_mono.mp3"
        mp3.write_bytes(b"ID3")
        return src_mp4, MediaMetadata(width=320, height=240, fps=30.0, duration=3.0, has_audio=True), mp3

    async def fake_stt(**_kwargs):
        from worker.transcribe import TranscriptResult, TranscriptSegment, TranscriptWord

        w = [TranscriptWord(word="Hello", start=0.2, end=0.8), TranscriptWord(word="world", start=0.9, end=1.5)]
        return TranscriptResult(
            words=w,
            segments=[TranscriptSegment(text="Hello world", start=0.2, end=1.5)],
            energy_timeline=[0.1, 0.1, 0.1],
            peak_seconds=[],
            duration=3.0,
            language="en",
        )

    async def fake_curate(**_kwargs):
        from worker.highlights import HighlightCandidate
        from worker.manifest import EDLSegment, ViralityAxes

        await asyncio.sleep(0.25)
        return [
            HighlightCandidate(
                clip_id="clp_01",
                virality_score=85,
                virality_axes=ViralityAxes(),
                virality_reason="Hook",
                hook_title="Hello World",
                social_caption="Hi",
                segments=[EDLSegment(source_start=0.0, source_end=2.8, role="body")],
                source_start=0.0,
                source_end=2.8,
            )
        ]

    async def fake_ep_pack(**_kwargs):
        events.append("ep_start")
        await asyncio.sleep(0.35)
        events.append("ep_end")
        return {"youtube_chapters": ["00:00 Intro"]}

    def fake_slice(source_video, candidates, transcript, job_dir, **_kwargs):
        events.append("slice_start")
        c = candidates[0]
        c_dir = job_dir / "clips" / c.clip_id
        c_dir.mkdir(parents=True, exist_ok=True)
        out_c = c_dir / "source_clip.mp4"
        out_c.write_bytes(src_mp4.read_bytes())
        c.clip_words = list(transcript.words)
        return [(c, out_c)]

    def fake_jumpcuts(in_p, out_p, words, **_kwargs):
        events.append("vad_barrier")
        return out_p, words, [(0.0, 2.8)]

    def fake_align(**_kwargs):
        events.append("branch_a_align")
        time.sleep(0.2)
        return [CaptionWord(id="w1", word="Hello", start=0.2, end=0.8)], "mock"

    async def fake_vlm(**_kwargs):
        events.append("branch_b_vlm")
        await asyncio.sleep(0.2)
        return {"s1": ShotLayoutDecision(shot_id="s1", layout="TRACK", has_headroom_portrait=True)}, "mock_vlm"

    def fake_track(**_kwargs):
        events.append("branch_b_track")
        time.sleep(0.2)
        return {
            "s1": [
                TrackedFace(
                    track_id=1,
                    boxes_by_frame={0: (80.0, 30.0, 180.0, 130.0), 30: (80.0, 30.0, 180.0, 130.0)},
                    asd_scores_by_frame={0: 0.9, 30: 0.9},
                )
            ]
        }, "yunet", "mar"

    def fake_detect_shots(**_kwargs):
        return [ShotBoundary(shot_id="s1", start=0.0, end=2.8, start_frame=0, end_frame=84)], "mock_sbd"

    def fake_render(manifest, source_clip_path, output_mp4_path, **kwargs):
        c_plate = output_mp4_path.parent / "clean_reframed.mp4"
        c_plate.write_bytes(src_mp4.read_bytes())
        (output_mp4_path.parent / "thumbnail_text.jpg").write_bytes(b"jpg")
        (output_mp4_path.parent / "thumbnail_clean.jpg").write_bytes(b"jpg")
        return c_plate

    monkeypatch.setattr(pipe_mod, "ingest_media", fake_ingest)
    monkeypatch.setattr(pipe_mod, "transcribe_and_analyze_audio", fake_stt)
    monkeypatch.setattr(pipe_mod, "curate_highlights", fake_curate)
    monkeypatch.setattr(pipe_mod, "generate_episode_pack", fake_ep_pack)
    monkeypatch.setattr(pipe_mod, "slice_winning_clips", fake_slice)
    monkeypatch.setattr(pipe_mod, "apply_jump_cuts", fake_jumpcuts)
    monkeypatch.setattr(pipe_mod, "detect_shots", fake_detect_shots)
    monkeypatch.setattr(pipe_mod, "align_clip_words", fake_align)
    monkeypatch.setattr(pipe_mod, "route_shot_layouts", fake_vlm)
    monkeypatch.setattr(pipe_mod, "track_shot_speakers", fake_track)
    monkeypatch.setattr(pipe_mod, "render_clip_from_manifest", fake_render)

    t0 = time.perf_counter()
    _m, tr, outputs, _c = asyncio.run(
        run_full_pipeline(
            job_id="job_dag_test",
            source_type="upload",
            source_value=str(src_mp4),
            target_clips=1,
            enable_audio_polish=False,
            enable_jumpcuts=True,
            generate_episode_pack_flag=True,
            bake_upfront=False,
            settings=settings,
        )
    )
    elapsed = time.perf_counter() - t0
    assert len(outputs) == 1
    assert tr.episode_pack == {"youtube_chapters": ["00:00 Intro"]}
    # Slicing started without waiting for episode pack, and VAD barrier preceded both branches
    assert events.index("vad_barrier") < events.index("branch_a_align")
    assert events.index("vad_barrier") < events.index("branch_b_vlm")
    assert events.index("vad_barrier") < events.index("branch_b_track")
    # Overlapped stages (curate 0.25 + ep_pack 0.35 + branch_a 0.2 + vlm 0.2 + track 0.2 = 1.2s + 0.4s stage7 = ~1.6s serial) finish much faster
    assert elapsed < 1.15, f"Expected parallel overlap speedup, got {elapsed:.2f}s"


def test_nle_zero_and_partial_rematting_reuse(tmp_path: Path):
    clip_dir = tmp_path / "clip_nle"
    clip_dir.mkdir(parents=True)
    clean_mp4 = _make_synthetic_clip(clip_dir / "clean_reframed.mp4", dur=2.0, fps=30)
    clean_frames = _count_video_frames_ffprobe(clean_mp4)
    assert clean_frames == 60

    hw = HardwareProfile(
        video_encoder="libx264",
        stt_device="cpu",
        cuda_available=False,
        cuda_vram_mb=0,
        onnx_providers=["CPUExecutionProvider"],
        cpu_count=4,
        clip_render_workers=1,
        stt_batch_size=1,
        vision_batch_size=8,
        upload_workers=1,
        ffmpeg_threads_per_worker=2,
    )
    manifest = ClipManifest(
        clip_id="clp_reuse",
        job_id="job_reuse",
        language="en",
        depth_mode="full_clip",
        depth_matte_intervals=[[0.0, 2.0]],
        source_video=VideoDimensions(width=320, height=240, fps=30.0),
        output_video=VideoDimensions(width=320, height=240, fps=30.0),
        shots=[ShotSpec(shot_id="s1", start=0.0, end=2.0, layout="TRACK")],
        captions=CaptionsConfig(
            words=[CaptionWord(id="w1", word="Hi", start=0.2, end=0.8)],
        ),
        depth_hero_beats=[DepthHeroBeat(text="HI", start_sec=0.2, end_sec=1.0)],
        metadata=EngineMetadata(),
    )

    # Pre-create depth_matte.mp4 using Stage 7b streaming helper
    seed_backend = _CountingMattingBackend()
    matte_path = clip_dir / "depth_matte.mp4"
    ok, _, _err = _stream_depth_matte_to_mp4(
        clean_video_path=clean_mp4,
        matte_out_path=matte_path,
        fps=30.0,
        out_w=320,
        out_h=240,
        beats=manifest.depth_hero_beats,
        shots=manifest.shots,
        backend=seed_backend,
        depth_mode="full_clip",
        hw=hw,
        choke_px=0,
        feather_px=1.0,
        threads=2,
    )
    assert ok and matte_path.exists()
    assert _count_video_frames_ffprobe(matte_path) == clean_frames

    # Case 1: Full coverage -> 0 re-matting calls!
    zero_backend = _CountingMattingBackend()
    nle_full = generate_nle_kit_for_clip(
        manifest=manifest,
        source_clip_path=clean_mp4,
        clip_dir=clip_dir,
        slug="full_reuse",
        matting_backend=zero_backend,
        hw=hw,
    )
    assert zero_backend.frames_inferred == 0
    assert _count_video_frames_ffprobe(nle_full.luma_matte_mp4) == clean_frames

    # Case 2: Partial coverage (Hero interval 0.0..1.0s only) -> skips covered frames (~50% fewer calls) & keeps 1:1 frames
    manifest_partial = manifest.model_copy(
        update={
            "depth_mode": "selective_burst",
            "depth_matte_intervals": [[0.0, 1.0]],
        }
    )
    partial_backend = _CountingMattingBackend()
    nle_partial = generate_nle_kit_for_clip(
        manifest=manifest_partial,
        source_clip_path=clean_mp4,
        clip_dir=clip_dir,
        slug="partial_reuse",
        matting_backend=partial_backend,
        hw=hw,
    )
    assert 0 < partial_backend.frames_inferred < clean_frames
    assert _count_video_frames_ffprobe(nle_partial.luma_matte_mp4) == clean_frames


def test_bake_upfront_default_false_and_preview_ready_api(tmp_path: Path, monkeypatch, auth_headers_factory):
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'cp2.db').as_posix()}")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    asyncio.run(reset_db_globals())

    async def fake_inspect(_url: str, settings=None):
        return {"duration_sec": 60.0, "title": "Preview Ready Video", "channel": "Clipu"}

    monkeypatch.setattr("backend.routes.inspect_youtube_url", fake_inspect)

    # Confirm POST /api/jobs/url defaults bake_upfront=False
    app = create_app()
    with TestClient(app) as client:
        headers = auth_headers_factory()
        client.get("/api/auth/me", headers=headers)
        res = client.post(
            "/api/jobs/url",
            headers=headers,
            json={"url": "https://youtu.be/dQw4w9WgXcQ", "template_id": "hormozi_punch"},
        )
        assert res.status_code == 200
        assert res.json()["bake_upfront"] is False

    # Confirm pipeline with bake_upfront=False creates preview_ready assets without rendered.mp4,
    # and clip_to_summary serializes rendered_url=None while exposing clean_video_url & thumbnails.
    src_mp4 = _make_synthetic_clip(tmp_path / "src_defer.mp4", dur=3.0, fps=30)
    settings = get_settings().model_copy(update={"storage_dir": tmp_path / "storage"})
    clip_dir = settings.jobs_dir / "job_defer" / "clips" / "clp_01"
    clip_dir.mkdir(parents=True, exist_ok=True)
    clip_src = clip_dir / "source_clip.mp4"
    clip_src.write_bytes(src_mp4.read_bytes())

    manifest = ClipManifest(
        clip_id="clp_01",
        job_id="job_defer",
        language="en",
        source_video=VideoDimensions(width=320, height=240, fps=30.0),
        output_video=VideoDimensions(width=1080, height=1920, fps=30.0),
        shots=[ShotSpec(shot_id="s1", start=0.0, end=2.8, layout="TRACK")],
        captions=CaptionsConfig(
            template_id="hormozi_punch",
            words=[CaptionWord(id="w1", word="Preview", start=0.2, end=0.9)],
        ),
    )
    from worker.renderer import render_clip_from_manifest

    out_preview = render_clip_from_manifest(
        manifest=manifest,
        source_clip_path=clip_src,
        output_mp4_path=clip_dir / "rendered.mp4",
        settings=settings,
        generate_thumbnails=True,
        bake_upfront=False,
    )
    manifest.save(clip_dir / "manifest.json")
    assert out_preview == (clip_dir / "clean_reframed.mp4")
    assert (clip_dir / "clean_reframed.mp4").exists()
    assert not (clip_dir / "rendered.mp4").exists()
    assert (clip_dir / "thumbnail_text.jpg").exists()

    clip_rec = ClipRecord(
        job_id="job_defer",
        clip_id="clp_01",
        virality_score=85,
        yt_shorts_score=85,
        ig_reels_score=80,
        best_platform="both",
        arc_type="insight",
        setup_summary="Setup",
        payoff_summary="Payoff",
        virality_reason="Hook",
        hook_title="Preview Clip",
        social_caption="Caption",
        duration_sec=2.8,
        render_version=1,
        manifest_path=str(clip_dir / "manifest.json"),
        source_clip_path=str(clip_src),
        rendered_path=str(clip_dir / "rendered.mp4"),
        clean_object_key=str(clip_dir / "clean_reframed.mp4"),
        thumb_text_object_key=str(clip_dir / "thumbnail_text.jpg"),
        thumb_clean_object_key=str(clip_dir / "thumbnail_clean.jpg"),
        render_state="preview_ready",
        baked_revision=0,
    )
    summary_preview = clip_to_summary(clip_rec)
    assert summary_preview.render_state == "preview_ready"
    assert summary_preview.rendered_url is None
    assert "clean_video" in summary_preview.clean_video_url

    # On-demand bake generates rendered.mp4 with yuv420p + tv range and populates rendered_url
    rendered_mp4, used_fast, _ = bake_clip("job_defer", "clp_01", manifest, settings=settings)
    assert rendered_mp4.exists()
    assert used_fast is True
    clip_rec.render_state = "baked_current"
    clip_rec.video_object_key = str(rendered_mp4)
    summary_baked = clip_to_summary(clip_rec)
    assert summary_baked.rendered_url is not None

    p_out = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", str(rendered_mp4)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    v_stream = next(s for s in json.loads(p_out.stdout)["streams"] if s["codec_type"] == "video")
    assert v_stream["pix_fmt"] == "yuv420p"
    assert v_stream.get("color_range") == "tv"

    asyncio.run(reset_db_globals())
