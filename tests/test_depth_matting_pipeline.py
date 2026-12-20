"""Sprint 2 Verification: Commercial-safe selective depth matting, stabilization & split=3/alphamerge compositor."""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.database import reset_db_globals
from backend.main import create_app
from backend.system.health import clear_health_cache
from worker.cleanup import cleanup_job_raw_media
from worker.hardware import resolve_hardware_profile
from worker.ingest import probe_media
from worker.layout_router import ShotLayoutDecision, assess_clip_headroom_portrait
from worker.manifest import (
    AudioConfig,
    CaptionWord,
    CaptionsConfig,
    ClipManifest,
    DepthHeroBeat,
    PaneSpec,
    ShotSpec,
    VideoDimensions,
)
from worker.matte_stabilizer import stabilize_matte_sequence
from worker.matting import (
    BiRefNetBackend,
    MODNetBackend,
    MattingBackend,
    assert_commercial_safe_model,
    run_selective_matting,
    select_matting_backend,
)
from worker.renderer import render_clip_from_manifest


class _MockPortraitMattingBackend(MattingBackend):
    backend_name = "MockBiRefNetBackend"
    license_name = "MIT"
    model_id = "ZhengPeng7/BiRefNet-matting"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    def is_available(self) -> bool:
        return True

    def predict_alpha(self, frame_bgr: np.ndarray) -> np.ndarray:
        self.calls += 1
        if self.fail:
            raise RuntimeError("Simulated ONNX / CUDA matting failure")
        h, w = frame_bgr.shape[:2]
        alpha = np.zeros((256, 144), dtype=np.float32)
        # Centered narrow portrait silhouette covering ~25% of top-band text box (ideal 15-45% occlusion)
        cv2.ellipse(alpha, (72, 128), (24, 96), 0, 0, 360, 1.0, -1)
        return alpha


def _synth_4s_portrait_clip(path: Path) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=c=#24303c:s=1280x720:r=15:d=4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=280:sample_rate=48000:duration=4",
        "-filter_complex",
        "[0:v]drawbox=x='540+15*sin(t*2)':y=140:w=200:h=540:color=#d97706@1.0:t=fill[vout]",
        "-map",
        "[vout]",
        "-map",
        "1:a",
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
        str(path),
    ]
    subprocess.run(cmd, check=True, timeout=60)
    return path


def test_hardware_matting_selection_health_and_license_guard(tmp_path: Path, monkeypatch, auth_headers_factory) -> None:
    for blocked in ("RobustVideoMatting", "MatAnyone-v1", "Depth-Anything-V2-Large"):
        with pytest.raises(ValueError, match="Disallowed non-commercial"):
            assert_commercial_safe_model(blocked)

    l4_hw = resolve_hardware_profile(
        video_encoder="h264_nvenc",
        stt_device="cuda",
        cuda_available=True,
        cuda_vram_mb=24576,
        onnx_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        cpu_count=8,
    )
    assert l4_hw.matting_backend == "BiRefNetBackend"
    assert isinstance(select_matting_backend(hw=l4_hw), BiRefNetBackend)

    amd_hw = resolve_hardware_profile(
        video_encoder="h264_amf",
        stt_device="cpu",
        cuda_available=False,
        cuda_vram_mb=0,
        onnx_providers=["DmlExecutionProvider", "CPUExecutionProvider"],
        cpu_count=8,
    )
    assert amd_hw.matting_backend == "MODNetBackend"
    assert isinstance(select_matting_backend(hw=amd_hw), MODNetBackend)

    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'h.db').as_posix()}")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    asyncio.run(reset_db_globals())
    headers = auth_headers_factory()
    clear_health_cache()

    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/api/system/health", headers=headers)
        assert resp.status_code == 200
        body = resp.json()
        assert body["hardware"]["matting_backend"] in ("BiRefNetBackend", "MODNetBackend")
    get_settings.cache_clear()


def test_matte_stabilizer_shot_reset_fullrange_and_occlusion_guard() -> None:
    h, w = 1920, 1080
    fps = 10.0
    # 20 frames (2.0s): shot cut at frame 10 -> reset counter must increment
    frames = []
    alphas = []
    for i in range(20):
        base = np.full((h, w, 3), 25 if i < 10 else 225, dtype=np.uint8)
        if i >= 10:
            cv2.rectangle(base, (50, 50), (1030, 1870), (20, 180, 220), -1)
        frames.append(base)
        a = np.zeros((256, 144), dtype=np.float32)
        a[40:230, 52:92] = 1.0  # ~25% coverage of central text box
        alphas.append(a)

    # Three test beats for Occlusion Readability Guard:
    # 1) beat_ok: central silhouette overlaps ~28% -> stays behind speaker
    # 2) beat_heavy: dense solid silhouette (>75% everywhere in 320..780) -> promoted to front
    # 3) beat_empty: <5% foreground overlap -> promoted to front
    alphas_heavy = [np.ones((256, 144), dtype=np.float32) for _ in range(20)]
    alphas_empty = [np.zeros((256, 144), dtype=np.float32) for _ in range(20)]

    shots = [
        ShotSpec(shot_id="s1", start=0.0, end=1.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[0, 0, 1280, 720])}),
        ShotSpec(shot_id="s2", start=1.0, end=2.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[0, 0, 1280, 720])}),
    ]
    res = stabilize_matte_sequence(
        frames_bgr=frames,
        raw_alphas=alphas,
        fps=fps,
        beats=[DepthHeroBeat(text="8 MONTHS", start_sec=0.0, end_sec=1.9, emphasis="hook")],
        shots=shots,
    )
    assert res.shot_cut_resets >= 1
    assert len(res.mattes_uint8) == 20
    assert res.mattes_uint8[0].dtype == np.uint8
    assert int(res.mattes_uint8[0].min()) == 0
    assert int(res.mattes_uint8[0].max()) == 255
    assert res.adjusted_beats[0].promote_to_front is False

    # Heavy occlusion (>60% across all y bands) triggers promotion to front
    heavy_res = stabilize_matte_sequence(
        frames_bgr=frames,
        raw_alphas=alphas_heavy,
        fps=fps,
        beats=[DepthHeroBeat(text="HUGE", start_sec=0.0, end_sec=1.5, emphasis="punchline")],
        shots=shots,
    )
    assert heavy_res.adjusted_beats[0].promote_to_front is True

    # Empty background (<5% person behind text) triggers promotion to front
    empty_res = stabilize_matte_sequence(
        frames_bgr=frames,
        raw_alphas=alphas_empty,
        fps=fps,
        beats=[DepthHeroBeat(text="NOBODY", start_sec=0.0, end_sec=1.5, emphasis="hook")],
        shots=shots,
    )
    assert empty_res.adjusted_beats[0].promote_to_front is True

    # Mid-heavy occlusion (>52% at default y=550, but clear around y=420) nudges y_pos cleanly
    nudge_alphas = []
    for _ in range(10):
        a = np.zeros((320, 180), dtype=np.float32)
        # Heavy lower torso covering y ~ 500..780 (>65%), lighter crown/head at y ~ 340..440 (~25%)
        a[85:320, 10:170] = 1.0
        a[45:85, 72:108] = 1.0
        nudge_alphas.append(a)
    nudge_res = stabilize_matte_sequence(
        frames_bgr=frames[:10],
        raw_alphas=nudge_alphas,
        fps=fps,
        beats=[DepthHeroBeat(text="NUDGE", start_sec=0.0, end_sec=0.9, emphasis="hook")],
        shots=shots[:1],
    )
    assert nudge_res.adjusted_beats[0].y_pos is not None
    assert nudge_res.adjusted_beats[0].y_pos < 550


def test_selective_matting_only_runs_hero_beats() -> None:
    frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(60)]
    beats = [DepthHeroBeat(text="WAIT", start_sec=0.5, end_sec=1.0, emphasis="hook")]

    b_sel = _MockPortraitMattingBackend()
    res_sel = run_selective_matting(frames, fps=30.0, depth_hero_beats=beats, backend=b_sel, depth_mode="selective_burst")
    assert res_sel.succeeded is True
    assert res_sel.frames_inferred == b_sel.calls
    assert 14 <= res_sel.frames_inferred <= 18
    assert res_sel.frames_inferred < len(frames)

    b_full = _MockPortraitMattingBackend()
    res_full = run_selective_matting(frames, fps=30.0, depth_hero_beats=beats, backend=b_full, depth_mode="full_clip")
    assert res_full.succeeded is True
    assert res_full.frames_inferred == len(frames)


def test_depth_compositor_end_to_end_and_clean_thumbnail(tmp_path: Path) -> None:
    src = _synth_4s_portrait_clip(tmp_path / "source_clip.mp4")
    job_dir = tmp_path / "job"
    clip_dir = job_dir / "clips" / "c1"
    clip_dir.mkdir(parents=True)
    src_copy = clip_dir / "source_clip.mp4"
    src_copy.write_bytes(src.read_bytes())

    manifest = ClipManifest(
        clip_id="c1",
        job_id="j1",
        language="en",
        on_screen_hook="8 MONTHS LATER",
        show_hook_banner=True,
        watermark=True,
        has_headroom_portrait=True,
        depth_mode="selective_burst",
        depth_hero_beats=[DepthHeroBeat(text="8 MONTHS", start_sec=0.3, end_sec=2.0, emphasis="hook")],
        source_video=VideoDimensions(width=1280, height=720, fps=15.0),
        output_video=VideoDimensions(width=1080, height=1920, fps=15.0),
        shots=[
            ShotSpec(
                shot_id="s1",
                start=0.0,
                end=4.0,
                layout="TRACK",
                panes={"main": PaneSpec(crop_box=[280, 0, 685, 720])},
                caption_y=1160,
            )
        ],
        captions=CaptionsConfig(
            preset="hormozi_yellow",
            template_id="eclipse_depth",
            words=[
                CaptionWord(id="w1", word="Eight", start=0.3, end=0.8, emphasis=True),
                CaptionWord(id="w2", word="months", start=0.8, end=1.4, emphasis=True),
                CaptionWord(id="w3", word="changed", start=1.5, end=2.2),
                CaptionWord(id="w4", word="everything", start=2.2, end=3.1),
            ],
        ),
        audio=AudioConfig(target_lufs=-14.0, silence_trim_ms=0),
    )

    mock_backend = _MockPortraitMattingBackend()
    out_mp4 = clip_dir / "rendered.mp4"
    settings = Settings()

    render_clip_from_manifest(
        manifest=manifest,
        source_clip_path=src_copy,
        output_mp4_path=out_mp4,
        settings=settings,
        generate_thumbnails=True,
        watermark=True,
        matting_backend=mock_backend,
    )

    assert out_mp4.exists()
    probe = probe_media(out_mp4)
    assert probe.width == 1080
    assert probe.height == 1920
    assert probe.duration <= 180.0
    assert manifest.metadata.matting_backend == "MockBiRefNetBackend"

    fc_text = (clip_dir / "filter_complex.txt").read_text(encoding="utf-8")
    assert "split=3[v_thumb][v_bg][v_fg_src]" in fc_text
    assert "alphamerge" in fc_text
    assert "overlay=format=auto:enable='between(t," in fc_text
    assert ":shaping=complex" in fc_text
    assert (clip_dir / "depth_hero.ass").exists()
    assert "8 MONTHS" in (clip_dir / "depth_hero.ass").read_text(encoding="utf-8")
    assert (clip_dir / "foreground_captions.ass").exists()
    assert "Made with Clipu" not in (clip_dir / "foreground_captions.ass").read_text(encoding="utf-8")
    assert "[wm_badge]overlay=x=48:y=130" in fc_text
    assert (clip_dir / "depth_matte.mp4").exists()
    assert (clip_dir / "clean_reframed.mp4").exists()

    # Clean thumbnail must exist and remain free of depth text/watermark overlays (pure amber/slate source frame)
    clean_thumb = clip_dir / "thumbnail_clean.jpg"
    assert clean_thumb.exists()
    thumb_img = cv2.imread(str(clean_thumb))
    assert thumb_img is not None
    assert thumb_img.shape[:2] == (1920, 1080)
    # Top-right watermark region on clean thumbnail should match dark slate backdrop (not bright white watermark text)
    top_right_mean = float(np.mean(thumb_img[15:80, 920:1060]))
    assert top_right_mean < 90.0

    # Raw cleanup deletes temp scripts/ass/thumbs_raw while preserving deliverables + clean_reframed.mp4 + depth_matte.mp4 + source_clip.mp4
    cleanup_res = cleanup_job_raw_media(job_dir, "COMPLETED")
    assert cleanup_res["deleted_files_count"] >= 2
    assert not (clip_dir / "depth_hero.ass").exists()
    assert not (clip_dir / "foreground_captions.ass").exists()
    assert (clip_dir / "clean_reframed.mp4").exists()
    assert (clip_dir / "depth_matte.mp4").exists()
    assert out_mp4.exists()
    assert src_copy.exists()
    assert clean_thumb.exists()


def test_depth_graceful_fallback_and_headroom_portrait_check(tmp_path: Path) -> None:
    assert assess_clip_headroom_portrait(
        {"s1": ShotLayoutDecision(shot_id="s1", layout="SPLIT", has_headroom_portrait=True)},
        tracks_by_shot={},
        src_h=720,
    ) is False
    assert assess_clip_headroom_portrait(
        {"s1": ShotLayoutDecision(shot_id="s1", layout="TRACK", has_headroom_portrait=True)},
        tracks_by_shot={},
        src_h=720,
    ) is True

    src = _synth_4s_portrait_clip(tmp_path / "source_clip.mp4")
    clip_dir = tmp_path / "fallback_clip"
    clip_dir.mkdir()
    src_copy = clip_dir / "source_clip.mp4"
    src_copy.write_bytes(src.read_bytes())

    manifest = ClipManifest(
        clip_id="c_fb",
        job_id="j_fb",
        language="en",
        has_headroom_portrait=True,
        depth_hero_beats=[DepthHeroBeat(text="FAILOVER", start_sec=0.2, end_sec=1.8, emphasis="hook")],
        source_video=VideoDimensions(width=1280, height=720, fps=15.0),
        output_video=VideoDimensions(width=1080, height=1920, fps=15.0),
        shots=[
            ShotSpec(
                shot_id="s1",
                start=0.0,
                end=4.0,
                layout="TRACK",
                panes={"main": PaneSpec(crop_box=[280, 0, 685, 720])},
                caption_y=1160,
            )
        ],
        captions=CaptionsConfig(
            preset="hormozi_yellow",
            template_id="eclipse_depth",
            words=[CaptionWord(id="w1", word="Works", start=0.3, end=1.2, emphasis=True)],
        ),
        audio=AudioConfig(target_lufs=-14.0, silence_trim_ms=0),
    )
    failing_backend = _MockPortraitMattingBackend(fail=True)
    out_mp4 = clip_dir / "rendered.mp4"
    render_clip_from_manifest(
        manifest=manifest,
        source_clip_path=src_copy,
        output_mp4_path=out_mp4,
        settings=Settings(),
        generate_thumbnails=False,
        watermark=False,
        matting_backend=failing_backend,
    )
    assert out_mp4.exists()
    assert manifest.metadata.matting_backend == "fallback_foreground"
    assert "FAILOVER" in (clip_dir / "clip.ass").read_text(encoding="utf-8")
