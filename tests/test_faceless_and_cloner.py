"""Checkpoint 5 Tests: Faceless/Voiceover Looks (explainer, retro, vox_collage w/ white-bg cutout) & Style Cloner SSRF."""

from __future__ import annotations

import asyncio
import base64
import json
import subprocess
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest

from backend.config import Settings
from worker.faceless_modes import (
    build_explainer_video,
    build_retro_video,
    build_vox_collage_film,
)
from worker.style_cloner import SsrfBlockedError, extract_creator_style_dna, validate_public_style_source


def _ffprobe_info(path: Path) -> dict:
    proc = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


def _synth_ref_clip(path: Path, dur: float = 3.0, w: int = 540, h: int = 960) -> Path:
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
        f"color=c=#334477:s={w}x{h}:r=30:d={dur:.2f}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    return path


def test_explainer_1x1_and_9x16_with_guaranteed_48k_audio(tmp_path: Path):
    """Explainer renders 1:1 (default) and 9:16 gliding cream boards with guaranteed 48 kHz AAC audio & BT.709 color."""
    settings = Settings(data_dir=tmp_path / "d", jobs_dir=tmp_path / "j")
    res_11 = asyncio.run(
        build_explainer_video(
            job_id="j_exp",
            clip_id="c_exp_11",
            out_dir=tmp_path / "exp_11",
            script_topic="Compound Habits Explained",
            script_text="Tiny daily steps build momentum. Track results weekly. Celebrate small wins.",
            aspect="1:1",
            watermark=True,
            settings=settings,
        )
    )
    assert res_11.rendered_path.exists()
    info = _ffprobe_info(res_11.rendered_path)
    vs = next(s for s in info["streams"] if s["codec_type"] == "video")
    aus = next(s for s in info["streams"] if s["codec_type"] == "audio")
    assert vs["width"] == 1080 and vs["height"] == 1080
    assert vs["pix_fmt"] == "yuv420p"
    assert vs.get("color_range") == "tv"
    assert vs.get("color_space") == "bt709"
    assert int(aus["sample_rate"]) == 48000 and int(aus["channels"]) == 2

    res_916 = asyncio.run(
        build_explainer_video(
            job_id="j_exp",
            clip_id="c_exp_916",
            out_dir=tmp_path / "exp_916",
            script_topic="Mobile Habits",
            aspect="9:16",
            settings=settings,
        )
    )
    info2 = _ffprobe_info(res_916.rendered_path)
    vs2 = next(s for s in info2["streams"] if s["codec_type"] == "video")
    assert vs2["width"] == 1080 and vs2["height"] == 1920


def test_retro_poster_fps16_cadence_inside_30fps(tmp_path: Path):
    """Retro renders 1980s poster scenes with fps=16,fps=30 cadence inside 30fps BT.709 MP4."""
    settings = Settings(data_dir=tmp_path / "d", jobs_dir=tmp_path / "j")
    res = asyncio.run(
        build_retro_video(
            job_id="j_ret",
            clip_id="c_ret",
            out_dir=tmp_path / "retro",
            script_topic="Analog Boombox Era",
            script_text="Cassettes ruled the block. Neon malls glowed bright.",
            aspect="1:1",
            settings=settings,
        )
    )
    assert res.rendered_path.exists()
    info = _ffprobe_info(res.rendered_path)
    vs = next(s for s in info["streams"] if s["codec_type"] == "video")
    aus = next(s for s in info["streams"] if s["codec_type"] == "audio")
    assert vs["r_frame_rate"] == "30/1"
    assert int(aus["sample_rate"]) == 48000


def test_vox_collage_white_bg_cutout_no_modnet_cap5_and_dual_aspect(tmp_path: Path, monkeypatch):
    """Vox Collage cuts out #FFFFFF objects via OpenCV without MODNet, enforces MAX_VOX_GENERATED_ASSETS=5, exports 9:16 + 16:9."""
    # Ensure MODNet is NEVER instantiated or called during Vox Collage
    import worker.matting as matting_mod

    def _forbid_modnet(*args, **kwargs):
        raise AssertionError("MODNet MUST NOT be called on non-human Vox Collage objects!")

    monkeypatch.setattr(matting_mod, "MODNetBackend", _forbid_modnet)

    # Synthesize a pure #FFFFFF PNG containing a blue retro camera shape in center
    canvas = np.full((256, 256, 3), 255, dtype=np.uint8)
    cv2.rectangle(canvas, (64, 80), (192, 176), (180, 90, 30), -1)
    cv2.circle(canvas, (128, 128), 28, (30, 50, 210), -1)
    ok, png_buf = cv2.imencode(".png", canvas)
    assert ok
    b64_png = base64.b64encode(png_buf.tobytes()).decode("ascii")

    image_calls = 0

    class _MockImagesTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            nonlocal image_calls
            image_calls += 1
            return httpx.Response(
                200,
                json={"data": [{"b64_json": b64_png}], "usage": {"cost": 0.01}},
            )

    settings = Settings(
        data_dir=tmp_path / "d",
        jobs_dir=tmp_path / "j",
        openrouter_api_key="dummy-vox-key",
        max_vox_generated_assets=5,
    )
    res = asyncio.run(
        build_vox_collage_film(
            job_id="j_vox",
            clip_id="c_vox",
            out_dir=tmp_path / "vox",
            script_topic="History of Vintage Travel",
            settings=settings,
            images_transport=_MockImagesTransport(),
        )
    )
    # Dedicated cap enforced at MAX_VOX_GENERATED_ASSETS=5 even though >=8 beats exist
    assert res.generated_assets_used == 5
    assert image_calls == 5
    assert res.asset_cost_usd == pytest.approx(0.05, abs=0.001)
    assert res.rendered_path.exists()
    assert res.rendered_16x9_path is not None and res.rendered_16x9_path.exists()

    p916 = _ffprobe_info(res.rendered_path)
    p169 = _ffprobe_info(res.rendered_16x9_path)
    v916 = next(s for s in p916["streams"] if s["codec_type"] == "video")
    v169 = next(s for s in p169["streams"] if s["codec_type"] == "video")
    assert (v916["width"], v916["height"]) == (1080, 1920)
    assert (v169["width"], v169["height"]) == (1920, 1080)
    assert len(res.approval_table) >= 6

    # Confirm white-bg cutout alpha preserved opaque center and transparent corner
    cut_img = cv2.imread(str(tmp_path / "vox" / "vox_cutouts" / "cutout_00.png"), cv2.IMREAD_UNCHANGED)
    assert cut_img is not None and cut_img.shape[2] == 4
    assert cut_img[4, 4, 3] == 0  # corner transparent
    assert cut_img[128, 128, 3] > 200  # center opaque


def test_style_cloner_ssrf_block_and_valid_extraction(tmp_path: Path):
    """Clone-a-Creator blocks localhost/RFC1918/metadata SSRF targets and extracts valid LookPresetConfig from 540p clips."""
    for bad_url in (
        "http://127.0.0.1/secret.mp4",
        "http://localhost:8080/a.mp4",
        "http://169.254.169.254/latest/meta-data",
        "http://10.0.0.5/internal.mp4",
        "http://192.168.1.10/cam.mp4",
        "file:///C:/Windows/win.ini",
    ):
        with pytest.raises(SsrfBlockedError):
            validate_public_style_source(bad_url)

    ref_clip = _synth_ref_clip(tmp_path / "creator_ref.mp4", dur=2.5)

    class _MockVLMTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            payload = {
                "caption_style_family": "wine_peach_gold_karaoke",
                "words_per_burst": 3,
                "caption_y_pct": 0.64,
                "highlight_hex": "#F59E0B",
                "grade_mood": "moody_dark",
                "mograph_density": "high",
                "uses_behind_head": True,
            }
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    settings = Settings(openrouter_api_key="dummy-clone-key")
    preset, summary = asyncio.run(
        extract_creator_style_dna(
            video_paths_or_urls=[str(ref_clip)],
            style_name="Alex Hormozi Gold",
            settings=settings,
            vlm_transport=_MockVLMTransport(),
        )
    )
    assert preset.preset_id == "custom_alex_hormozi_gold"
    assert preset.captions.style_family == "wine_peach_gold_karaoke"
    assert preset.captions.accent_hex == "#F59E0B"
    assert preset.mograph.density == "high"
    assert summary["source_count"] == 1
