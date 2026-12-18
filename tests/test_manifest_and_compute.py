"""Unit tests for unified ClipManifest schema and ComputeAdapter."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from worker.compute_adapter import get_compute_profile
from worker.manifest import ClipManifest, PaneSpec, ShotSpec, VideoDimensions


def test_manifest_roundtrip_and_validation(tmp_path):
    manifest = ClipManifest(
        clip_id="clp_01",
        job_id="job_01",
        virality_score=91,
        virality_reason="Strong hook",
        hook_title="Why 90% Fail",
        social_caption="Watch till the end",
        source_video=VideoDimensions(width=1920, height=1080, fps=30.0),
        shots=[
            ShotSpec(
                shot_id="s1",
                start=0.0,
                end=10.5,
                layout="SPLIT",
                panes={
                    "top": PaneSpec(mode="STATIONARY", crop_box=[120, 40, 720, 640]),
                    "bottom": PaneSpec(mode="STATIONARY", crop_box=[1100, 40, 1700, 640]),
                },
                caption_y=960,
            )
        ],
    )
    out_file = manifest.save(tmp_path / "manifest.json")
    loaded = ClipManifest.load(out_file)
    assert loaded.clip_id == "clp_01"
    assert loaded.output_video.width == 1080
    assert loaded.output_video.height == 1920
    assert loaded.shots[0].layout == "SPLIT"
    assert loaded.shots[0].caption_y == 960


def test_manifest_rejects_invalid_crop_box():
    with pytest.raises(ValidationError):
        PaneSpec(crop_box=[500, 100, 400, 500])


def test_compute_profile_local_amd():
    get_compute_profile.cache_clear()
    prof = get_compute_profile("local_amd")
    assert prof.mode == "local_amd"
    assert prof.max_clip_concurrency == 1
    assert prof.face_detect_fps == 12.0
    assert "CPUExecutionProvider" in prof.onnx_providers
    assert prof.encoder.codec in ("h264_amf", "libx264")
