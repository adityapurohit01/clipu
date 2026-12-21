"""Tests for Phase 2 Checkpoint 1: Single-Decode 540p Unified PyAV CV Pass + BT.709."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import av
import numpy as np
from av.video.reformatter import Colorspace

from worker import unified_cv as ucv_mod
from worker.shots import detect_shots_from_frames_27x48
from worker.unified_cv import run_unified_cv_pass


def _make_hd_two_shot_clip(out_path: Path) -> Path:
    """Create a synthetic 1280x720 3.0s 24fps clip with a sharp scene cut at t=1.5s."""
    filter_complex = (
        "color=c=0x104080:s=1280x720:r=24:d=1.5[v0];"
        "color=c=0xE07010:s=1280x720:r=24:d=1.5[v1];"
        "[v0][v1]concat=n=2:v=1:a=0[vout];"
        "sine=frequency=440:sample_rate=48000:duration=3.0[aout]"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-filter_complex",
            filter_complex,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-c:a",
            "aac",
            str(out_path),
        ],
        check=True,
    )
    return out_path


def test_unified_cv_single_av_open_bt709_540p_and_outputs(tmp_path: Path, monkeypatch):
    clip_path = _make_hd_two_shot_clip(tmp_path / "hd_cut.mp4")

    open_calls: list[str] = []
    orig_av_open = av.open

    def counted_av_open(file, *args, **kwargs):
        open_calls.append(str(file))
        return orig_av_open(file, *args, **kwargs)

    reformat_colorspaces: list[tuple[Any, Any]] = []
    # Wrap av.VideoFrame subclasses/calls isn't needed if we spy _resolve_bt709_src_colorspace too
    orig_resolve_cs = ucv_mod._resolve_bt709_src_colorspace

    def spy_resolve_cs(vs, sw, sh):
        res = orig_resolve_cs(vs, sw, sh)
        reformat_colorspaces.append(res)
        return res

    monkeypatch.setattr(ucv_mod.av, "open", counted_av_open)
    monkeypatch.setattr(ucv_mod, "_resolve_bt709_src_colorspace", spy_resolve_cs)

    res = run_unified_cv_pass(
        clip_path,
        fps_sample_tracker=12.0,
        num_vlm_keyframes=8,
        use_transnet_gpu=False,
        retain_transnet_buffer=True,
    )

    # Strictly ONE av.open call across SBD + Tracker + VLM keyframes
    assert len(open_calls) == 1
    assert res.source_width == 1280 and res.source_height == 720
    assert res.decoded_height == 540 and res.decoded_width == 960
    assert res.colorspace_used == "itu709"
    assert reformat_colorspaces == [(Colorspace.ITU709, "itu709")]

    # TransNetV2 compact buffer matches frame count (N, 27, 48, 3) uint8
    assert res.frames_27x48 is not None
    assert res.frames_27x48.shape == (res.total_frames, 27, 48, 3)
    assert res.frames_27x48.dtype == np.uint8

    # Inline SAD/Hist detects the 1.5s cut into 2 shots cleanly
    assert res.shot_engine == "inline_hist_sad"
    assert len(res.shots) == 2
    assert 1.3 <= res.shots[0].end <= 1.7

    # Keyframes & heuristic schema match downstream layout_router contract
    assert 2 <= len(res.keyframes) <= 8
    for sid, ts, jpg in res.keyframes:
        assert sid in {s.shot_id for s in res.shots}
        assert 0.0 <= ts <= 3.1
        assert jpg[:2] == b"\xff\xd8"  # valid JPEG SOI bytes
    assert set(res.heuristic_decisions.keys()) == {s.shot_id for s in res.shots}


def test_transnetv2_gpu_predict_frames_hook_never_calls_predict_video(tmp_path: Path):
    clip_path = _make_hd_two_shot_clip(tmp_path / "hd_tnv2.mp4")

    calls: list[tuple[int, ...]] = []

    class MockTransNetV2Model:
        def predict_frames(self, frames_27x48: np.ndarray):
            calls.append(frames_27x48.shape)
            probs = np.zeros((frames_27x48.shape[0],), dtype=np.float32)
            probs[36] = 0.92  # sharp cut at frame 36 (~1.5s @ 24fps)
            return probs, probs

        def predict_video(self, *_args, **_kwargs):
            raise AssertionError("predict_video() MUST NEVER be called (would spawn a second decode)")

    res = run_unified_cv_pass(
        clip_path,
        fps_sample_tracker=12.0,
        num_vlm_keyframes=6,
        use_transnet_gpu=True,
        transnet_model_override=MockTransNetV2Model(),
    )
    assert res.shot_engine == "transnetv2_pytorch_gpu"
    assert len(calls) == 1
    assert calls[0] == (res.total_frames, 27, 48, 3)
    assert len(res.shots) == 2
    assert res.shots[0].end_frame == 36
