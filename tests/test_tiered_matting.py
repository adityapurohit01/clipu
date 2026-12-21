"""Tests for Phase 2 Checkpoint 2: Tiered Commercial-Safe Matting & Adaptive N=2 Propagation."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import torch

from backend.config import Settings
from worker.hardware import resolve_hardware_profile
from worker.manifest import DepthHeroBeat, ShotSpec
from worker.matting import BiRefNetBackend, MODNetBackend, select_matting_backend
from worker.nle_export import _count_video_frames_ffprobe
from worker.renderer import _stream_depth_matte_to_mp4


def _make_clean_clip(path: Path, frames: int = 8, fps: int = 10) -> Path:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=0x223344:s=270x480:r={fps}:d={frames/fps}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


def test_tiered_matting_model_selection_and_skip_cadence(tmp_path: Path):
    settings = Settings(STORAGE_DIR=tmp_path)
    l4_hw = resolve_hardware_profile(
        video_encoder="h264_nvenc",
        stt_device="cuda",
        cuda_available=True,
        cuda_vram_mb=24576,
        onnx_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        cpu_count=8,
    )
    tier_a = select_matting_backend(hw=l4_hw, settings=settings, depth_mode="selective_burst")
    assert isinstance(tier_a, BiRefNetBackend)
    assert tier_a.model_id == "ZhengPeng7/BiRefNet-matting"
    assert tier_a.tier_skip_n == 1
    assert tier_a.license_name == "MIT"

    tier_b = select_matting_backend(hw=l4_hw, settings=settings, depth_mode="full_clip")
    assert isinstance(tier_b, BiRefNetBackend)
    assert tier_b.model_id == "ZhengPeng7/BiRefNet_lite-matting"
    assert tier_b.tier_skip_n == 2
    assert tier_b.license_name == "MIT"

    amd_hw = resolve_hardware_profile(
        video_encoder="h264_amf",
        stt_device="cpu",
        cuda_available=False,
        cuda_vram_mb=0,
        onnx_providers=["DmlExecutionProvider", "CPUExecutionProvider"],
        cpu_count=8,
    )
    local_modnet = select_matting_backend(hw=amd_hw, settings=settings, depth_mode="full_clip")
    assert isinstance(local_modnet, MODNetBackend)
    assert local_modnet.license_name == "Apache-2.0"


def test_adaptive_n2_skips_odd_frames_and_overrides_on_shot_cut_or_motion_spike(tmp_path: Path):
    # 8 frames @ 10 fps: shot cut at t=0.5s (frame 5 = odd frame!), motion spike simulated at frame 3 (odd!)
    clean_mp4 = _make_clean_clip(tmp_path / "clean.mp4", frames=8, fps=10)
    matte_mp4 = tmp_path / "depth_matte.mp4"

    class MockTorchBiRefNet:
        def __init__(self) -> None:
            self.calls = 0

        def parameters(self):
            return iter([])

        def __call__(self, x: torch.Tensor):
            self.calls += 1
            b, _c, h, w = x.shape
            logits = torch.full((b, 1, h, w), 3.0, dtype=torch.float32)
            return [logits]

    mock_net = MockTorchBiRefNet()
    backend = BiRefNetBackend(
        depth_mode="full_clip",
        model_cache_dir=tmp_path,
        torch_model_override=mock_net,
    )
    assert backend.tier_skip_n == 2

    class MockFlowSpike:
        def __call__(self, curr_pad: torch.Tensor, _prev_pad: torch.Tensor, **_kw):
            # Force >8px motion spike ONLY on odd frame #3 by returning -10px at proc_w=135 -> -20px @ 270w
            # Normal small motion (1px) on frame #1 and frame #7
            b, _c, hp, wp = curr_pad.shape
            self.step = getattr(self, "step", 0) + 1
            dx = -10.0 if self.step == 2 else -0.5  # 2nd odd check = frame 3
            flow = torch.zeros((b, 2, hp, wp), dtype=torch.float32)
            flow[:, 0, :, :] = dx
            return [flow]

    from worker.gpu_postprocess import NeuFlowV2Stabilizer

    stab = NeuFlowV2Stabilizer(
        device="cpu",
        dtype=torch.float32,
        proc_size=(135, 240),
        flow_model_override=MockFlowSpike(),
    )

    amd_hw = resolve_hardware_profile(
        video_encoder="libx264",
        stt_device="cpu",
        cuda_available=False,
        cuda_vram_mb=0,
        onnx_providers=["CPUExecutionProvider"],
        cpu_count=4,
    )

    ok, adjusted, msg = _stream_depth_matte_to_mp4(
        clean_video_path=clean_mp4,
        matte_out_path=matte_mp4,
        fps=10.0,
        out_w=270,
        out_h=480,
        beats=[DepthHeroBeat(text="HERO", start_sec=0.0, end_sec=0.8)],
        shots=[
            ShotSpec(shot_id="s1", start=0.0, end=0.5, layout="TRACK"),
            ShotSpec(shot_id="s2", start=0.5, end=0.8, layout="TRACK"),  # cut at frame 5 (odd!)
        ],
        backend=backend,
        depth_mode="full_clip",
        hw=amd_hw,
        choke_px=0,
        feather_px=0.0,
        threads=2,
        stabilizer_override=stab,
    )
    assert ok, msg
    assert matte_mp4.exists()
    assert _count_video_frames_ffprobe(matte_mp4) == 8

    # Frames 0..7 under Tier B Adaptive N=2:
    # - Even frames: 0, 2, 4, 6 => always neural (4 calls)
    # - Odd frame 1: normal flow 1px -> propagated (0 calls)
    # - Odd frame 3: motion spike >8px -> forced neural (+1 call)
    # - Odd frame 5: shot cut boundary (frame 5) -> forced neural (+1 call)
    # - Odd frame 7: normal flow 1px -> propagated (0 calls)
    # Total expected BiRefNet calls = 6 out of 8 frames (strictly < 8 AND includes both overrides!)
    assert mock_net.calls == 6
    assert len(adjusted) == 1
