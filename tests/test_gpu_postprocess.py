"""Tests for Phase 2 Checkpoint 2: NeuFlow v2 backward-flow warp + PyTorch FP16 Fast Guided Filter."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from worker.gpu_postprocess import NeuFlowV2Stabilizer, gpu_fast_guided_filter
from worker.matte_stabilizer import fast_guided_filter


def test_neuflow_backward_flow_20px_shift_warps_within_1px():
    H, W = 1920, 1080
    # Synthetic square foreground mask shifted +20px in X between prev and curr
    prev_alpha = torch.zeros((1, 1, H, W), dtype=torch.float32)
    prev_alpha[:, :, 400:900, 300:600] = 1.0
    curr_expected = torch.zeros((1, 1, H, W), dtype=torch.float32)
    curr_expected[:, :, 400:900, 320:620] = 1.0

    # Mock NeuFlow v2 output in backward direction (curr -> prev): dx_proc = -20 / (1080 / 540) = -10.0
    class MockBackwardNeuFlow:
        def __call__(self, curr_pad: torch.Tensor, prev_pad: torch.Tensor, **_kw):
            b, _c, hp, wp = curr_pad.shape
            flow = torch.zeros((b, 2, hp, wp), dtype=torch.float32)
            # Object moved +20px right in 1080p => backward flow (curr -> prev) at 540px width is -10px
            flow[:, 0, :, :] = -10.0
            flow[:, 1, :, :] = 0.0
            return [flow]

    stab = NeuFlowV2Stabilizer(
        device="cpu",
        dtype=torch.float32,
        proc_size=(540, 960),
        flow_model_override=MockBackwardNeuFlow(),
    )
    dummy_curr = torch.zeros((1, 3, H, W), dtype=torch.float32)
    dummy_prev = torch.zeros((1, 3, H, W), dtype=torch.float32)
    flow_1080p, mean_disp = stab.compute_backward_flow(dummy_curr, dummy_prev)

    assert flow_1080p.shape == (1, 2, H, W)
    # 1080 / 540 = 2.0 scaling => -10.0 * 2.0 = -20.0 px
    assert abs(float(flow_1080p[0, 0].mean().item()) - (-20.0)) < 0.1
    assert abs(mean_disp - 20.0) < 0.1

    warped = stab.warp_alpha(prev_alpha, flow_1080p)
    # Check mask center shifted cleanly by +20px within <1.0px tolerance
    mae = float((warped - curr_expected).abs().mean().item())
    assert mae < 1e-4

    ys, xs = torch.where(warped[0, 0] > 0.5)
    assert abs(float(xs.float().mean().item()) - 469.5) < 1.0


def test_gpu_fast_guided_filter_zero_nans_and_matches_cpu():
    rng = np.random.default_rng(42)
    h, w = 480, 270
    guide_np = np.zeros((h, w, 3), dtype=np.float32)
    # Textured + flat regions to stress covariance stability
    guide_np[80:360, 60:210, :] = 0.85
    guide_np += rng.normal(0.0, 0.02, size=guide_np.shape).astype(np.float32)
    guide_np = np.clip(guide_np, 0.0, 1.0)

    noisy_alpha = np.zeros((h, w), dtype=np.float32)
    noisy_alpha[85:355, 65:205] = 1.0
    noisy_alpha = cv2.GaussianBlur(noisy_alpha, (9, 9), 2.5)

    guide_t = torch.from_numpy(guide_np.transpose(2, 0, 1)).unsqueeze(0).float()
    alpha_t = torch.from_numpy(noisy_alpha).unsqueeze(0).unsqueeze(0).float()

    # Check both FP32 and FP16-quantized precision paths produce zero NaNs
    out_fp32 = gpu_fast_guided_filter(guide_t, alpha_t, radius=16, eps=1e-4, subsample=4)
    assert out_fp32.shape == (1, 1, h, w)
    assert not torch.isnan(out_fp32).any()
    assert float(out_fp32.min()) >= 0.0 and float(out_fp32.max()) <= 1.0

    # Simulate FP16 input tensors on CPU (compute inside gpu_fast_guided_filter promotes stats to FP32!)
    out_fp16 = gpu_fast_guided_filter(guide_t.half(), alpha_t.half(), radius=16, eps=1e-4, subsample=4)
    assert out_fp16.dtype == torch.float16
    assert not torch.isnan(out_fp16).any()

    # Compare against CPU OpenCV fast_guided_filter using matching parameters
    guide_bgr_u8 = cv2.cvtColor((guide_np * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
    cpu_ref = fast_guided_filter(guide_bgr_u8, noisy_alpha, radius=16, eps=1e-4, subsample=4)
    mae = float(np.mean(np.abs(out_fp32[0, 0].numpy() - cpu_ref)))
    assert mae < 0.02
