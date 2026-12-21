"""GPU-native matting post-processing: Apache-2.0 NeuFlow v2 backward optical flow + FP16 Fast Guided Filter."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _box_mean(x: torch.Tensor, radius: int) -> torch.Tensor:
    k = max(1, 2 * int(radius) + 1)
    return F.avg_pool2d(x, kernel_size=k, stride=1, padding=int(radius), count_include_pad=False)


def gpu_fast_guided_filter(
    guide_rgb_1080p: torch.Tensor,
    alpha_1080p: torch.Tensor,
    radius: int = 16,
    eps: float = 1e-4,
    subsample: int = 4,
) -> torch.Tensor:
    """Pure-PyTorch FP16-safe Fast Guided Filter (~25 lines).

    Computes 3x3 RGB covariance linear coefficients at 1/subsample resolution (e.g. 270x480)
    in float32 (preventing FP16 variance underflow/NaN), upsamples coefficients cleanly,
    and applies them against the full-resolution 1080x1920 guide tensor in VRAM.
    """
    orig_dtype = alpha_1080p.dtype
    if guide_rgb_1080p.ndim != 4 or alpha_1080p.ndim != 4:
        raise ValueError("Expected 4D (B, C, H, W) tensors for gpu_fast_guided_filter")

    _b, c, full_h, full_w = guide_rgb_1080p.shape
    sub = max(1, int(subsample))
    sub_h = max(8, int(round(full_h / sub)))
    sub_w = max(8, int(round(full_w / sub)))
    r_sub = max(1, int(round(radius / sub)))

    # Cast statistics math to float32 so FP16 inputs never NaN on flat regions
    i_sub = F.interpolate(guide_rgb_1080p.float(), size=(sub_h, sub_w), mode="bilinear", align_corners=False)
    p_sub = F.interpolate(alpha_1080p.float(), size=(sub_h, sub_w), mode="bilinear", align_corners=False)

    mean_i = _box_mean(i_sub, r_sub)
    mean_p = _box_mean(p_sub, r_sub)

    if c == 1:
        var_i = _box_mean(i_sub * i_sub, r_sub) - mean_i * mean_i
        cov_ip = _box_mean(i_sub * p_sub, r_sub) - mean_i * mean_p
        a_sub = cov_ip / (var_i + float(eps))
    else:
        ir, ig, ib = i_sub[:, 0:1], i_sub[:, 1:2], i_sub[:, 2:3]
        mr, mg, mb = mean_i[:, 0:1], mean_i[:, 1:2], mean_i[:, 2:3]
        cov_rr = _box_mean(ir * ir, r_sub) - mr * mr + float(eps)
        cov_rg = _box_mean(ir * ig, r_sub) - mr * mg
        cov_rb = _box_mean(ir * ib, r_sub) - mr * mb
        cov_gg = _box_mean(ig * ig, r_sub) - mg * mg + float(eps)
        cov_gb = _box_mean(ig * ib, r_sub) - mg * mb
        cov_bb = _box_mean(ib * ib, r_sub) - mb * mb + float(eps)

        inv_rr = cov_gg * cov_bb - cov_gb * cov_gb
        inv_rg = cov_gb * cov_rb - cov_rg * cov_bb
        inv_rb = cov_rg * cov_gb - cov_gg * cov_rb
        inv_gg = cov_rr * cov_bb - cov_rb * cov_rb
        inv_gb = cov_rb * cov_rg - cov_rr * cov_gb
        inv_bb = cov_rr * cov_gg - cov_rg * cov_rg
        det = cov_rr * inv_rr + cov_rg * inv_rg + cov_rb * inv_rb
        det = torch.where(det.abs() < 1e-12, torch.full_like(det, 1e-12), det)

        cov_ip_r = _box_mean(ir * p_sub, r_sub) - mr * mean_p
        cov_ip_g = _box_mean(ig * p_sub, r_sub) - mg * mean_p
        cov_ip_b = _box_mean(ib * p_sub, r_sub) - mb * mean_p
        ar = (inv_rr * cov_ip_r + inv_rg * cov_ip_g + inv_rb * cov_ip_b) / det
        ag = (inv_rg * cov_ip_r + inv_gg * cov_ip_g + inv_gb * cov_ip_b) / det
        ab = (inv_rb * cov_ip_r + inv_gb * cov_ip_g + inv_bb * cov_ip_b) / det
        a_sub = torch.cat([ar, ag, ab], dim=1)

    b_sub = mean_p - (a_sub * mean_i).sum(dim=1, keepdim=True)
    mean_a = F.interpolate(a_sub, size=(full_h, full_w), mode="bilinear", align_corners=False)
    mean_b = F.interpolate(b_sub, size=(full_h, full_w), mode="bilinear", align_corners=False)
    q = (mean_a * guide_rgb_1080p.float()).sum(dim=1, keepdim=True) + mean_b
    return torch.clamp(q, 0.0, 1.0).to(dtype=orig_dtype)


def _pad_to_16(x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    _, _, h, w = x.shape
    pad_h = ((h + 15) // 16) * 16
    pad_w = ((w + 15) // 16) * 16
    if pad_h == h and pad_w == w:
        return x, h, w
    padded = F.pad(x, (0, pad_w - w, 0, pad_h - h), mode="replicate")
    return padded, h, w


class NeuFlowV2Stabilizer:
    """Apache-2.0 GPU backward optical flow stabilizer (NeuFlow v2, iters_s16=1, iters_s8=8)."""

    license_name = "Apache-2.0"

    def __init__(
        self,
        *,
        checkpoint_path: Path | None = None,
        model_cache_dir: Path | None = None,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        proc_size: tuple[int, int] = (540, 960),
        iters_s16: int = 1,
        iters_s8: int = 8,
        flow_model_override: Any | None = None,
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = dtype or (torch.float16 if self.device.type == "cuda" else torch.float32)
        self.proc_w, self.proc_h = proc_size
        self.iters_s16 = int(iters_s16)
        self.iters_s8 = int(iters_s8)

        cache_root = Path(model_cache_dir or "/models") / "neuflow"
        self.checkpoint_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else (cache_root / "neuflow_mixed.pth")
        )
        self.repo_dir = cache_root / "NeuFlow_v2"
        self._model = flow_model_override

    def is_available(self) -> bool:
        if self._model is not None:
            return True
        return self.checkpoint_path.is_file() and self.device.type == "cuda"

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"NeuFlow v2 checkpoint missing: {self.checkpoint_path}")

        import sys

        if self.repo_dir.is_dir() and str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))
        try:
            from NeuFlow.neuflow import NeuFlow
            from NeuFlow.backbone_v7 import ConvBlock  # noqa: F401
        except ImportError:
            # Try optional cloned Modal path or torch hub cache
            opt_repo = Path("/opt/NeuFlow_v2")
            if opt_repo.is_dir() and str(opt_repo) not in sys.path:
                sys.path.insert(0, str(opt_repo))
            from NeuFlow.neuflow import NeuFlow

        model = NeuFlow().to(self.device)
        ckpt = torch.load(str(self.checkpoint_path), map_location=self.device, weights_only=True)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        model.load_state_dict(state, strict=False)
        model.eval()
        for m in model.modules():
            if type(m).__name__ == "ConvBlock":
                m.fuse_bn()
        try:
            model.init_bhwd(1, ((self.proc_h + 15) // 16) * 16, ((self.proc_w + 15) // 16) * 16, self.device, amp=(self.dtype == torch.float16))
        except Exception:
            pass
        if self.dtype == torch.float16 and self.device.type == "cuda":
            model = model.half()
        self._model = model
        return self._model

    def compute_backward_flow(
        self,
        curr_rgb_full: torch.Tensor,
        prev_rgb_full: torch.Tensor,
    ) -> tuple[torch.Tensor, float]:
        """Compute backward flow (curr -> prev) scaled explicitly into full-resolution pixel displacement.

        Returns (flow_1080p (B, 2, H_full, W_full), mean_displacement_px).
        """
        _b, _c, full_h, full_w = curr_rgb_full.shape
        proc_w = min(self.proc_w, full_w)
        proc_h = min(self.proc_h, full_h)

        curr_small = F.interpolate(
            curr_rgb_full.to(device=self.device, dtype=self.dtype),
            size=(proc_h, proc_w),
            mode="bilinear",
            align_corners=False,
        )
        prev_small = F.interpolate(
            prev_rgb_full.to(device=self.device, dtype=self.dtype),
            size=(proc_h, proc_w),
            mode="bilinear",
            align_corners=False,
        )
        curr_pad, _, _ = _pad_to_16(curr_small)
        prev_pad, _, _ = _pad_to_16(prev_small)

        model = self._get_model()
        with torch.inference_mode():
            try:
                raw_out = model(curr_pad, prev_pad, iters_s16=self.iters_s16, iters_s8=self.iters_s8)
            except TypeError:
                raw_out = model(curr_pad, prev_pad)
            flow_pad = raw_out[-1] if isinstance(raw_out, (list, tuple)) else raw_out

        # Unpad back to exact (proc_h, proc_w), upscale to (full_h, full_w), and scale vectors
        flow_unpad = flow_pad[:, :, :proc_h, :proc_w].float()
        flow_full = F.interpolate(flow_unpad, size=(full_h, full_w), mode="bilinear", align_corners=False)

        scale_x = float(full_w) / float(max(1, proc_w))
        scale_y = float(full_h) / float(max(1, proc_h))
        dx = flow_full[:, 0:1] * scale_x
        dy = flow_full[:, 1:2] * scale_y
        flow_scaled = torch.cat([dx, dy], dim=1)

        disp_mag = torch.sqrt(dx * dx + dy * dy + 1e-12)
        mean_disp_px = float(disp_mag.mean().item())
        return flow_scaled, mean_disp_px

    @staticmethod
    def warp_alpha(prev_alpha_full: torch.Tensor, backward_flow_full: torch.Tensor) -> torch.Tensor:
        """Warp prev_alpha forward into current frame via grid_sample(padding_mode='border', align_corners=True)."""
        b, _c, full_h, full_w = prev_alpha_full.shape
        device = prev_alpha_full.device
        dtype = prev_alpha_full.dtype

        ys = torch.linspace(-1.0, 1.0, full_h, device=device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, full_w, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

        norm_dx = backward_flow_full[:, 0].float() * (2.0 / float(max(1, full_w - 1)))
        norm_dy = backward_flow_full[:, 1].float() * (2.0 / float(max(1, full_h - 1)))
        sample_grid = torch.stack(
            [grid_x.unsqueeze(0).expand(b, -1, -1) + norm_dx, grid_y.unsqueeze(0).expand(b, -1, -1) + norm_dy],
            dim=-1,
        )
        warped = F.grid_sample(
            prev_alpha_full.float(),
            sample_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return torch.clamp(warped, 0.0, 1.0).to(dtype=dtype)


def should_run_full_matte_adaptive(
    *,
    frame_idx: int,
    skip_stride: int,
    shot_cut_frames: set[int] | frozenset[int],
    mean_flow_px: float | None = None,
    motion_spike_thresh_px: float = 8.0,
) -> tuple[bool, str]:
    """Determine whether frame_idx runs full neural matting or NeuFlow+FGF propagation."""
    if skip_stride <= 1:
        return True, "tier_a_every_frame"
    if frame_idx % skip_stride == 0:
        return True, "keyframe_cadence"
    if any(abs(frame_idx - sc) <= 1 for sc in shot_cut_frames):
        return True, "shot_cut_override"
    if mean_flow_px is not None and float(mean_flow_px) > float(motion_spike_thresh_px):
        return True, "motion_spike_override"
    return False, "propagated_neuflow_fgf"
