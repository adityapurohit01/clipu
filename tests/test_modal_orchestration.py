"""Tests for Phase 2 Checkpoint 3: Decoupled Modal 1.0+ Cloud GPU App & Local AMD Isolation."""

from __future__ import annotations

import ast
import py_compile
from pathlib import Path

from worker.compute_adapter import get_compute_profile, should_dispatch_to_modal
from worker.hardware import resolve_hardware_profile, resolve_modal_gpu_concurrency
import modal_app


def test_mini_batch_packing_k2_to_k3_across_1_to_10_clips():
    assert modal_app.pack_clip_batches([]) == []
    assert [len(b) for b in modal_app.pack_clip_batches([1])] == [1]
    assert [len(b) for b in modal_app.pack_clip_batches([1, 2])] == [2]
    assert [len(b) for b in modal_app.pack_clip_batches([1, 2, 3])] == [2, 1]
    assert [len(b) for b in modal_app.pack_clip_batches([1, 2, 3, 4])] == [2, 2]
    assert [len(b) for b in modal_app.pack_clip_batches(list(range(5)))] == [3, 2]
    # 6 clips fan out cleanly to 2 L4 containers (k=3) instead of 6 isolated containers
    assert [len(b) for b in modal_app.pack_clip_batches(list(range(6)))] == [3, 3]
    assert [len(b) for b in modal_app.pack_clip_batches(list(range(10)))] == [3, 3, 3, 1]


def test_modal_app_py_compile_and_modal_1x_sdk_ast():
    app_path = Path("modal_app.py")
    py_compile.compile(str(app_path), doraise=True)

    source = app_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(app_path))
    assert tree is not None

    # Enforce Modal 1.0+ SDK syntax ONLY (never legacy 0.x deprecated kwargs)
    for deprecated_kw in ("container_idle_timeout", "concurrency_limit", "allow_concurrent_inputs"):
        assert deprecated_kw not in source, f"Deprecated Modal 0.x kwarg found: {deprecated_kw}"

    for required_sym in (
        "scaledown_window=10",
        "scaledown_window=5",
        "max_containers=4",
        "@modal.concurrent",
        "@app.cls",
        "@modal.enter()",
        "volume" if "commit()" in source else "job_scratch_vol.commit()",
        "job_scratch_vol.commit()",
        "job_scratch_vol.reload()",
        "model_cache_vol.commit()",
        "warmup_model_cache",
        "orchestrate_job",
        "ClipuGPUWorker",
        "ClipuInteractiveWorker",
    ):
        assert required_sym in source, f"Missing Modal 1.0 construct: {required_sym}"


def test_local_amd_isolation_when_modal_not_installed(monkeypatch):
    monkeypatch.setenv("COMPUTE_MODE", "local_amd")
    monkeypatch.delenv("MODAL_REMOTE_DISPATCH", raising=False)
    get_compute_profile.cache_clear()

    assert should_dispatch_to_modal() is False
    profile = get_compute_profile("local_amd")
    assert profile.mode == "local_amd"
    assert profile.max_clip_concurrency == 1
    assert profile.torch_device == "cpu"

    # Also verify L4 concurrency table computes dual-NVENC semaphores cleanly
    l4_hw = resolve_hardware_profile(
        video_encoder="h264_nvenc",
        stt_device="cuda",
        cuda_available=True,
        cuda_vram_mb=24576,
        onnx_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        cpu_count=8,
    )
    assert resolve_modal_gpu_concurrency(l4_hw) == {"ffmpeg_sem": 2, "matte_sem": 2, "api_sem": 8}
