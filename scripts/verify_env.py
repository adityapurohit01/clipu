"""Phase 1 Environment Verification: FFmpeg, libass, encoders, ONNX providers, and Manifest schema."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worker.compute_adapter import get_compute_profile
from worker.manifest import ClipManifest, PaneSpec, ShotSpec, VideoDimensions


def check_ffmpeg_and_libass() -> None:
    proc = subprocess.run(["ffmpeg", "-filters"], capture_output=True, text=True, timeout=15)
    if proc.returncode != 0:
        raise RuntimeError("FFmpeg not found or failed to run `-filters`")
    if " ass " not in proc.stdout and "\n ... ass " not in proc.stdout and "ass   " not in proc.stdout:
        # Check line-by-line for `ass` subtitle filter
        has_ass = any(line.strip().split()[:2][-1:] == ["ass"] or " ass " in line for line in proc.stdout.splitlines())
        if not has_ass:
            raise RuntimeError("FFmpeg does not include libass (`ass` filter missing)")
    print("[OK] FFmpeg & libass (`ass` filter) available")


def check_compute_profile() -> None:
    get_compute_profile.cache_clear()
    profile = get_compute_profile()
    print(f"[OK] Compute mode: {profile.mode}")
    print(f"[OK] Max clip concurrency: {profile.max_clip_concurrency}")
    print(f"[OK] Face detect FPS: {profile.face_detect_fps}")
    print(f"[OK] Selected FFmpeg encoder: {profile.encoder.codec}")
    print(f"[OK] ONNX Runtime providers: {profile.onnx_providers}")


def check_fonts() -> None:
    fonts_dir = ROOT / "assets" / "fonts"
    ttfs = list(fonts_dir.glob("*.ttf"))
    if not ttfs:
        raise RuntimeError(f"No TTF fonts found in {fonts_dir}")
    print(f"[OK] Found {len(ttfs)} TTF font(s) in {fonts_dir}: {[f.name for f in ttfs]}")


def check_manifest_schema() -> None:
    sample = ClipManifest(
        clip_id="clp_verify",
        job_id="job_verify",
        source_video=VideoDimensions(width=1920, height=1080, fps=30.0),
        shots=[
            ShotSpec(
                shot_id="s1",
                start=0.0,
                end=5.0,
                layout="TRACK",
                panes={"main": PaneSpec(mode="STATIONARY", crop_box=[656, 0, 1264, 1080])},
                caption_y=1150,
            )
        ],
    )
    roundtrip = ClipManifest.model_validate_json(sample.model_dump_json())
    assert roundtrip.output_video.width == 1080 and roundtrip.output_video.height == 1920
    print("[OK] ClipManifest Pydantic schema validated")


def main() -> int:
    check_ffmpeg_and_libass()
    check_compute_profile()
    check_fonts()
    check_manifest_schema()
    print("\nAll Phase 1 environment checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
