"""Optional ONNX model downloader for ClipForge.

ClipForge works out-of-the-box with zero-download fallbacks:
  - Shot Boundary Detection: PySceneDetect AdaptiveDetector
  - Face Detection: MediaPipe / OpenCV Haar+YuNet fallback
  - Active Speaker Detection: Lip-Aspect-Ratio (MAR) + Audio Energy fusion
  - Phoneme Alignment: OpenRouter Whisper verbose_json word timestamps

Run this script to optionally fetch ONNX models (TransNetV2, SCRFD, YuNet, Light-ASD)
into ./assets/models/ for accelerated DirectML/CUDA inference.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path

MODELS: dict[str, dict[str, str]] = {
    "yunet": {
        "filename": "face_detection_yunet_2026may.onnx",
        "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2026may.onnx",
        "license_filename": "face_detection_yunet.LICENSE.txt",
        "license_url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/LICENSE",
        "description": "MIT-licensed OpenCV YuNet 2026may ONNX face detector (~230 KB)",
    },
    "yunet_fallback": {
        "filename": "face_detection_yunet_2023mar.onnx",
        "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "description": "MIT-licensed OpenCV YuNet 2023mar ONNX fallback face detector (~230 KB)",
    },
    "scrfd_2.5g": {
        "filename": "scrfd_2.5g_bnkps.onnx",
        "url": "https://huggingface.co/spaces/hantang/InsightFace-ONNX/resolve/main/scrfd_2.5g_bnkps.onnx",
        "description": "[Non-commercial opt-in benchmark only] SCRFD 2.5G ONNX detector (~3.3 MB)",
    },
    "transnetv2": {
        "filename": "transnetv2.onnx",
        "url": "https://huggingface.co/datasets/clipforge/onnx-models/resolve/main/transnetv2.onnx",
        "description": "TransNetV2 ONNX shot boundary detector (optional; PySceneDetect used as fallback)",
    },
    "light_asd": {
        "filename": "light_asd.onnx",
        "url": "https://huggingface.co/datasets/clipforge/onnx-models/resolve/main/light_asd.onnx",
        "description": "Light-ASD ONNX active speaker detector (optional; MAR+energy fusion used as fallback)",
    },
    "modnet": {
        "filename": "modnet_photographic_portrait_matting.onnx",
        "url": "https://huggingface.co/Xenova/modnet/resolve/main/onnx/model.onnx",
        "description": "Apache-2.0 MODNet photographic portrait matting ONNX (~25 MB)",
    },
}


def download_file(url: str, dest: Path, timeout: int = 30) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ClipForge-ModelDownloader/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                print(f"[WARN] HTTP {resp.status} downloading {url}")
                return False
            total = int(resp.headers.get("Content-Length", "0") or "0")
            downloaded = 0
            with open(tmp_path, "wb") as f:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
            if total and downloaded < total:
                print(f"[WARN] Incomplete download for {dest.name} ({downloaded}/{total})")
                tmp_path.unlink(missing_ok=True)
                return False
        tmp_path.replace(dest)
        return True
    except Exception as exc:
        print(f"[WARN] Could not download {dest.name} from {url}: {exc}")
        tmp_path.unlink(missing_ok=True)
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Download optional ONNX models for ClipForge.")
    parser.add_argument(
        "--models-dir",
        default=os.environ.get("MODELS_DIR", "./assets/models"),
        help="Destination directory for ONNX models.",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        choices=list(MODELS.keys()),
        help="Download only specific model keys.",
    )
    args = parser.parse_args()

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    targets = args.only or list(MODELS.keys())

    success = 0
    for key in targets:
        info = MODELS[key]
        dest = models_dir / info["filename"]
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[OK] {key}: already present at {dest}")
            success += 1
            continue
        print(f"[DL] {key}: {info['description']} -> {dest}")
        if download_file(info["url"], dest):
            print(f"[OK] {key}: downloaded ({dest.stat().st_size // 1024} KB)")
            if info.get("license_url") and info.get("license_filename"):
                download_file(info["license_url"], models_dir / info["license_filename"])
            success += 1
        else:
            print(f"[SKIP] {key}: runtime will use zero-download fallback")

    print(f"\nCompleted: {success}/{len(targets)} models ready in {models_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
