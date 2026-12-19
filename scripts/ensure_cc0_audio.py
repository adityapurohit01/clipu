"""Idempotent CC0 SFX & Music Bed asset initializer CLI for Clipu (`assets/audio/`)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from worker.polish_fx import ensure_cc0_audio_assets  # noqa: E402

if __name__ == "__main__":
    out = ensure_cc0_audio_assets(ROOT_DIR / "assets" / "audio")
    print(f"Ensured CC0 audio library at {out}")
    sys.exit(0)
