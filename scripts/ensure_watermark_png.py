"""CLI helper to materialize assets/branding/clipu_watermark.png."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from worker.watermark import ensure_clipu_watermark_png, sync_clipu_watermark_assets  # noqa: E402

if __name__ == "__main__":
    p = ensure_clipu_watermark_png(ROOT_DIR / "assets" / "branding" / "clipu_watermark.png")
    synced = sync_clipu_watermark_assets(p)
    print(f"Watermark PNG ready at {p}; synced={len(synced)} paths")
    sys.exit(0)
