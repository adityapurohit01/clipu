"""Download missing open-license (OFL / Apache-2.0) fonts into assets/fonts/ safely."""

from __future__ import annotations

import logging
import sys
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
FONTS_DIR = ROOT_DIR / "assets" / "fonts"

# Verified Google Fonts GitHub raw URLs (OFL-1.1 / Apache-2.0)
FONT_SOURCES: dict[str, list[str]] = {
    "Inter-Regular.ttf": [
        "https://raw.githubusercontent.com/google/fonts/main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf",
        "https://github.com/rsms/inter/raw/master/docs/font-files/Inter-Regular.woff2",
    ],
    "Inter-Bold.ttf": [
        "https://raw.githubusercontent.com/google/fonts/main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf",
    ],
    "PlayfairDisplay-Bold.ttf": [
        "https://raw.githubusercontent.com/google/fonts/main/ofl/playfairdisplay/PlayfairDisplay%5Bwght%5D.ttf",
    ],
    "PlayfairDisplay-Italic.ttf": [
        "https://raw.githubusercontent.com/google/fonts/main/ofl/playfairdisplay/PlayfairDisplay-Italic%5Bwght%5D.ttf",
    ],
    "Oswald-Bold.ttf": [
        "https://raw.githubusercontent.com/google/fonts/main/ofl/oswald/Oswald%5Bwght%5D.ttf",
    ],
    "Anton-Regular.ttf": [
        "https://raw.githubusercontent.com/google/fonts/main/ofl/anton/Anton-Regular.ttf",
    ],
    "Gloock-Regular.ttf": [
        "https://raw.githubusercontent.com/google/fonts/main/ofl/gloock/Gloock-Regular.ttf",
    ],
    "NotoSansDevanagari-Bold.ttf": [
        "https://raw.githubusercontent.com/google/fonts/main/ofl/notosansdevanagari/NotoSansDevanagari%5Bwdth%2Cwght%5D.ttf",
    ],
    "NotoColorEmoji.ttf": [
        "https://raw.githubusercontent.com/google/fonts/main/ofl/notocoloremoji/NotoColorEmoji-Regular.ttf",
    ],
}


def fetch_missing_fonts(fonts_dir: Path | None = None, timeout: float = 15.0) -> dict[str, str]:
    """Download any missing fonts into assets/fonts/. Never raises on offline environments."""
    target_dir = Path(fonts_dir or FONTS_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)
    status: dict[str, str] = {}

    for filename, urls in FONT_SOURCES.items():
        dest = target_dir / filename
        if dest.exists() and dest.stat().st_size > 4096:
            status[filename] = "present"
            continue

        downloaded = False
        for url in urls:
            if not url.lower().endswith(".ttf"):
                continue
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Clipu-FontFetch/1.0"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = resp.read()
                if data and len(data) > 4096:
                    dest.write_bytes(data)
                    status[filename] = "downloaded"
                    downloaded = True
                    break
            except Exception as exc:
                logger.debug("Font download failed for %s (%s): %s", filename, url, exc)
        if not downloaded:
            status[filename] = "missing_offline"
    return status


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    res = fetch_missing_fonts()
    for k, v in res.items():
        sys.stderr.write(f"{k}: {v}\n")
