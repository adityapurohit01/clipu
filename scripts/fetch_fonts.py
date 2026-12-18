"""Fetch open-source creator fonts (Montserrat Bold, Anton) into ./assets/fonts/."""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path

FONT_SOURCES: dict[str, str] = {
    "Montserrat-Bold.ttf": "https://cdn.jsdelivr.net/gh/JulietaUla/Montserrat@master/fonts/ttf/Montserrat-Bold.ttf",
    "Montserrat-ExtraBold.ttf": "https://cdn.jsdelivr.net/gh/JulietaUla/Montserrat@master/fonts/ttf/Montserrat-ExtraBold.ttf",
    "Anton-Regular.ttf": "https://github.com/google/fonts/raw/main/ofl/anton/Anton-Regular.ttf",
    "NotoSansDevanagari-Bold.ttf": "https://github.com/google/fonts/raw/main/ofl/notosansdevanagari/NotoSansDevanagari%5Bwdth%2Cwght%5D.ttf",
}


def download_font(url: str, dest: Path, timeout: int = 30) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".ttf.part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ClipForge-FontFetcher/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            data = resp.read()
        if len(data) < 10_000:
            return False
        tmp.write_bytes(data)
        tmp.replace(dest)
        return True
    except Exception as exc:
        print(f"[WARN] Failed downloading {dest.name}: {exc}")
        tmp.unlink(missing_ok=True)
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch Montserrat Bold and Anton fonts.")
    parser.add_argument(
        "--fonts-dir",
        default=os.environ.get("ASSETS_FONTS_DIR", "./assets/fonts"),
        help="Target fonts directory",
    )
    args = parser.parse_args()
    fonts_dir = Path(args.fonts_dir)
    fonts_dir.mkdir(parents=True, exist_ok=True)

    ok_count = 0
    for filename, url in FONT_SOURCES.items():
        dest = fonts_dir / filename
        if dest.exists() and dest.stat().st_size > 10_000:
            print(f"[OK] {filename} already exists ({dest.stat().st_size // 1024} KB)")
            ok_count += 1
            continue
        print(f"[DL] Fetching {filename}...")
        if download_font(url, dest):
            print(f"[OK] Downloaded {filename} ({dest.stat().st_size // 1024} KB)")
            ok_count += 1
        else:
            print(f"[WARN] Could not fetch {filename}; system/bundled fallback fonts remain available")

    return 0 if ok_count > 0 or any(fonts_dir.glob("*.ttf")) else 1


if __name__ == "__main__":
    sys.exit(main())
