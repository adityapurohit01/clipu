"""Idempotent downloader for ~60 Noto Color Emoji 72x72 PNGs (Apache-2.0) into assets/emojis/."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

NOTO_CDN_TEMPLATE = "https://fonts.gstatic.com/s/e/notoemoji/latest/{code}/72.png"

# Shortcode -> Noto Emoji filename suffix (emoji_u{code}.png)
EMOJI_CATALOG: dict[str, str] = {
    "fire": "1f525",
    "money": "1f4b8",
    "rocket": "1f680",
    "mind_blown": "1f92f",
    "100": "1f4af",
    "laugh": "1f602",
    "cry": "1f62d",
    "clap": "1f44f",
    "heart": "2764",
    "warning": "26a0",
    "idea": "1f4a1",
    "trophy": "1f3c6",
    "lightning": "26a1",
    "target": "1f3af",
    "lock": "1f512",
    "key": "1f511",
    "chart_up": "1f4c8",
    "chart_down": "1f4c9",
    "eyes": "1f440",
    "pray": "1f64f",
    "muscle": "1f4aa",
    "crown": "1f451",
    "gem": "1f48e",
    "camera": "1f4f8",
    "mic": "1f399",
    "headphones": "1f3a7",
    "clock": "23f0",
    "hourglass": "23f3",
    "check": "2705",
    "cross": "274c",
    "sparkles": "2728",
    "star": "2b50",
    "party": "1f973",
    "sunglasses": "1f60e",
    "thinking": "1f914",
    "angry": "1f621",
    "shocked": "1f631",
    "skull": "1f480",
    "ghost": "1f47b",
    "robot": "1f916",
    "brain": "1f9e0",
    "books": "1f4da",
    "laptop": "1f4bb",
    "phone": "1f4f1",
    "globe": "1f30d",
    "flag_in": "1f1ee_1f1f3",
    "megaphone": "1f4e2",
    "handshake": "1f91d",
    "thumbs_up": "1f44d",
    "point_down": "1f447",
    "pin": "1f4cc",
    "scissors": "2702",
    "film": "1f3ac",
    "music": "1f3b5",
    "boom": "1f4a5",
    "red_circle": "1f534",
    "medal": "1f3c5",
    "speech": "1f4ac",
    "coins": "1fa99",
    "crown_gold": "1f947",
}

LICENSE_TEXT = """Noto Color Emoji PNGs (72x72)
Source: https://github.com/googlefonts/noto-emoji
License: Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0)
"""


def download_emojis(emojis_dir: Path | None = None) -> dict[str, str]:
    target_dir = emojis_dir or (Path(__file__).resolve().parents[1] / "assets" / "emojis")
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / "LICENSES.txt").write_text(LICENSE_TEXT, encoding="utf-8")

    downloaded: dict[str, str] = {}
    for shortcode, codepoint in EMOJI_CATALOG.items():
        dst = target_dir / f"{shortcode}.png"
        if dst.exists() and dst.stat().st_size > 100:
            downloaded[shortcode] = dst.name
            continue
        url = NOTO_CDN_TEMPLATE.format(code=codepoint)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Clipu-EmojiFetcher/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
            if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 100:
                dst.write_bytes(data)
                downloaded[shortcode] = dst.name
        except Exception as exc:
            print(f"[warn] Failed {shortcode} ({url}): {exc}", file=sys.stderr)

    (target_dir / "manifest.json").write_text(
        json.dumps({"license": "Apache-2.0", "size_px": 72, "emojis": downloaded}, indent=2),
        encoding="utf-8",
    )
    print(f"Ready {len(downloaded)}/{len(EMOJI_CATALOG)} Noto Color Emoji PNGs in {target_dir}")
    return downloaded


if __name__ == "__main__":
    download_emojis()
