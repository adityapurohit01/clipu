"""Idempotent commercial-safe font downloader (SIL OFL 1.1 & Apache-2.0 only) + LICENSES.txt manifest."""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FontSpec:
    filename: str
    family: str
    license_name: str
    urls: tuple[str, ...]


FONT_SPECS: tuple[FontSpec, ...] = (
    # --- Latin (SIL OFL 1.1 & Apache-2.0) ---
    FontSpec(
        "Montserrat-Regular.ttf",
        "Montserrat",
        "SIL OFL 1.1",
        (
            "https://cdn.jsdelivr.net/gh/JulietaUla/Montserrat@master/fonts/ttf/Montserrat-Regular.ttf",
            "https://github.com/google/fonts/raw/main/ofl/montserrat/Montserrat%5Bwght%5D.ttf",
        ),
    ),
    FontSpec(
        "Montserrat-Bold.ttf",
        "Montserrat",
        "SIL OFL 1.1",
        (
            "https://cdn.jsdelivr.net/gh/JulietaUla/Montserrat@master/fonts/ttf/Montserrat-Bold.ttf",
        ),
    ),
    FontSpec(
        "Montserrat-ExtraBold.ttf",
        "Montserrat",
        "SIL OFL 1.1",
        (
            "https://cdn.jsdelivr.net/gh/JulietaUla/Montserrat@master/fonts/ttf/Montserrat-ExtraBold.ttf",
        ),
    ),
    FontSpec(
        "Montserrat-Black.ttf",
        "Montserrat",
        "SIL OFL 1.1",
        (
            "https://cdn.jsdelivr.net/gh/JulietaUla/Montserrat@master/fonts/ttf/Montserrat-Black.ttf",
        ),
    ),
    FontSpec(
        "Inter-Bold.ttf",
        "Inter",
        "SIL OFL 1.1",
        (
            "https://github.com/google/fonts/raw/main/ofl/inter/Inter%5Bopsz%2Cwght%5D.ttf",
            "https://cdn.jsdelivr.net/gh/rsms/inter@master/docs/font-files/Inter-Bold.ttf",
        ),
    ),
    FontSpec(
        "Anton-Regular.ttf",
        "Anton",
        "SIL OFL 1.1",
        (
            "https://github.com/google/fonts/raw/main/ofl/anton/Anton-Regular.ttf",
        ),
    ),
    FontSpec(
        "BebasNeue-Regular.ttf",
        "Bebas Neue",
        "SIL OFL 1.1",
        (
            "https://github.com/google/fonts/raw/main/ofl/bebasneue/BebasNeue-Regular.ttf",
        ),
    ),
    FontSpec(
        "LuckiestGuy-Regular.ttf",
        "Luckiest Guy",
        "Apache-2.0",
        (
            "https://github.com/google/fonts/raw/main/apache/luckiestguy/LuckiestGuy-Regular.ttf",
        ),
    ),
    FontSpec(
        "PlayfairDisplay-Bold.ttf",
        "Playfair Display",
        "SIL OFL 1.1",
        (
            "https://github.com/google/fonts/raw/main/ofl/playfairdisplay/PlayfairDisplay%5Bwght%5D.ttf",
            "https://cdn.jsdelivr.net/gh/google/fonts@main/ofl/playfairdisplay/static/PlayfairDisplay-Bold.ttf",
        ),
    ),
    FontSpec(
        "PlayfairDisplay-Italic.ttf",
        "Playfair Display",
        "SIL OFL 1.1",
        (
            "https://github.com/google/fonts/raw/main/ofl/playfairdisplay/PlayfairDisplay-Italic%5Bwght%5D.ttf",
            "https://cdn.jsdelivr.net/gh/google/fonts@main/ofl/playfairdisplay/static/PlayfairDisplay-BoldItalic.ttf",
        ),
    ),
    FontSpec(
        "DMSerifDisplay-Regular.ttf",
        "DM Serif Display",
        "SIL OFL 1.1",
        (
            "https://github.com/google/fonts/raw/main/ofl/dmserifdisplay/DMSerifDisplay-Regular.ttf",
        ),
    ),
    FontSpec(
        "RockSalt-Regular.ttf",
        "Rock Salt",
        "Apache-2.0",
        (
            "https://github.com/google/fonts/raw/main/apache/rocksalt/RockSalt-Regular.ttf",
        ),
    ),
    FontSpec(
        "Poppins-Bold.ttf",
        "Poppins",
        "SIL OFL 1.1",
        (
            "https://github.com/google/fonts/raw/main/ofl/poppins/Poppins-Bold.ttf",
        ),
    ),
    FontSpec(
        "Poppins-ExtraBold.ttf",
        "Poppins",
        "SIL OFL 1.1",
        (
            "https://github.com/google/fonts/raw/main/ofl/poppins/Poppins-ExtraBold.ttf",
        ),
    ),
    # --- Devanagari / Hindi (SIL OFL 1.1) ---
    FontSpec(
        "NotoSansDevanagari-SemiBold.ttf",
        "Noto Sans Devanagari",
        "SIL OFL 1.1",
        (
            "https://github.com/google/fonts/raw/main/ofl/notosansdevanagari/NotoSansDevanagari%5Bwdth%2Cwght%5D.ttf",
        ),
    ),
    FontSpec(
        "NotoSansDevanagari-Bold.ttf",
        "Noto Sans Devanagari",
        "SIL OFL 1.1",
        (
            "https://github.com/google/fonts/raw/main/ofl/notosansdevanagari/NotoSansDevanagari%5Bwdth%2Cwght%5D.ttf",
        ),
    ),
    FontSpec(
        "Teko-Bold.ttf",
        "Teko",
        "SIL OFL 1.1",
        (
            "https://github.com/google/fonts/raw/main/ofl/teko/Teko%5Bwght%5D.ttf",
        ),
    ),
    FontSpec(
        "Khand-Bold.ttf",
        "Khand",
        "SIL OFL 1.1",
        (
            "https://github.com/google/fonts/raw/main/ofl/khand/Khand-Bold.ttf",
        ),
    ),
    FontSpec(
        "Mukta-Bold.ttf",
        "Mukta",
        "SIL OFL 1.1",
        (
            "https://github.com/google/fonts/raw/main/ofl/mukta/Mukta-Bold.ttf",
        ),
    ),
    FontSpec(
        "Hind-Medium.ttf",
        "Hind",
        "SIL OFL 1.1",
        (
            "https://github.com/google/fonts/raw/main/ofl/hind/Hind-Medium.ttf",
        ),
    ),
    FontSpec(
        "Hind-Bold.ttf",
        "Hind",
        "SIL OFL 1.1",
        (
            "https://github.com/google/fonts/raw/main/ofl/hind/Hind-Bold.ttf",
        ),
    ),
    FontSpec(
        "Baloo2-ExtraBold.ttf",
        "Baloo 2",
        "SIL OFL 1.1",
        (
            "https://github.com/google/fonts/raw/main/ofl/baloo2/Baloo2%5Bwght%5D.ttf",
        ),
    ),
    FontSpec(
        "RozhaOne-Regular.ttf",
        "Rozha One",
        "SIL OFL 1.1",
        (
            "https://github.com/google/fonts/raw/main/ofl/rozhaone/RozhaOne-Regular.ttf",
        ),
    ),
    FontSpec(
        "Kalam-Bold.ttf",
        "Kalam",
        "SIL OFL 1.1",
        (
            "https://github.com/google/fonts/raw/main/ofl/kalam/Kalam-Bold.ttf",
        ),
    ),
)


def download_font(urls: tuple[str, ...], dest: Path, timeout: int = 30) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".ttf.part")
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Clipu-FontDownloader/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    continue
                data = resp.read()
            if len(data) < 10_000:
                continue
            tmp.write_bytes(data)
            tmp.replace(dest)
            return True
        except Exception as exc:
            print(f"[WARN] Source failed for {dest.name} ({url}): {exc}")
            tmp.unlink(missing_ok=True)
    return False


def write_licenses_manifest(fonts_dir: Path) -> Path:
    lines = [
        "Clipu Commercial-Safe Font Bundle Licenses",
        "=========================================",
        "All bundled caption & template fonts below are licensed under SIL Open Font License 1.1 (SIL OFL 1.1)",
        "or Apache License 2.0 (Apache-2.0) and are safe for commercial SaaS video rendering.",
        "",
    ]
    for spec in FONT_SPECS:
        present = (fonts_dir / spec.filename).exists()
        status = "bundled" if present else "missing"
        lines.append(f"- {spec.filename} | Family: {spec.family} | License: {spec.license_name} | Status: {status}")
    out = fonts_dir / "LICENSES.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Download SIL OFL 1.1 & Apache-2.0 fonts into assets/fonts/.")
    parser.add_argument(
        "--fonts-dir",
        default=os.environ.get("ASSETS_FONTS_DIR", "./assets/fonts"),
        help="Target fonts directory",
    )
    args = parser.parse_args()
    fonts_dir = Path(args.fonts_dir)
    fonts_dir.mkdir(parents=True, exist_ok=True)

    ok_count = 0
    for spec in FONT_SPECS:
        dest = fonts_dir / spec.filename
        if dest.exists() and dest.stat().st_size > 10_000:
            print(f"[OK] {spec.filename} already exists ({dest.stat().st_size // 1024} KB)")
            ok_count += 1
            continue
        print(f"[DL] Fetching {spec.filename} ({spec.license_name})...")
        if download_font(spec.urls, dest):
            print(f"[OK] Downloaded {spec.filename} ({dest.stat().st_size // 1024} KB)")
            ok_count += 1
        else:
            print(f"[WARN] Could not fetch {spec.filename}")

    lic_path = write_licenses_manifest(fonts_dir)
    print(f"[OK] Wrote license manifest -> {lic_path} ({ok_count}/{len(FONT_SPECS)} fonts present)")
    return 0 if ok_count == len(FONT_SPECS) else 1


if __name__ == "__main__":
    sys.exit(main())
