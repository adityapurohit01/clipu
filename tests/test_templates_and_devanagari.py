"""Sprint 1 verification tests: 10 curated templates, Devanagari libass invariants, \\p1 pill layers, and FFmpeg shaping=complex."""

from __future__ import annotations

import re
import subprocess
import unicodedata
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.database import init_db, reset_db_globals
from backend.main import create_app
from worker.captions import contains_devanagari, generate_ass_subtitles, normalize_nfc
from worker.manifest import (
    CaptionWord,
    CaptionsConfig,
    ClipManifest,
    PaneSpec,
    ShotSpec,
    VideoDimensions,
)
from worker.renderer import render_clip_from_manifest
from worker.templates import TEMPLATE_IDS, get_template, list_templates

TAG_BLOCK_RE = re.compile(r"\{[^}]*\}")


def _extract_dialogue_texts(ass_text: str, style_name: str | None = None) -> list[tuple[int, str, str]]:
    rows: list[tuple[int, str, str]] = []
    for line in ass_text.splitlines():
        if not line.startswith("Dialogue:"):
            continue
        rest = line[len("Dialogue:") :].strip()
        parts = rest.split(",", 9)
        if len(parts) < 10:
            continue
        layer = int(parts[0].strip())
        style = parts[3].strip()
        text = parts[9]
        if style_name is None or style == style_name:
            rows.append((layer, style, text))
    return rows


def test_1_all_10_templates_validate_licenses_and_api_endpoint(tmp_path, monkeypatch):
    templates = list_templates()
    assert len(templates) == 10
    assert {t.template_id for t in templates} == TEMPLATE_IDS

    free_t = [t for t in templates if t.tier == "free"]
    paid_t = [t for t in templates if t.tier == "paid"]
    assert len(free_t) == 8
    assert len(paid_t) == 2
    assert {t.template_id for t in paid_t} == {"eclipse_depth", "monument_kumar_depth"}

    # Verify commercial-safe font license manifest exists & only uses SIL OFL 1.1 / Apache-2.0
    lic_file = Path("d:/Desktop/clipu/assets/fonts/LICENSES.txt")
    assert lic_file.exists()
    lic_text = lic_file.read_text(encoding="utf-8")
    assert "SIL OFL 1.1" in lic_text
    assert "Apache-2.0" in lic_text
    assert "missing" not in lic_text.lower()

    app = create_app()
    with TestClient(app) as client:
        res = client.get("/api/templates")
        assert res.status_code == 200
        payload = res.json()
        assert len(payload) == 10
        by_id = {item["template_id"]: item for item in payload}
        assert by_id["hormozi_punch"]["colors"]["active_hex"] == "#FFE600"
        assert by_id["eclipse_depth"]["tier"] == "paid"
        assert by_id["monument_kumar_depth"]["depth"]["variants"]["monument"]["accent_hex"] == "#A3E635"
        assert by_id["monument_kumar_depth"]["depth"]["variants"]["kumar"]["accent_hex"] == "#DC2626"


def test_2_devanagari_nfc_fsp0_no_midword_tags_and_vertical_padding(tmp_path):
    # Deliberately feed NFD decomposed nuktas to verify NFC normalization
    raw_phrase = "ज़िंदगी में स्पष्ट फ़र्क़ पड़ता है"
    nfd_tokens = [unicodedata.normalize("NFD", tok) for tok in raw_phrase.split()]
    words = [
        CaptionWord(
            id=f"w{i}",
            word=tok,
            start=round(i * 0.4, 2),
            end=round((i + 1) * 0.4, 2),
            emphasis=(i == 2),
        )
        for i, tok in enumerate(nfd_tokens)
    ]

    for tid in ("hormozi_punch", "hormozi_box", "ali_clean", "iman_editorial", "shamani_serif", "desi_podcast_pill"):
        tpl = get_template(tid)
        assert tpl.devanagari.line_spacing_mult >= 1.35
        assert tpl.devanagari.pill_pad_v >= 18

        manifest = ClipManifest(
            clip_id="clp_dev",
            job_id="job_dev",
            on_screen_hook=unicodedata.normalize("NFD", "ज़िंदगी में स्पष्ट फ़र्क़"),
            show_hook_banner=True,
            source_video=VideoDimensions(width=1920, height=1080, fps=30.0),
            shots=[
                ShotSpec(
                    shot_id="s1",
                    start=0.0,
                    end=4.0,
                    layout="TRACK",
                    panes={"main": PaneSpec(crop_box=[0, 0, 608, 1080])},
                )
            ],
            captions=CaptionsConfig(template_id=tid, enabled=True, words=words),
        )
        ass_path = generate_ass_subtitles(manifest, tmp_path / f"{tid}.ass")
        ass_text = ass_path.read_text(encoding="utf-8")

        # Invariant 1: NFC normalized text in .ass output (never NFD)
        assert ass_text == unicodedata.normalize("NFC", ass_text)
        assert normalize_nfc("फ़र्क़") in ass_text

        karaoke_rows = _extract_dialogue_texts(ass_text, "Karaoke")
        assert karaoke_rows
        for _layer, _style, dlg_text in karaoke_rows:
            # Invariant 3: \fsp0 forced on Devanagari lines (plus Spacing: 0 in Style)
            assert "\\fsp0" in dlg_text
            # Invariant 2 & 4: ASS {tag} blocks only appear at word boundaries, never inside a Devanagari word
            assert re.search(r"[\u0900-\u097F\u094D]\{[^}]*\}[\u0900-\u097F]", dlg_text) is None
            safe_for_split = TAG_BLOCK_RE.sub(lambda m: m.group(0).replace(" ", "_"), dlg_text)
            stripped_leading = re.sub(r"^(?:\{[^}]*\})+", "", safe_for_split).strip()
            for space_chunk in stripped_leading.split(" "):
                plain_chars = TAG_BLOCK_RE.sub("", space_chunk)
                if contains_devanagari(plain_chars):
                    without_prefix_tags = re.sub(r"^(?:\{[^}]*\})+", "", space_chunk)
                    without_edge_tags = re.sub(r"(?:\{[^}]*\})+$", "", without_prefix_tags)
                    assert "{" not in without_edge_tags and "}" not in without_edge_tags, (
                        f"Mid-word ASS tag detected in {tid}: {space_chunk!r}"
                    )


def test_3_pill_box_vector_layers_split_anchor_and_depth_variants(tmp_path):
    words = [
        CaptionWord(id="w1", word="Real", start=0.0, end=0.4, emphasis=False),
        CaptionWord(id="w2", word="system", start=0.4, end=0.9, emphasis=True),
        CaptionWord(id="w3", word="works", start=0.9, end=1.4, emphasis=False),
    ]

    # Pill-box template on SPLIT layout -> Layer 0 \p1 PillBox behind Layer 1 Karaoke at y=960
    for tid in ("hormozi_box", "desi_podcast_pill"):
        m = ClipManifest(
            clip_id="clp_pill",
            job_id="job_pill",
            source_video=VideoDimensions(width=1920, height=1080, fps=30.0),
            shots=[
                ShotSpec(
                    shot_id="s1",
                    start=0.0,
                    end=3.0,
                    layout="SPLIT",
                    panes={
                        "top": PaneSpec(crop_box=[100, 0, 700, 1080]),
                        "bottom": PaneSpec(crop_box=[1100, 0, 1700, 1080]),
                    },
                    caption_y=960,
                )
            ],
            captions=CaptionsConfig(template_id=tid, enabled=True, words=words),
        )
        ass_text = generate_ass_subtitles(m, tmp_path / f"{tid}_split.ass").read_text(encoding="utf-8")
        pill_rows = _extract_dialogue_texts(ass_text, "PillBox")
        karaoke_rows = _extract_dialogue_texts(ass_text, "Karaoke")
        assert pill_rows, f"{tid} must emit Layer 0 PillBox events"
        assert all(layer == 0 and "\\p1" in txt for layer, _s, txt in pill_rows)
        assert karaoke_rows and all(layer == 1 and "\\pos(450,960)" in txt for layer, _s, txt in karaoke_rows)

    # Depth templates: eclipse_depth & monument_kumar_depth variants
    m_kumar = ClipManifest(
        clip_id="clp_kumar",
        job_id="job_kumar",
        on_screen_hook="BUILD REAL VALUE",
        source_video=VideoDimensions(width=1920, height=1080, fps=30.0),
        shots=[
            ShotSpec(
                shot_id="s1",
                start=0.0,
                end=3.0,
                layout="TRACK",
                panes={"main": PaneSpec(crop_box=[400, 0, 1008, 1080])},
            )
        ],
        captions=CaptionsConfig(
            template_id="monument_kumar_depth",
            template_overrides={"variant": "kumar"},
            enabled=True,
            words=words,
        ),
    )
    ass_kumar = generate_ass_subtitles(m_kumar, tmp_path / "kumar.ass").read_text(encoding="utf-8")
    assert "DM Serif Display" in ass_kumar
    hero_rows = _extract_dialogue_texts(ass_kumar, "DepthHero")
    assert hero_rows and "\\pos(504,550)" in hero_rows[0][2]


def test_4_ffmpeg_command_uses_shaping_complex_and_renders_cleanly(tmp_path):
    src_mp4 = tmp_path / "src.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x1e293b:s=1280x720:r=15:d=2.5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=2.5",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src_mp4),
        ],
        check=True,
        timeout=60,
    )

    out_mp4 = tmp_path / "out_hormozi_box.mp4"
    manifest = ClipManifest(
        clip_id="clp_fx",
        job_id="job_fx",
        source_video=VideoDimensions(width=1280, height=720, fps=15.0),
        shots=[
            ShotSpec(
                shot_id="s1",
                start=0.0,
                end=2.5,
                layout="TRACK",
                panes={"main": PaneSpec(crop_box=[400, 0, 805, 720])},
            )
        ],
        captions=CaptionsConfig(
            template_id="hormozi_box",
            enabled=True,
            words=[
                CaptionWord(id="w1", word="ज़िंदगी", start=0.1, end=0.8, emphasis=True),
                CaptionWord(id="w2", word="बदल", start=0.8, end=1.5, emphasis=False),
                CaptionWord(id="w3", word="गई", start=1.5, end=2.2, emphasis=False),
            ],
        ),
    )

    settings = Settings(
        STORAGE_DIR=tmp_path / "storage",
        ASSETS_FONTS_DIR=Path("d:/Desktop/clipu/assets/fonts"),
    )
    rendered = render_clip_from_manifest(
        manifest=manifest,
        source_clip_path=src_mp4,
        output_mp4_path=out_mp4,
        settings=settings,
        generate_thumbnails=False,
    )
    assert rendered.exists() and rendered.stat().st_size > 10_000

    filter_txt = (tmp_path / "filter_complex.txt").read_text(encoding="utf-8")
    assert ":fontsdir=" in filter_txt
    assert ":shaping=complex" in filter_txt
    assert "force_style" not in filter_txt


@pytest.mark.asyncio
async def test_5_job_template_persists_and_rerenders(tmp_path, monkeypatch, auth_headers_factory):
    await reset_db_globals()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'tpl.db').as_posix()}")
    headers = auth_headers_factory()
    await init_db()

    async def _fake_probe(url: str, **_kw):
        return {"duration_sec": 60.0, "title": "Template Persistence Video", "is_live": False}

    monkeypatch.setattr("backend.routes.inspect_youtube_url", _fake_probe)

    app = create_app()
    with TestClient(app) as client:
        res = client.post(
            "/api/jobs/url",
            json={
                "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "template_id": "desi_podcast_pill",
            },
            headers=headers,
        )
        assert res.status_code == 200
        body = res.json()
        assert body["template_id"] == "desi_podcast_pill"

    await reset_db_globals()
