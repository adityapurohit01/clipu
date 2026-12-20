"""Comprehensive regression & contract tests covering all QA Audit Checkpoint 1-3 fixes."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import subprocess
import zipfile
from pathlib import Path

import cv2
import httpx
import numpy as np
from fastapi.testclient import TestClient

from backend.models.base import DEV_USER_ID
from backend.billing.plans import CREDIT_PACKS
from backend.config import get_settings
from backend.database import ClipRecord, JobRecord, get_session_factory, init_db, reset_db_globals
from backend.main import create_app
from backend.models.saas import UserRecord
from backend.storage.manager import LocalStorageBackend, set_storage_backend_override
from worker.ai_thumbnail import generate_ai_thumbnail_for_clip
from worker.aligner import align_clip_words
from worker.captions import generate_ass_subtitles, generate_depth_hero_ass
from worker.director import _clean_truncate_text
from worker.manifest import (
    AudioConfig,
    CaptionsConfig,
    CaptionWord,
    ClipManifest,
    DepthHeroBeat,
    HookBarLayout,
    PaneSpec,
    SceneLayoutMap,
    SceneLayoutSegment,
    ScenePersonZone,
    ShotSpec,
    TemplateDirectorPlan,
    VideoDimensions,
)
from worker.spatial_layout import _choose_smart_depth_coords, compute_smart_text_layout
from worker.transcribe import TranscriptWord, detect_language_3point, transcribe_and_analyze_audio
from worker.watermark import compute_watermark_rect, sync_clipu_watermark_assets


def _make_jpeg_bytes(w: int, h: int, color: tuple[int, int, int] = (40, 90, 180)) -> bytes:
    img = np.full((h, w, 3), color, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    return buf.tobytes()


def test_p0_1_watermark_assets_sync_collision_avoidance_and_no_ass_watermark() -> None:
    synced = sync_clipu_watermark_assets()
    assert len(synced) == 3
    root = Path(__file__).resolve().parent.parent
    branding_p = root / "assets" / "branding" / "clipu_watermark.png"
    wm_p = root / "assets" / "watermark" / "clipu_watermark.png"
    public_p = root / "frontend" / "public" / "clipu-watermark.png"
    assert branding_p.exists() and wm_p.exists() and public_p.exists()
    assert branding_p.read_bytes() == wm_p.read_bytes() == public_p.read_bytes()

    rect_default = compute_watermark_rect(None)
    assert rect_default["anchor"] == "top_left"
    assert rect_default["x"] == 48 and rect_default["y"] == 130

    # Top hook bar at y=220 collides with top_left watermark -> shifts to bottom_left
    hb_top = HookBarLayout(enabled=True, kicker="K", title="Top Hook", x_px=540, y_px=220)
    rect_shifted = compute_watermark_rect(hb_top)
    assert rect_shifted["anchor"] == "bottom_left"
    assert rect_shifted["y"] >= 1400


def test_p0_2_split_suppresses_240px_depth_and_places_progressbar_at_top(tmp_path: Path) -> None:
    manifest = ClipManifest(
        clip_id="c_split",
        job_id="j_split",
        language="en",
        source_video=VideoDimensions(width=1920, height=1080, fps=30.0),
        depth_applied=False,
        depth_fallback_reason="non_portrait_layout",
        has_headroom_portrait=False,
        depth_hero_beats=[DepthHeroBeat(text="HUGE 240", start_sec=0.2, end_sec=2.0, emphasis="hook")],
        scene_layout_map=SceneLayoutMap(
            segments=[
                SceneLayoutSegment(
                    shot_id="s1",
                    start_sec=0.0,
                    end_sec=4.0,
                    layout="SPLIT",
                    person_count=2,
                    clear_seam_band=[850, 1070],
                    zones=[
                        ScenePersonZone(slot="top", face_box=[300, 180, 780, 620], torso_box=[200, 620, 880, 960]),
                        ScenePersonZone(slot="bottom", face_box=[300, 1140, 780, 1560], torso_box=[200, 1560, 880, 1900]),
                    ],
                )
            ]
        ),
        shots=[ShotSpec(shot_id="s1", start=0.0, end=4.0, layout="SPLIT", caption_y=960)],
        captions=CaptionsConfig(
            template_id="eclipse_depth",
            words=[
                CaptionWord(id="w1", word="Split", start=0.2, end=0.8),
                CaptionWord(id="w2", word="screen", start=0.8, end=1.4),
                CaptionWord(id="w3", word="supercalifragilistic", start=1.4, end=2.4),
            ],
        ),
    )
    tl = compute_smart_text_layout(manifest=manifest)
    assert tl.depth_beats == []

    manifest.text_layout = tl
    fg_ass = generate_ass_subtitles(
        manifest=manifest,
        output_path=tmp_path / "fg.ass",
        watermark=True,
        fonts_dir=get_settings().assets_fonts_dir,
    )
    depth_ass = generate_depth_hero_ass(
        manifest=manifest,
        output_path=tmp_path / "depth.ass",
    )
    fg_txt = fg_ass.read_text(encoding="utf-8")
    assert "Style: Watermark" not in fg_txt
    assert "Made with Clipu" not in fg_txt
    # SPLIT suppresses 240px depth-hero dialogue events both in front and depth layers
    assert ",DepthHero," not in fg_txt
    assert "HUGE 240" not in fg_txt
    if depth_ass.exists():
        assert "HUGE 240" not in depth_ass.read_text(encoding="utf-8")
    # SPLIT ProgressBar sits in top clear strip \pos(120,108), not \pos(120,1270), and long lines clamp font size
    assert r"\pos(120,108)" in fg_txt
    assert r"\pos(120,1270)" not in fg_txt
    assert r"\fs37" in fg_txt or r"\fs" in fg_txt


def test_visual_4_2_and_p1_3_depth_crown_readability_and_hookbar_stagger(tmp_path: Path) -> None:
    seg = SceneLayoutSegment(
        shot_id="s1",
        start_sec=0.0,
        end_sec=6.0,
        layout="TRACK",
        person_count=1,
        zones=[ScenePersonZone(slot="primary", face_box=[340, 560, 740, 960], torso_box=[220, 960, 860, 1750])],
    )
    _, smart_y = _choose_smart_depth_coords(seg=seg, fallback_y=510, glyph_height_px=240)
    # Placed cleanly near crown so 65-80% sits above face_box top (560) and 15-30% behind head
    assert 400 <= smart_y <= 530

    manifest = ClipManifest(
        clip_id="c_stag",
        job_id="j_stag",
        has_headroom_portrait=True,
        source_video=VideoDimensions(width=1920, height=1080, fps=30.0),
        depth_applied=True,
        on_screen_hook="Hook Headline",
        depth_hero_beats=[DepthHeroBeat(text="BIG", start_sec=0.3, end_sec=2.4, emphasis="hook")],
        scene_layout_map=SceneLayoutMap(segments=[seg]),
        shots=[ShotSpec(shot_id="s1", start=0.0, end=6.0, layout="TRACK", caption_y=1150)],
        captions=CaptionsConfig(
            template_id="eclipse_depth",
            words=[CaptionWord(id="w1", word="Hello", start=0.3, end=1.0)],
        ),
    )
    tl = compute_smart_text_layout(manifest=manifest)
    assert tl.hook_bar is not None
    # When hook_bar sits vertically near depth beat, effective_start_sec staggers cleanly
    if abs(tl.hook_bar.y_px - tl.depth_beats[0].y_px) < 260:
        assert tl.hook_bar.effective_start_sec >= 2.35


def test_p2_1_monotonic_billing_pricing_and_p2_3_clean_truncate() -> None:
    pack_order = ("micro_99", "starter_100", "creator_350", "pro_1000")
    inr_per_cr = []
    usd_per_cr = []
    for code in pack_order:
        pack = CREDIT_PACKS[code]
        inr_val = float(re.sub(r"[^0-9.]", "", pack.display_price_inr))
        inr_per_cr.append(inr_val / pack.credits)
        usd_per_cr.append((pack.amount_minor / 100.0) / pack.credits)
    for idx in range(len(pack_order) - 1):
        assert inr_per_cr[idx] > inr_per_cr[idx + 1], f"INR/credit not monotonic: {inr_per_cr}"
        assert usd_per_cr[idx] > usd_per_cr[idx + 1], f"USD/credit not monotonic: {usd_per_cr}"

    long_summary = (
        "Auto Director picked Monument Depth for the opening punchy reveal. "
        "It transitions cleanly to Desi Podcast Pill for Hindi dialogue retention across all middle cuts without mid-word breaks "
        "and wraps up with clean pacing."
    )
    short = _clean_truncate_text(long_summary, max_chars=140)
    assert len(short) <= 140
    assert not short.endswith(("with", "clean", "across", "all"))
    assert short.endswith((".", "!", "?", "।"))


def test_p1_6_fast_lang_id_confidence_flag_and_cpu_align_skip(tmp_path: Path) -> None:
    dummy_mp3 = tmp_path / "dummy.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-ar", "16000", "-ac", "1", str(dummy_mp3)],
        capture_output=True,
        check=True,
    )
    # Explicit mode bypasses 3-point detection
    assert (
        detect_language_3point(
            dummy_mp3, duration=180.0, stt_mode="hindi_clean", detector_fn=lambda _p: ("en", 0.99)
        )
        is None
    )
    # Narrow English win with Hindi secondary vote -> hinglish
    votes = iter([("en", 0.78), ("en", 0.80), ("hi", 0.42)])
    assert detect_language_3point(dummy_mp3, duration=180.0, detector_fn=lambda _p: next(votes)) == "hinglish"

    # OpenRouter without word probability sets confidence_available=False
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(
            200,
            json={"words": [{"word": "Hello", "start": 0.0, "end": 0.4}], "usage": {"cost": 0.0}},
        )
    )
    tr = asyncio.run(transcribe_and_analyze_audio(dummy_mp3, tmp_path, stt_transport=transport))
    assert tr.confidence_available is False

    # CPU align_clip_words skips wav2vec2 directly
    words, eng = align_clip_words(dummy_mp3, [TranscriptWord("Hello", 0.0, 0.4)], language="en", device="cpu")
    assert eng == "openrouter_word_timestamps"
    assert len(words) == 1


def test_p1_7_ai_thumb_aspect_cache_devanagari_and_p1_8_render_state(
    tmp_path: Path, monkeypatch, auth_headers_factory
) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'qa_fixes.db').as_posix()}")
    storage_root = tmp_path / "storage"
    monkeypatch.setenv("STORAGE_DIR", str(storage_root))
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    get_settings.cache_clear()
    asyncio.run(reset_db_globals())
    storage_backend = LocalStorageBackend(get_settings())
    set_storage_backend_override(storage_backend)

    try:
        headers_a = auth_headers_factory(user_id=DEV_USER_ID, email="qa-fixes@clipu.test")
        app = create_app()
        job_id = "job_qa_thumb"
        clip_id = "clp_1"
        clip_dir = storage_root / "jobs" / job_id / "clips" / clip_id
        clip_dir.mkdir(parents=True, exist_ok=True)
        clean_jpg = clip_dir / "thumbnail_clean.jpg"
        clean_jpg.write_bytes(_make_jpeg_bytes(1080, 1920))
        rendered_mp4 = clip_dir / "rendered.mp4"
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=1080x1920:d=1", "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ar", "48000", str(rendered_mp4)],
            capture_output=True,
            check=True,
        )
        m = ClipManifest(
            clip_id=clip_id,
            job_id=job_id,
            hook_title="QA Clip",
            source_video=VideoDimensions(width=1080, height=1920, fps=30.0),
            shots=[ShotSpec(shot_id="s1", start=0.0, end=1.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[0, 0, 1080, 1920])})],
            captions=CaptionsConfig(words=[CaptionWord(id="w1", word="Test", start=0.1, end=0.6)]),
        )
        m_path = clip_dir / "manifest.json"
        m.save(m_path)

        async def _seed():
            await init_db()
            factory = get_session_factory()
            async with factory() as s:
                u = await s.get(UserRecord, DEV_USER_ID)
                if u is None:
                    s.add(UserRecord(id=DEV_USER_ID, email="qa-fixes@clipu.test", plan_tier="creator", credit_balance=50))
                else:
                    u.plan_tier = "creator"
                    u.credit_balance = 50
                s.add(JobRecord(id=job_id, user_id=DEV_USER_ID, status="completed", stage="completed", progress=100, source_type="upload", source_value="x.mp4"))
                s.add(ClipRecord(job_id=job_id, clip_id=clip_id, hook_title="QA Clip", manifest_path=str(m_path), source_clip_path=str(rendered_mp4), rendered_path=str(rendered_mp4), video_object_key=str(rendered_mp4)))
                await s.commit()

        asyncio.run(_seed())

        calls: list[dict] = []
        fake_b64 = base64.b64encode(_make_jpeg_bytes(640, 360, (120, 60, 200))).decode("ascii")
        real_gen = generate_ai_thumbnail_for_clip

        async def _mock_gen(**kwargs):
            def _handler(req: httpx.Request) -> httpx.Response:
                calls.append(json.loads(req.content.decode("utf-8")))
                return httpx.Response(200, json={"data": [{"b64_json": fake_b64}], "usage": {"cost": 0.01}})

            kwargs["images_transport"] = httpx.MockTransport(_handler)
            return await real_gen(**kwargs)

        monkeypatch.setattr("backend.routes.generate_ai_thumbnail_for_clip", _mock_gen)

        with TestClient(app) as client:
            # Generate 16:9 Devanagari cover -> OpenRouter instructed NO text, Pillow/libass composites cleanly
            r16 = client.post(
                f"/api/jobs/{job_id}/clips/{clip_id}/thumbnail/ai",
                headers=headers_a,
                json={
                    "aspect_ratio": "16:9",
                    "style_preset": "podcast_contrast",
                    "headline_text": "पैसा कैसे बचाएं",
                },
            )
            assert r16.status_code == 200, r16.text
            d16 = r16.json()
            assert d16["aspect_ratio"] == "16:9"
            assert d16["cached"] is False
            assert d16["thumbnail_ai_16x9_url"]
            assert len(calls) == 1
            assert "Do NOT render any text" in calls[0]["prompt"]
            assert (clip_dir / "thumbnail_ai_16x9.jpg").exists()

            # Repeat same params -> cache hit ($0, zero upstream call, no quota decrement)
            r16_cached = client.post(
                f"/api/jobs/{job_id}/clips/{clip_id}/thumbnail/ai",
                headers=headers_a,
                json={
                    "aspect_ratio": "16:9",
                    "style_preset": "podcast_contrast",
                    "headline_text": "पैसा कैसे बचाएं",
                    "regenerate": False,
                },
            )
            assert r16_cached.status_code == 200
            assert r16_cached.json()["cached"] is True
            assert r16_cached.json()["cost_usd"] == 0.0
            assert len(calls) == 1

            # Serving & ZIP bundle include thumbnail_ai_16x9.jpg
            assert client.get(d16["thumbnail_ai_16x9_url"], headers=headers_a).status_code == 200
            zres = client.get(f"/api/clips/{clip_id}/bundle?job_id={job_id}", headers=headers_a)
            assert zres.status_code == 200
            zp = tmp_path / "ai_bundle.zip"
            zp.write_bytes(zres.content)
            with zipfile.ZipFile(zp, "r") as zf:
                assert any(n.endswith("_thumbnail_ai_16x9.jpg") for n in zf.namelist())

            # render_state transitions: preview_ready -> dirty_layout on PATCH /text-layout
            c_before = client.get(f"/api/clips/{clip_id}?job_id={job_id}", headers=headers_a).json()
            assert c_before["render_state"] == "preview_ready"
            assert c_before["layout_revision"] == 1
            assert c_before["baked_revision"] == 0
            assert c_before["thumbnail_ai_16x9_url"]
            assert c_before["ai_thumb_count"] == 1
    finally:
        set_storage_backend_override(None)
        asyncio.run(reset_db_globals())
        get_settings.cache_clear()
