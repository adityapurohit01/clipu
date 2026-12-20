"""Wave 2 verification tests: Prompt-to-Clip, Episode Pack, Draggable Hook Bar, Progress Bar, Noto Emoji PNG Overlay, Pure-Python NLE Timelines, Pro Custom Fonts, and ₹99 Micro-Pack."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import uuid
import xml.etree.ElementTree as ET
import zipfile
from fractions import Fraction
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.config import get_settings
from backend.database import ClipRecord, JobRecord, get_session_factory, init_db, reset_db_globals
from backend.main import app
from backend.models.base import DEV_USER_ID
from backend.models.saas import UserRecord
from backend.storage.manager import LocalStorageBackend, set_storage_backend_override
from worker.captions import _COLOR_EMOJI_RE, generate_ass_subtitles
from worker.highlights import (
    curate_highlights,
    format_episode_notes_txt,
    generate_episode_pack,
)
from worker.manifest import (
    CaptionWord,
    ClipManifest,
    EmojiOverlaySpec,
    HookBarLayout,
    PaneSpec,
    ShotSpec,
    TextLayoutConfig,
    TextLayoutForegroundCue,
    TextLayoutWord,
    VideoDimensions,
)
from worker.nle_timeline import (
    fps_to_fraction,
    seconds_to_frame_count,
    write_nle_timeline_files,
)
from worker.renderer import bake_clip_from_clean_plate, probe_media, render_clip_from_manifest
from worker.spatial_layout import suggest_emoji_overlays
from worker.transcribe import TranscriptResult, TranscriptSegment, TranscriptWord


def _build_minimal_sfnt_ttf(family_name: str = "ClipuBrandSans") -> bytes:
    """Build a minimal valid SFNT TrueType header + `name` table for parser & magic-byte tests."""
    encoded = family_name.encode("utf-16-be")
    # name table header (6 bytes) + 1 NameRecord (12 bytes) + string bytes
    name_hdr = struct.pack(">HHH", 0, 1, 18)
    name_rec = struct.pack(">HHHHHH", 3, 1, 0x0409, 1, len(encoded), 0)
    name_table = name_hdr + name_rec + encoded

    # SFNT offset table (12 bytes) + 1 table record (16 bytes)
    sfnt_offset = struct.pack(">4sHHHH", b"\x00\x01\x00\x00", 1, 16, 0, 0)
    table_offset = 12 + 16
    table_rec = struct.pack(">4sIII", b"name", 0, table_offset, len(name_table))
    return sfnt_offset + table_rec + name_table


def _make_synthetic_video(out_path: Path, duration_sec: float = 3.0) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=size=1280x720:rate=30:duration={duration_sec:.2f}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=48000:duration={duration_sec:.2f}",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "48000",
        "-ac",
        "2",
        str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr


def test_prompt_to_clip_and_episode_pack(tmp_path: Path) -> None:
    import asyncio

    words = [
        TranscriptWord(word=w, start=round(i * 0.6, 2), end=round(i * 0.6 + 0.5, 2), confidence=0.95)
        for i, w in enumerate(
            [
                "Aaj", "hum", "Article", "370", "aur", "startup", "funding", "debate",
                "ke", "baare", "mein", "baat", "karenge", "jo", "bahut", "important",
                "point", "hai", "aur", "iska", "final", "result", "yeh", "nikla",
            ]
        )
    ]
    transcript = TranscriptResult(
        language="hi",
        duration=15.0,
        words=words,
        segments=[TranscriptSegment(text=" ".join(w.word for w in words), start=0.0, end=14.9)],
        energy_timeline=[0.2] * 15,
        peak_seconds=[5],
        energy_100ms=[0.2] * 150,
    )

    seen_system_prompts: list[str] = []

    def handler_matched(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = body.get("messages", [])
        if msgs and msgs[0].get("role") == "system":
            seen_system_prompts.append(msgs[0]["content"])
        if "Episode Pack" in (msgs[1]["content"] if len(msgs) > 1 else ""):
            payload = {
                "youtube_chapters": [
                    {"timestamp": "00:00", "title": "Article 370 Intro"},
                    {"timestamp": "08:30", "title": "Funding Debate"},
                ],
                "show_notes": "Deep dive on Article 370 & startup funding.",
                "key_takeaways": ["Key policy context", "Founder economics"],
                "linkedin_post": "3 takeaways from today's debate.",
                "x_thread": ["1/ Thread start", "2/ Core takeaway"],
            }
        else:
            payload = {
                "candidates": [
                    {
                        "source_start": 0.0,
                        "source_end": 13.8,
                        "is_complete_arc": True,
                        "prompt_matched": True,
                        "arc_type": "debate",
                        "setup_summary": "Introduces Article 370 context",
                        "payoff_summary": "Concludes with core takeaway",
                        "segments": [{"source_start": 0.0, "source_end": 13.8, "role": "body"}],
                        "hook_title": "Article 370 debate",
                        "on_screen_hook": "Article 370 ka poora sach",
                        "thumbnail_text": "ARTICLE 370",
                        "one_line_caption": "Article 370 debate breakdown.",
                        "yt_shorts_title": "Article 370 Debate Explained",
                        "ig_hashtags": ["#podcast", "#india", "#policy"],
                        "yt_hashtags": ["#Shorts", "#podcast", "#india"],
                        "social_caption": "Watch till end.",
                        "virality_reason": "Matches prompt directly",
                        "yt_shorts_score": 88,
                        "ig_reels_score": 84,
                        "best_platform": "both",
                        "depth_hero_beats": [
                            {"text": "ARTICLE 370", "start_sec": 0.5, "end_sec": 2.8, "emphasis": "hook"}
                        ],
                        "axes": {
                            "hook_strength": 88,
                            "standalone_coherence": 85,
                            "emotional_escalation": 80,
                            "information_density_or_payoff": 90,
                            "acoustic_energy": 78,
                        },
                    }
                ]
            }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(payload)}}],
                "usage": {"cost": 0.001},
            },
        )

    settings = get_settings()
    settings.openrouter_api_key = "test-key"
    transport = httpx.MockTransport(handler_matched)

    async def _run():
        cands = await curate_highlights(
            transcript,
            total_duration=15.0,
            target_clips=2,
            max_duration_sec=60.0,
            custom_prompt="jab sir Article 370 samjhate hain",
            settings=settings,
            llm_transport=transport,
        )
        ep = await generate_episode_pack(
            transcript=transcript,
            total_duration=300.0,
            source_title="Policy & Startups Ep 4",
            custom_prompt="Article 370",
            settings=settings,
            llm_transport=transport,
        )
        return cands, ep

    cands, ep = asyncio.run(_run())
    assert any("jab sir Article 370 samjhate hain" in sp for sp in seen_system_prompts)
    assert len(cands) >= 1
    assert "[Notice: No exact match" not in cands[0].virality_reason
    assert ep["youtube_chapters"][0]["timestamp"] == "00:00"

    # Also verify graceful fallback notice when prompt_matched=False
    def handler_unmatched(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "candidates": [
                                        {
                                            "source_start": 0.0,
                                            "source_end": 13.8,
                                            "is_complete_arc": True,
                                            "prompt_matched": False,
                                            "arc_type": "debate",
                                            "segments": [{"source_start": 0.0, "source_end": 13.8, "role": "body"}],
                                            "hook_title": "General debate",
                                            "virality_reason": "Strongest clip in episode.",
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ],
                "usage": {"cost": 0.001},
            },
        )

    cands_fb = asyncio.run(
        curate_highlights(
            transcript,
            total_duration=15.0,
            target_clips=1,
            max_duration_sec=60.0,
            custom_prompt="missing topic xyz",
            settings=settings,
            llm_transport=httpx.MockTransport(handler_unmatched),
        )
    )
    assert len(cands_fb) >= 1
    assert "[Notice: No exact match for 'missing topic xyz'" in cands_fb[0].virality_reason
    notes_txt = format_episode_notes_txt(ep, source_title="Policy & Startups Ep 4")
    assert "YOUTUBE 16:9 CHAPTERS" in notes_txt
    assert "08:30 - Funding Debate" in notes_txt
    assert "LINKEDIN POST" in notes_txt
    assert "X / TWITTER THREAD" in notes_txt


def test_hook_bar_progress_bar_and_no_color_emoji_in_ass(tmp_path: Path) -> None:
    words = [
        CaptionWord(id="w1", word="बजट 🔥", start=0.2, end=0.9),
        CaptionWord(id="w2", word="2026 🚀", start=0.95, end=1.6),
        CaptionWord(id="w3", word="का", start=1.65, end=2.0),
        CaptionWord(id="w4", word="सच 🤯", start=2.05, end=2.8),
    ]
    tl = TextLayoutConfig(
        foreground_cues=[
            TextLayoutForegroundCue(
                id="fg_001",
                segment_index=0,
                template_id="hormozi_punch",
                start_sec=0.2,
                end_sec=2.8,
                lines=["बजट 🔥 2026 🚀", "का सच 🤯"],
                words=[
                    TextLayoutWord(text="बजट 🔥", start_sec=0.2, end_sec=0.9, emphasis=True),
                    TextLayoutWord(text="2026 🚀", start_sec=0.95, end_sec=1.6, emphasis=False),
                    TextLayoutWord(text="का", start_sec=1.65, end_sec=2.0, emphasis=False),
                    TextLayoutWord(text="सच 🤯", start_sec=2.05, end_sec=2.8, emphasis=True),
                ],
                x_px=540,
                y_px=1145,
                ai_x_px=540,
                ai_y_px=1145,
            )
        ],
        hook_bar=HookBarLayout(
            enabled=True,
            kicker="BUDGET 2026",
            title="बजट 2026 का सच 🔥",
            x_px=540,
            y_px=330,
            scale=1.0,
            style="vermilion_pill",
        ),
        progress_bar_enabled=True,
    )
    manifest = ClipManifest(
        clip_id="clp_wave2",
        job_id="job_wave2",
        hook_title="बजट 2026",
        on_screen_hook="बजट 2026 का सच",
        shots=[ShotSpec(shot_id="s1", start=0.0, end=4.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[280, 0, 1000, 720])})],
        source_video=VideoDimensions(width=1280, height=720, fps=30.0),
    )
    manifest.captions.template_id = "hormozi_punch"
    manifest.captions.words = words
    manifest.text_layout = tl

    ass_path = tmp_path / "wave2.ass"
    generate_ass_subtitles(manifest, ass_path)
    ass_text = ass_path.read_text(encoding="utf-8")

    # Persistent HookBar + 6px ProgressBar present, zero literal color emoji glyphs inside .ass
    assert "HookBar" in ass_text
    assert "ProgressBar" in ass_text
    assert r"\fsp0" in ass_text
    assert r"\pos(540,330)" in ass_text
    assert not _COLOR_EMOJI_RE.search(ass_text), "Color emojis must NEVER appear inside .ass text!"


def test_noto_emoji_png_overlay_render_and_fast_bake(tmp_path: Path) -> None:
    emojis_dir = Path("d:/Desktop/clipu/assets/emojis")
    assert (emojis_dir / "fire.png").exists(), "Run scripts/download_emojis.py before tests"

    words = [
        CaptionWord(id="w1", word="This", start=0.1, end=0.4),
        CaptionWord(id="w2", word="fire", start=0.45, end=1.0),
        CaptionWord(id="w3", word="startup", start=1.05, end=1.6),
        CaptionWord(id="w4", word="growth", start=1.65, end=2.4),
    ]
    suggested = suggest_emoji_overlays(words=words, cues=[])
    assert any(em.shortcode == "fire" for em in suggested)

    src_clip = tmp_path / "clip_dir" / "source_clip.mp4"
    _make_synthetic_video(src_clip, duration_sec=3.0)
    rendered_mp4 = tmp_path / "clip_dir" / "rendered.mp4"

    manifest = ClipManifest(
        clip_id="clp_em",
        job_id="job_em",
        hook_title="Fire Growth",
        on_screen_hook="Watch this growth",
        shots=[ShotSpec(shot_id="s1", start=0.0, end=3.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[440, 0, 845, 720])})],
        source_video=VideoDimensions(width=1280, height=720, fps=30.0),
    )
    manifest.captions.template_id = "hormozi_punch"
    manifest.captions.words = words
    manifest.text_layout = TextLayoutConfig(
        foreground_cues=[
            TextLayoutForegroundCue(
                id="fg_001",
                segment_index=0,
                template_id="hormozi_punch",
                start_sec=0.1,
                end_sec=2.5,
                lines=["THIS FIRE GROWTH"],
                words=[
                    TextLayoutWord(text="This", start_sec=0.1, end_sec=0.4, emphasis=False),
                    TextLayoutWord(text="fire", start_sec=0.45, end_sec=1.0, emphasis=True),
                    TextLayoutWord(text="startup", start_sec=1.05, end_sec=1.6, emphasis=False),
                    TextLayoutWord(text="growth", start_sec=1.65, end_sec=2.4, emphasis=True),
                ],
                x_px=540,
                y_px=1145,
                ai_x_px=540,
                ai_y_px=1145,
            )
        ],
        hook_bar=HookBarLayout(
            enabled=True,
            kicker="GROWTH",
            title="Fire Growth",
            x_px=540,
            y_px=330,
            scale=1.0,
            style="shamani_dark",
        ),
        progress_bar_enabled=True,
        emoji_overlays=[
            EmojiOverlaySpec(
                id="em_01",
                shortcode="fire",
                start_sec=0.4,
                end_sec=2.0,
                x_px=800,
                y_px=520,
                size_px=96,
            )
        ],
    )

    out_path = render_clip_from_manifest(
        manifest=manifest,
        source_clip_path=src_clip,
        output_mp4_path=rendered_mp4,
        generate_thumbnails=False,
        watermark=False,
    )
    assert out_path.exists()
    info = probe_media(out_path)
    assert info.width == 1080 and info.height == 1920
    assert info.has_audio is True
    assert info.duration > 1.0
    assert (tmp_path / "clip_dir" / "clean_reframed.mp4").exists()

    # Now mutate emoji overlay & hook bar position and verify fast deferred bake works
    manifest.text_layout.emoji_overlays[0].x_px = 300
    manifest.text_layout.hook_bar.style = "minimal_paper"
    baked_path, used_fast, _ = bake_clip_from_clean_plate(manifest, tmp_path / "clip_dir")
    assert used_fast is True
    assert baked_path.exists()
    baked_info = probe_media(baked_path)
    assert baked_info.width == 1080 and baked_info.height == 1920


def test_pure_python_nle_timelines_fraction_and_xml(tmp_path: Path) -> None:
    ntsc = fps_to_fraction(29.97)
    assert ntsc == Fraction(30000, 1001)
    assert seconds_to_frame_count(10.01, ntsc) == 300

    pal_or_30 = fps_to_fraction(30.0)
    assert pal_or_30 == Fraction(30, 1)
    assert seconds_to_frame_count(10.0, pal_or_30) == 300

    manifest = ClipManifest(
        clip_id="clp_nle",
        job_id="job_nle",
        hook_title="NLE Export Test",
        shots=[ShotSpec(shot_id="s1", start=0.0, end=10.01, layout="TRACK", panes={"main": PaneSpec(crop_box=[280, 0, 1000, 720])})],
        source_video=VideoDimensions(width=1280, height=720, fps=29.97),
    )
    manifest.output_video.fps = 29.97
    manifest.captions.words = [
        CaptionWord(id="w1", word="Hello", start=0.2, end=0.8),
        CaptionWord(id="w2", word="Timeline", start=0.9, end=1.5),
    ]

    otio_p, premiere_p, fcpxml_p = write_nle_timeline_files(
        clip_dir=tmp_path,
        slug="test_clip",
        manifest=manifest,
        duration_sec=10.01,
        fps=29.97,
        clean_mp4_name="test_clip_clean.mp4",
        luma_matte_mp4_name="test_clip_luma_matte.mp4",
    )
    otio = json.loads(otio_p.read_text(encoding="utf-8"))
    assert otio["OTIO_SCHEMA"] == "Timeline.1"
    assert len(otio["tracks"]["children"]) >= 3

    xmeml_root = ET.fromstring(premiere_p.read_text(encoding="utf-8"))
    assert xmeml_root.tag == "xmeml"
    assert xmeml_root.findtext(".//rate/ntsc") == "TRUE"
    assert xmeml_root.findtext(".//rate/timebase") == "30"

    fcpxml_root = ET.fromstring(fcpxml_p.read_text(encoding="utf-8"))
    assert fcpxml_root.tag == "fcpxml"
    fmt = fcpxml_root.find(".//resources/format")
    assert fmt is not None
    assert fmt.attrib["frameDuration"] == "1001/30000s"


def test_custom_fonts_pro_gate_magic_bytes_zip_notes_and_micro_pack(
    tmp_path: Path, monkeypatch, auth_headers_factory
) -> None:
    import asyncio

    monkeypatch.setenv("STORAGE_BACKEND", "local")
    storage_root = tmp_path / "storage"
    monkeypatch.setenv("STORAGE_DIR", str(storage_root))
    db_file = tmp_path / "wave2_test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file.as_posix()}")
    get_settings.cache_clear()
    asyncio.run(reset_db_globals())
    storage_backend = LocalStorageBackend(get_settings())
    set_storage_backend_override(storage_backend)

    try:
        headers_user_a = auth_headers_factory(
            user_id=DEV_USER_ID, email="pro-user@clipu.test"
        )
        other_user_id = f"usr_{uuid.uuid4().hex[:10]}"

        async def _seed_db() -> str:
            await init_db()
            factory = get_session_factory()
            async with factory() as s:
                u = await s.get(UserRecord, DEV_USER_ID)
                if u is None:
                    u = UserRecord(
                        id=DEV_USER_ID,
                        email="pro-user@clipu.test",
                        plan_tier="free",
                        credit_balance=20,
                    )
                    s.add(u)
                else:
                    u.plan_tier = "free"
                    u.credit_balance = 20

                other = await s.get(UserRecord, other_user_id)
                if other is None:
                    s.add(
                        UserRecord(
                            id=other_user_id,
                            email="other-tenant@clipu.test",
                            plan_tier="pro",
                            credit_balance=50,
                        )
                    )

                job_id = f"job_{uuid.uuid4().hex[:8]}"
                clip_id = "clp_w2"
                job_dir = storage_root / "jobs" / job_id
                clip_dir = job_dir / "clips" / clip_id
                clip_dir.mkdir(parents=True, exist_ok=True)
                rendered_local = clip_dir / "rendered.mp4"
                _make_synthetic_video(rendered_local, duration_sec=2.0)
                manifest_obj = ClipManifest(
                    clip_id=clip_id,
                    job_id=job_id,
                    hook_title="Wave 2 Kit",
                    shots=[ShotSpec(shot_id="s1", start=0.0, end=2.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[280, 0, 1000, 720])})],
                    source_video=VideoDimensions(width=1280, height=720, fps=30.0),
                )
                manifest_path = clip_dir / "manifest.json"
                manifest_obj.save(manifest_path)
                video_obj_key = storage_backend.upload_clip_file(
                    DEV_USER_ID, job_id, clip_id, "rendered.mp4", rendered_local, "video/mp4"
                )

                s.add(
                    JobRecord(
                        id=job_id,
                        user_id=DEV_USER_ID,
                        status="completed",
                        stage="completed",
                        progress=100,
                        source_type="upload",
                        source_value="test.mp4",
                        episode_pack_json=json.dumps(
                            {
                                "youtube_chapters": [{"timestamp": "00:00", "title": "Opening"}],
                                "show_notes": "Episode summary notes.",
                                "key_takeaways": ["Insight one"],
                                "linkedin_post": "LinkedIn copy here.",
                                "x_thread": ["1/ First post"],
                            }
                        ),
                    )
                )
                s.add(
                    ClipRecord(
                        job_id=job_id,
                        clip_id=clip_id,
                        virality_score=90,
                        hook_title="Wave 2 Kit",
                        social_caption="Caption",
                        virality_reason="Great hook",
                        duration_sec=2.0,
                        manifest_path=str(manifest_path),
                        source_clip_path=str(rendered_local),
                        rendered_path=str(rendered_local),
                        video_object_key=video_obj_key,
                    )
                )
                await s.commit()
                return job_id

        job_id = asyncio.run(_seed_db())

        with TestClient(app) as client:
            # 1. Billing plans include ₹99 Micro-Pack
            plans_res = client.get("/api/billing/plans")
            assert plans_res.status_code == 200
            packs = {p["code"]: p for p in plans_res.json()}
            assert "micro_99" in packs
            assert packs["micro_99"]["credits"] == 15
            assert packs["micro_99"]["tier_name"] == "starter"
            assert packs["micro_99"]["display_price_inr"] == "₹99"
            assert packs["micro_99"]["amount_minor"] == 149

            # 2. Bundle ZIP includes episode_notes.txt via ZIP_STORED
            bundle_res = client.get(f"/api/clips/clp_w2/bundle?job_id={job_id}", headers=headers_user_a)
            assert bundle_res.status_code == 200
            tmp_zip = tmp_path / "out_kit.zip"
            tmp_zip.write_bytes(bundle_res.content)
            with zipfile.ZipFile(tmp_zip, "r") as zf:
                names = zf.namelist()
                assert "episode_notes.txt" in names
                assert "Episode summary notes." in zf.read("episode_notes.txt").decode("utf-8")
                for info in zf.infolist():
                    assert info.compress_type == zipfile.ZIP_STORED

            # 3. Free user blocked from uploading custom font (403 FONT_REQUIRES_PRO)
            valid_ttf = _build_minimal_sfnt_ttf("WaveTwoSans")
            res_free = client.post(
                "/api/fonts",
                headers=headers_user_a,
                files={"file": ("WaveTwo.ttf", valid_ttf, "font/ttf")},
            )
            assert res_free.status_code == 403

            # Promote DEV_USER_ID to Pro
            async def _make_pro():
                factory = get_session_factory()
                async with factory() as s:
                    u = await s.get(UserRecord, DEV_USER_ID)
                    u.plan_tier = "pro"
                    await s.commit()

            asyncio.run(_make_pro())

            # 4. Bad magic bytes rejected (400) & >5MB rejected (413)
            res_bad_magic = client.post(
                "/api/fonts",
                headers=headers_user_a,
                files={"file": ("Fake.ttf", b"NOTAFONT12345678", "font/ttf")},
            )
            assert res_bad_magic.status_code == 400

            res_too_big = client.post(
                "/api/fonts",
                headers=headers_user_a,
                files={"file": ("Huge.ttf", valid_ttf + b"A" * (5 * 1024 * 1024 + 64), "font/ttf")},
            )
            assert res_too_big.status_code == 413

            # 5. Valid Pro SFNT TTF upload succeeds, stored at fonts/{user_id}/{font_id}.ttf, tenant isolated
            res_ok = client.post(
                "/api/fonts",
                headers=headers_user_a,
                files={"file": ("../../WaveTwo!@#.ttf", valid_ttf, "font/ttf")},
            )
            assert res_ok.status_code == 201, res_ok.text
            font_meta = res_ok.json()
            assert font_meta["font_name"] == "WaveTwoSans"
            assert font_meta["ext"] == "ttf"
            expected_file = storage_root / "fonts" / DEV_USER_ID / f"{font_meta['id']}.ttf"
            assert expected_file.exists()

            # Owner can download
            dl_owner = client.get(font_meta["file_url"], headers=headers_user_a)
            assert dl_owner.status_code == 200
            assert dl_owner.content[:4] == b"\x00\x01\x00\x00"

            # 5b. Pro user unlocks NLE Kit (async 202 -> poll status until ready) and bundle includes .otio, _premiere.xml, .fcpxml
            import time as _time

            nle_res = client.post(
                f"/api/clips/clp_w2/nle-kit?job_id={job_id}",
                headers=headers_user_a,
            )
            assert nle_res.status_code in (200, 202), nle_res.text
            nle_json = nle_res.json()
            if nle_res.status_code == 202:
                deadline = _time.monotonic() + 60.0
                while _time.monotonic() < deadline:
                    st = client.get(
                        f"/api/clips/clp_w2/nle-kit/status?job_id={job_id}",
                        headers=headers_user_a,
                    )
                    assert st.status_code == 200, st.text
                    nle_json = st.json()
                    if nle_json.get("status") in ("ready", "failed"):
                        break
                    _time.sleep(0.05)
            assert nle_json.get("status") == "ready", nle_json
            assert nle_json["nle_unlocked"] is True
            assert any(f.endswith(".otio") for f in nle_json["files"])
            assert any(f.endswith("_premiere.xml") for f in nle_json["files"])
            assert any(f.endswith(".fcpxml") for f in nle_json["files"])

            nle_bundle_res = client.get(
                f"/api/clips/clp_w2/bundle?job_id={job_id}&include_nle=true",
                headers=headers_user_a,
            )
            assert nle_bundle_res.status_code == 200
            nle_zip_path = tmp_path / "out_nle_kit.zip"
            nle_zip_path.write_bytes(nle_bundle_res.content)
            with zipfile.ZipFile(nle_zip_path, "r") as zf:
                nle_names = zf.namelist()
                assert any(n.endswith(".otio") for n in nle_names)
                assert any(n.endswith("_premiere.xml") for n in nle_names)
                assert any(n.endswith(".fcpxml") for n in nle_names)
                assert any(n.endswith("_captions.srt") for n in nle_names)

            # Different tenant gets 404
            headers_user_b = auth_headers_factory(
                user_id=other_user_id, email="other-tenant@clipu.test"
            )
            dl_other = client.get(font_meta["file_url"], headers=headers_user_b)
            assert dl_other.status_code == 404
    finally:
        set_storage_backend_override(None)
        asyncio.run(reset_db_globals())
        get_settings.cache_clear()
