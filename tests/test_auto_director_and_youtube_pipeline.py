"""Tests for Clipu Two-Layer AI Auto Director, tier gating, multi-template libass, & YouTube URL parameter propagation."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.database import ClipRecord, JobRecord, get_session_factory, init_db, reset_db_globals
from backend.main import create_app
from backend.models.base import DEV_USER_ID
from backend.models.saas import UserRecord
from worker.captions import generate_ass_subtitles
from worker.director import apply_director_plan_to_manifest, plan_clip_templates
from worker.ingest import probe_media
from worker.manifest import (
    CaptionWord,
    CaptionsConfig,
    ClipManifest,
    DirectorDepthBeat,
    DirectorForegroundSegment,
    PaneSpec,
    ShotSpec,
    TemplateDirectorPlan,
    VideoDimensions,
)
from worker.renderer import render_clip_from_manifest
from worker.templates import get_allowed_template_pool, list_templates, normalize_template_selection


async def _set_user_tier_and_credits(user_id: str, plan_tier: str, credits: int) -> None:
    factory = get_session_factory()
    async with factory() as session:
        user = await session.get(UserRecord, user_id)
        assert user is not None
        user.plan_tier = plan_tier
        user.credit_balance = credits
        await session.commit()


def _synth_4s_portrait_mp4(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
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
            "color=c=#1E242B:s=1280x720:r=12:d=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=340:sample_rate=48000:duration=4",
            "-filter_complex",
            "[0:v]drawbox=x=540:y=120:w=200:h=520:color=#E54826@1.0:t=fill[vout]",
            "-map",
            "[vout]",
            "-map",
            "1:a",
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
            str(path),
        ],
        check=True,
        timeout=60,
    )
    return path


def test_1_normalization_templates_metadata_and_sqlite_migration(tmp_path: Path, monkeypatch) -> None:
    # Check all 10 templates include director_role
    tpls = list_templates()
    assert len(tpls) == 10
    assert all(bool(t.director_role.strip()) for t in tpls)

    # Normalization rules
    assert normalize_template_selection(template_id="auto") == ("auto", "auto", [])
    assert normalize_template_selection(template_id="shamani_serif") == ("single", "shamani_serif", [])
    assert normalize_template_selection(
        template_mode="auto_preferred",
        preferred_template_ids=["ali_clean"],
    ) == ("single", "ali_clean", [])
    assert normalize_template_selection(
        template_mode="auto_preferred",
        preferred_template_ids=["ali_clean", "shamani_serif", "ali_clean"],
    ) == ("auto_preferred", "ali_clean", ["ali_clean", "shamani_serif"])

    for bad_kw in [
        {"template_mode": "auto_preferred", "preferred_template_ids": []},
        {
            "template_mode": "auto_preferred",
            "preferred_template_ids": ["ali_clean", "hormozi_punch", "devin_glow", "beast_pop", "shamani_serif"],
        },
        {"template_mode": "auto_preferred", "preferred_template_ids": ["ali_clean", "unknown_style"]},
    ]:
        with pytest.raises(ValueError):
            normalize_template_selection(**bad_kw)  # type: ignore[arg-type]

    # Legacy SQLite DB migration adds template_mode / preferred_template_ids_json / template_plan_json cleanly
    db_file = tmp_path / "legacy_director.db"
    conn = sqlite3.connect(db_file)
    conn.execute(
        "CREATE TABLE users (id VARCHAR(64) PRIMARY KEY, email VARCHAR(255) UNIQUE NOT NULL, "
        "full_name VARCHAR(255), plan_tier VARCHAR(24) NOT NULL DEFAULT 'free', "
        "credit_balance INTEGER NOT NULL DEFAULT 0, created_at DATETIME, updated_at DATETIME)"
    )
    conn.execute(
        "CREATE TABLE jobs (id VARCHAR(64) PRIMARY KEY, source_type VARCHAR(16) NOT NULL, "
        "source_value TEXT NOT NULL, original_filename VARCHAR(255), status VARCHAR(24) NOT NULL, "
        "stage VARCHAR(32) NOT NULL, progress INTEGER NOT NULL, message TEXT NOT NULL, error TEXT, "
        "target_clips INTEGER NOT NULL, created_at DATETIME, updated_at DATETIME)"
    )
    conn.execute(
        "CREATE TABLE clips (id INTEGER PRIMARY KEY AUTOINCREMENT, job_id VARCHAR(64), clip_id VARCHAR(32) NOT NULL, "
        "virality_score INTEGER NOT NULL, virality_reason TEXT NOT NULL, hook_title VARCHAR(255) NOT NULL, "
        "social_caption TEXT NOT NULL, manifest_path TEXT NOT NULL, source_clip_path TEXT NOT NULL, "
        "rendered_path TEXT NOT NULL, render_version INTEGER NOT NULL, created_at DATETIME)"
    )
    conn.commit()
    conn.close()

    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file.as_posix()}")
    get_settings.cache_clear()
    asyncio.run(reset_db_globals())
    asyncio.run(init_db())

    conn = sqlite3.connect(db_file)
    job_cols = {r[1] for r in conn.execute("PRAGMA table_info(jobs)").fetchall()}
    clip_cols = {r[1] for r in conn.execute("PRAGMA table_info(clips)").fetchall()}
    conn.close()
    assert {"template_mode", "preferred_template_ids_json"}.issubset(job_cols)
    assert {"template_mode", "preferred_template_ids_json", "template_plan_json", "depth_applied", "depth_fallback_reason"}.issubset(clip_cols)
    asyncio.run(reset_db_globals())


def test_2_two_layer_director_planner_and_split_layout_guard(monkeypatch) -> None:
    words = [
        CaptionWord(id="w1", word="आठ", start=0.3, end=0.8, emphasis=True),
        CaptionWord(id="w2", word="महीने", start=0.9, end=1.5, emphasis=False),
        CaptionWord(id="w3", word="पहले", start=1.6, end=2.2, emphasis=False),
        CaptionWord(id="w4", word="शुरुआत", start=2.3, end=3.1, emphasis=False),
        CaptionWord(id="w5", word="हुई।", start=3.2, end=3.8, emphasis=False),
        CaptionWord(id="w6", word="फिर", start=4.0, end=4.6, emphasis=False),
        CaptionWord(id="w7", word="असली", start=4.7, end=5.4, emphasis=True),
        CaptionWord(id="w8", word="सच्चाई", start=5.5, end=6.3, emphasis=True),
        CaptionWord(id="w9", word="सामने", start=6.4, end=7.0, emphasis=False),
        CaptionWord(id="w10", word="आई।", start=7.1, end=7.8, emphasis=False),
    ]

    # Mock OpenRouter returning an out-of-subset template and overlapping beat -> planner repairs strictly
    def _handler(request: httpx.Request) -> httpx.Response:
        payload = {
            "schema_version": "1.0",
            "mode": "auto_preferred",
            "detected_category": "hindi_podcast",
            "detected_tone": "storytelling_to_punchline",
            "reasoning_summary": "Pill baseline switching to bold red serif reveal.",
            "body_template_id": "desi_podcast_pill",
            "foreground_segments": [
                {"start_sec": 0.0, "end_sec": 3.9, "template_id": "desi_podcast_pill", "role": "setup", "reason": "Clear Devanagari pill"},
                {"start_sec": 3.9, "end_sec": 8.0, "template_id": "hormozi_punch", "role": "bogus_disallowed", "reason": "Not in allowed subset"},
            ],
            "depth_beats": [
                {"text": "आठ महीने", "start_sec": 0.4, "end_sec": 3.0, "template_id": "eclipse_depth", "emphasis": "hook"}
            ],
        }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(payload)}}],
                "usage": {"cost": 0.00012},
            },
        )

    transport = httpx.MockTransport(_handler)
    costs: list[float] = []
    # A) Auto-preferred strictly constrained to 2 free styles -> zero disallowed templates, zero depth beats
    plan_pref = asyncio.run(
        plan_clip_templates(
            transcript_words=words,
            clip_metadata={"language": "hi", "caption_script": "original", "arc_type": "story", "duration_sec": 8.0},
            shot_cuts=[3.9],
            has_headroom_portrait=True,
            layout_type="TRACK",
            allowed_template_ids=["desi_podcast_pill", "shamani_serif"],
            mode="auto_preferred",
            settings=Settings(openrouter_api_key="test-key"),
            llm_transport=transport,
            cost_accumulator=costs,
        )
    )
    assert len(costs) == 1
    assert all(seg.template_id in ("desi_podcast_pill", "shamani_serif") for seg in plan_pref.foreground_segments)
    assert plan_pref.foreground_segments[0].start_sec == 0.0
    assert abs(plan_pref.foreground_segments[-1].end_sec - 8.0) < 0.05
    assert plan_pref.depth_beats == []

    # B) Paid auto pool on SPLIT layout -> depth_beats MUST remain empty
    plan_split = asyncio.run(
        plan_clip_templates(
            transcript_words=words,
            clip_metadata={"language": "hi", "caption_script": "original", "arc_type": "story", "duration_sec": 8.0},
            shot_cuts=[3.9],
            has_headroom_portrait=True,
            layout_type="SPLIT",
            allowed_template_ids=get_allowed_template_pool(template_mode="auto", plan_tier="creator"),
            mode="auto",
            settings=Settings(openrouter_api_key="test-key"),
            llm_transport=transport,
        )
    )
    assert plan_split.depth_beats == []

    # C) Paid auto pool on Portrait TRACK layout -> depth_beats populated
    plan_depth = asyncio.run(
        plan_clip_templates(
            transcript_words=words,
            clip_metadata={"language": "hi", "caption_script": "original", "arc_type": "story", "duration_sec": 8.0},
            shot_cuts=[3.9],
            has_headroom_portrait=True,
            layout_type="TRACK",
            allowed_template_ids=get_allowed_template_pool(template_mode="auto", plan_tier="creator"),
            mode="auto",
            settings=Settings(openrouter_api_key="test-key"),
            llm_transport=transport,
        )
    )
    assert len(plan_depth.depth_beats) == 1
    assert plan_depth.depth_beats[0].template_id == "eclipse_depth"


def test_3_multi_template_devanagari_ass_compiles_and_renders_ffmpeg(tmp_path: Path) -> None:
    src = _synth_4s_portrait_mp4(tmp_path / "devanagari_src.mp4")
    clip_dir = tmp_path / "clips" / "c1"
    clip_dir.mkdir(parents=True)
    src_copy = clip_dir / "source_clip.mp4"
    src_copy.write_bytes(src.read_bytes())

    words = [
        CaptionWord(id="w1", word="आज", start=0.2, end=0.7, emphasis=True),
        CaptionWord(id="w2", word="किताबें", start=0.8, end=1.4, emphasis=False),
        CaptionWord(id="w3", word="पढ़ें।", start=1.5, end=2.0, emphasis=False),
        CaptionWord(id="w4", word="असली", start=2.2, end=2.9, emphasis=True),
        CaptionWord(id="w5", word="राज", start=3.0, end=3.7, emphasis=True),
    ]
    plan = TemplateDirectorPlan(
        schema_version="1.0",
        mode="auto_preferred",
        detected_category="hi_story",
        detected_tone="setup_to_punchline",
        reasoning_summary="Pill captions then red serif hit.",
        body_template_id="desi_podcast_pill",
        foreground_segments=[
            DirectorForegroundSegment(start_sec=0.0, end_sec=2.1, template_id="desi_podcast_pill", role="body"),
            DirectorForegroundSegment(start_sec=2.1, end_sec=4.0, template_id="shamani_serif", role="climax"),
        ],
        depth_beats=[],
    )
    manifest = ClipManifest(
        clip_id="c1",
        job_id="job_multi",
        language="hi",
        has_headroom_portrait=True,
        source_video=VideoDimensions(width=1280, height=720, fps=12.0),
        output_video=VideoDimensions(width=1080, height=1920, fps=12.0),
        shots=[
            ShotSpec(
                shot_id="s1",
                start=0.0,
                end=4.0,
                layout="TRACK",
                panes={"main": PaneSpec(crop_box=[280, 0, 685, 720])},
            )
        ],
        captions=CaptionsConfig(
            preset="hormozi_yellow",
            template_id="desi_podcast_pill",
            template_mode="auto_preferred",
            preferred_template_ids=["desi_podcast_pill", "shamani_serif"],
            template_plan=plan,
            words=words,
        ),
    )
    ass_path = generate_ass_subtitles(manifest, clip_dir / "clip.ass", watermark=False)
    ass_text = ass_path.read_text(encoding="utf-8")
    assert "Style: Karaoke_desi_podcast_pill_std" in ass_text
    assert "Style: PillBox_desi_podcast_pill_std" in ass_text
    assert "Style: Karaoke_shamani_serif_std" in ass_text
    assert r"\fsp0" in ass_text
    # No ASS override tags mid-word inside Devanagari tokens
    assert "किताबें" in ass_text

    out_mp4 = clip_dir / "rendered.mp4"
    render_clip_from_manifest(
        manifest=manifest,
        source_clip_path=src_copy,
        output_mp4_path=out_mp4,
        settings=Settings(),
        generate_thumbnails=True,
        watermark=False,
    )
    assert out_mp4.exists()
    out_probe = probe_media(out_mp4)
    assert out_probe.width == 1080
    assert out_probe.height == 1920
    assert out_probe.has_audio is True
    sr_proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate", "-of", "default=nk=1:nw=1", str(out_mp4)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert sr_proc.stdout.strip() == "48000"
    assert (clip_dir / "thumbnail_clean.jpg").exists()


def test_4_api_tier_gating_and_youtube_url_propagation(
    tmp_path: Path, monkeypatch, auth_headers_factory
) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'dir_api.db').as_posix()}")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    get_settings.cache_clear()
    asyncio.run(reset_db_globals())
    headers = auth_headers_factory()

    async def _fake_inspect(url: str, settings=None):
        return {"duration_sec": 300.0, "title": "Mock YT Podcast Ep 1", "channel": "MockPod"}

    monkeypatch.setattr("backend.routes.inspect_youtube_url", _fake_inspect)

    # Prevent background runner from running real yt-dlp in this API contract test
    enqueued_jobs: list[str] = []

    class _NoopRunner:
        async def start(self):
            return None

        async def stop(self):
            return None

        async def enqueue(self, jid: str):
            enqueued_jobs.append(jid)

    monkeypatch.setattr("backend.routes.get_job_runner", lambda: _NoopRunner())

    app = create_app()
    with TestClient(app) as client:
        # Check GET /api/templates includes director_role
        tpl_res = client.get("/api/templates")
        assert tpl_res.status_code == 200
        assert len(tpl_res.json()) == 10
        assert all(bool(item.get("director_role")) for item in tpl_res.json())

        client.get("/api/auth/me", headers=headers)
        asyncio.run(_set_user_tier_and_credits(DEV_USER_ID, "free", 50))

        # 1. Free + Auto Director is ALLOWED at 1.0x credits!
        est_free_auto = client.post(
            "/api/jobs/estimate",
            json={
                "youtube_url": "https://youtu.be/dQw4w9WgXcQ",
                "template_id": "auto",
                "template_mode": "auto",
            },
            headers=headers,
        )
        assert est_free_auto.status_code == 200
        assert est_free_auto.json()["tier_eligible"] is True
        assert est_free_auto.json()["estimated_credits"] == 5

        job_free_auto = client.post(
            "/api/jobs/url",
            json={
                "youtube_url": "https://youtu.be/dQw4w9WgXcQ",
                "template_id": "auto",
            },
            headers=headers,
        )
        assert job_free_auto.status_code == 200
        assert job_free_auto.json()["template_mode"] == "auto"
        assert job_free_auto.json()["template_id"] == "auto"

        # 2. Free + auto_preferred containing paid depth template -> 403 DEPTH_REQUIRES_PAID
        bad_pref = client.post(
            "/api/jobs/url",
            json={
                "youtube_url": "https://youtu.be/dQw4w9WgXcQ",
                "template_mode": "auto_preferred",
                "preferred_template_ids": ["ali_clean", "eclipse_depth"],
            },
            headers=headers,
        )
        assert bad_pref.status_code == 403
        assert bad_pref.json()["detail"]["code"] == "DEPTH_REQUIRES_PAID"

        # 3. Invalid preferred_template_ids (>4 or unknown) -> HTTP 422
        too_many = client.post(
            "/api/jobs/url",
            json={
                "youtube_url": "https://youtu.be/dQw4w9WgXcQ",
                "template_mode": "auto_preferred",
                "preferred_template_ids": ["ali_clean", "hormozi_punch", "devin_glow", "beast_pop", "shamani_serif"],
            },
            headers=headers,
        )
        assert too_many.status_code == 422

        # 4. Paid Creator + auto_preferred with depth template -> ALLOWED & persisted
        asyncio.run(_set_user_tier_and_credits(DEV_USER_ID, "creator", 100))
        paid_pref = client.post(
            "/api/jobs/url",
            json={
                "youtube_url": "https://youtu.be/dQw4w9WgXcQ",
                "template_mode": "auto_preferred",
                "preferred_template_ids": ["desi_podcast_pill", "eclipse_depth", "shamani_serif"],
            },
            headers=headers,
        )
        assert paid_pref.status_code == 200
        data = paid_pref.json()
        assert data["template_mode"] == "auto_preferred"
        assert data["preferred_template_ids"] == ["desi_podcast_pill", "eclipse_depth", "shamani_serif"]
        assert len(enqueued_jobs) == 2

    asyncio.run(reset_db_globals())
