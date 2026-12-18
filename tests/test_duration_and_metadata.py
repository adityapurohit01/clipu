"""Verification tests for strict 180s cap, scraped hashtags/captions, and 3.5s hook banner .ass."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.config import HARD_MAX_CLIP_DURATION_SEC, SAFE_RENDER_CEILING_SEC, Settings, get_settings
from backend.database import reset_db_globals
from backend.main import app
from worker.captions import generate_ass_subtitles
from worker.highlights import (
    apply_pre_roll_and_reaction_tail,
    build_platform_metadata,
    clamp_segments_to_duration_ceiling,
    curate_highlights,
)
from worker.ingest import (
    LocalFileAdapter,
    clean_source_tags,
    extract_description_hashtags,
    extract_source_metadata_from_info,
    probe_media,
)
from worker.manifest import (
    CaptionWord,
    CaptionsConfig,
    ClipManifest,
    EDLSegment,
    PaneSpec,
    ShotSpec,
    VideoDimensions,
)
from worker.renderer import render_clip_from_manifest
from worker.shots import snap_boundaries_to_cuts
from worker.transcribe import TranscriptResult, TranscriptWord


def _make_mp4(path: Path, dur: float = 5.0) -> Path:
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
            f"testsrc2=size=1280x720:rate=30:duration={dur}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration={dur}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
        timeout=60,
    )
    return path


def test_strict_180s_cap_clamps_segments_reaction_tail_and_scene_snap(tmp_path):
    # Single- and multi-segment candidate > 179.5s trimmed backward to last completed sentence
    words = [
        TranscriptWord("Setup", 0.0, 0.5),
        TranscriptWord("done.", 174.0, 174.6),
        TranscriptWord("Extra", 176.0, 177.0),
        TranscriptWord("trailing", 177.2, 182.0),
    ]
    trimmed_single = clamp_segments_to_duration_ceiling(
        [EDLSegment(source_start=0.0, source_end=182.0, role="body")],
        words=words,
        max_duration_sec=HARD_MAX_CLIP_DURATION_SEC,
    )
    assert trimmed_single is not None
    assert sum(s.source_end - s.source_start for s in trimmed_single) == pytest.approx(174.6, abs=0.01)

    # Multi-segment cumulative > 179.5s trimmed backward
    trimmed_multi = clamp_segments_to_duration_ceiling(
        [
            EDLSegment(source_start=200.0, source_end=204.0, role="reordered_hook"),
            EDLSegment(source_start=0.0, source_end=178.0, role="body"),
        ],
        words=words,
        max_duration_sec=HARD_MAX_CLIP_DURATION_SEC,
    )
    assert trimmed_multi is not None
    assert sum(s.source_end - s.source_start for s in trimmed_multi) <= SAFE_RENDER_CEILING_SEC

    # Dropped cleanly when no completed sentence boundary fits inside ceiling
    unpunctuated = [TranscriptWord("runon", float(i), float(i) + 0.5) for i in range(185)]
    assert (
        clamp_segments_to_duration_ceiling(
            [EDLSegment(source_start=0.0, source_end=184.0, role="body")],
            words=unpunctuated,
            max_duration_sec=HARD_MAX_CLIP_DURATION_SEC,
        )
        is None
    )

    # Reaction tail NEVER pushes 178.5s clip past 179.5s
    energy_100ms = [0.01] * 1785 + [0.95] * 60
    s_t, e_t, _, _ = apply_pre_roll_and_reaction_tail(
        start_sec=0.2,
        end_sec=178.7,
        words=[TranscriptWord("end.", 178.0, 178.7)],
        energy_100ms=energy_100ms,
        ambient_silence_floor=0.05,
        total_duration=220.0,
        max_clip_duration=SAFE_RENDER_CEILING_SEC,
    )
    assert (e_t - s_t) <= SAFE_RENDER_CEILING_SEC

    # Shot-cut snapping NEVER pushes 178.5s clip past 179.5s even with a +2.0s shot cut
    snapped_s, snapped_e, _, _ = snap_boundaries_to_cuts(
        cuts=[4.5, 185.5],  # 185.5 - 5.0 = 180.5s > 179.5s
        rel_start=5.0,
        rel_end=183.5,  # 178.5s duration
        buffer_duration=190.0,
        words_in_buffer=[TranscriptWord("Hi", 5.2, 5.6), TranscriptWord("bye.", 182.8, 183.4)],
        max_clip_duration=SAFE_RENDER_CEILING_SEC,
    )
    assert (snapped_e - snapped_s) <= SAFE_RENDER_CEILING_SEC

    # Renderer rejects manifest > 179.5s and passes ffprobe <= 180.0s on valid clip
    bad_manifest = ClipManifest(
        clip_id="clp_over",
        job_id="job_over",
        source_video=VideoDimensions(width=1280, height=720, fps=30.0),
        shots=[
            ShotSpec(shot_id="s1", start=0.0, end=179.8, layout="TRACK", panes={"main": PaneSpec(crop_box=[0, 0, 720, 720])})
        ],
    )
    src = _make_mp4(tmp_path / "short.mp4", dur=4.0)
    with pytest.raises(ValueError):
        render_clip_from_manifest(bad_manifest, src, tmp_path / "bad.mp4", settings=Settings(STORAGE_DIR=tmp_path))

    ok_manifest = ClipManifest(
        clip_id="clp_ok",
        job_id="job_ok",
        source_video=VideoDimensions(width=1280, height=720, fps=30.0),
        shots=[
            ShotSpec(shot_id="s1", start=0.0, end=4.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[0, 0, 720, 720])})
        ],
        captions=CaptionsConfig(enabled=True, words=[CaptionWord(id="w1", word="Test", start=0.2, end=1.0)]),
    )
    out_mp4 = render_clip_from_manifest(
        ok_manifest,
        src,
        tmp_path / "ok.mp4",
        settings=Settings(STORAGE_DIR=tmp_path),
        generate_thumbnails=False,
    )
    assert probe_media(out_mp4).duration <= HARD_MAX_CLIP_DURATION_SEC


@pytest.mark.asyncio
async def test_api_rejects_max_duration_over_180_with_422(tmp_path, monkeypatch, auth_headers_factory):
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path.as_posix()}/cap.db")
    headers = auth_headers_factory()

    await reset_db_globals()

    with TestClient(app) as client:
        r_json = client.post(
            "/api/jobs",
            json={"url": "https://youtu.be/dQw4w9WgXcQ", "max_duration_sec": 200},
            headers=headers,
        )
        assert r_json.status_code == 422

        r_form = client.post(
            "/api/jobs",
            data={"url": "https://youtu.be/dQw4w9WgXcQ", "max_duration_sec": "200"},
            headers=headers,
        )
        assert r_form.status_code == 422

    await reset_db_globals()
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_scraped_hashtags_cleaning_rotation_and_local_upload_empty(tmp_path):
    info = {
        "title": "Comedy Night Podcast Ep 42",
        "channel": "Desi Comedy Club",
        "categories": ["Comedy"],
        "description": (
            "Watch full show! #StandUpComedy #कॉमेडी #कहानी #fyp #viral #trending "
            "#Shorts #YouTubeShorts #Reels #InstaReels #subscribe #like4like #2024 "
            "#DesiHumor #StandUpComedy #ThisTagIsWayTooLongExceedingThirtyCharsLimit"
        ),
        "tags": ["AI Comedy", "Hindi Standup", "followme", "trending", "2023", "Podcast India"],
    }
    meta = extract_source_metadata_from_info(info)
    assert meta["source_channel_name"] == "Desi Comedy Club"
    assert meta["source_category"] == "Comedy"
    desc_tags = meta["scraped_description_hashtags"]
    vid_tags = meta["scraped_video_tags"]

    # Unicode Devanagari preserved, Latin lowercased, spam/cross-platform/stale years removed
    assert "#कॉमेडी" in desc_tags
    assert "#कहानी" in desc_tags
    assert "#standupcomedy" in desc_tags
    assert "#desihumor" in desc_tags
    assert desc_tags.count("#standupcomedy") == 1
    for spam in ("#fyp", "#viral", "#trending", "#shorts", "#youtubeshorts", "#reels", "#instareels", "#subscribe", "#like4like", "#2024"):
        assert spam not in desc_tags
    assert "#aicomedy" in vid_tags and "#hindistandup" in vid_tags and "#2023" not in vid_tags

    # LocalFileAdapter leaves scraped_* empty
    local_mp4 = _make_mp4(tmp_path / "local.mp4", dur=2.0)
    adapter = LocalFileAdapter()
    adapter.acquire(str(local_mp4), tmp_path / "dest")
    assert adapter.last_source_metadata["scraped_description_hashtags"] == []
    assert adapter.last_source_metadata["scraped_video_tags"] == []

    # Curate 2 clips and check hashtag rules, platform isolation, rotation, and credit_line
    words = [TranscriptWord(f"word{i}.", i * 0.8, i * 0.8 + 0.6) for i in range(90)]
    tr = TranscriptResult(words=words, segments=[], energy_timeline=[0.1] * 80, peak_seconds=[], duration=72.0)
    llm_payload = {
        "candidates": [
            {
                "source_start": 0.0,
                "source_end": 22.0,
                "is_complete_arc": True,
                "arc_type": "joke",
                "setup_summary": "Setup 1",
                "payoff_summary": "Punchline 1",
                "hook_title": "Funny Airport Story",
                "on_screen_hook": "He actually said this to security!",
                "thumbnail_text": "Security Was Shocked",
                "one_line_caption": "Send this to your travel buddy right now!",
                "yt_shorts_title": "The Funniest Airport Moment Ever",
                "ig_hashtags": ["#shorts", "#youtubeshorts", "#airport", "#comedy"],
                "yt_hashtags": ["#reels", "#instareels", "#airport", "#standup"],
                "yt_shorts_score": 90,
                "ig_reels_score": 92,
                "best_platform": "instagram_reels",
            },
            {
                "source_start": 35.0,
                "source_end": 58.0,
                "is_complete_arc": True,
                "arc_type": "story",
                "setup_summary": "Setup 2",
                "payoff_summary": "Payoff 2",
                "hook_title": "Late Night Flight Chaos",
                "on_screen_hook": "Never book the 2 AM flight",
                "thumbnail_text": "2 AM Flight",
                "one_line_caption": "Tag someone who always misses flights.",
                "yt_shorts_title": "Why 2 AM Flights Are Always Chaotic",
                "ig_hashtags": ["#shorts", "#flight", "#travel"],
                "yt_hashtags": ["#reels", "#travel", "#storytime"],
                "yt_shorts_score": 86,
                "ig_reels_score": 88,
                "best_platform": "both",
            },
        ]
    }

    async def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(llm_payload)}}]})

    s = Settings(STORAGE_DIR=tmp_path, OPENROUTER_API_KEY="test-key")
    cands = await curate_highlights(
        transcript=tr,
        total_duration=72.0,
        target_clips=2,
        settings=s,
        llm_transport=httpx.MockTransport(handler),
        source_channel_name=meta["source_channel_name"],
        source_category=meta["source_category"],
        scraped_description_hashtags=desc_tags,
        scraped_video_tags=vid_tags,
    )
    assert len(cands) == 2
    for c in cands:
        assert 3 <= len(c.ig_hashtags) <= 5
        assert 3 <= len(c.yt_hashtags) <= 5
        assert "#shorts" not in c.ig_hashtags and "#youtubeshorts" not in c.ig_hashtags
        assert "#reels" not in c.yt_hashtags and "#instareels" not in c.yt_hashtags
        assert c.yt_hashtags[0] == "#Shorts"
        assert c.credit_line == "Credit: Desi Comedy Club"
        assert len(c.on_screen_hook) <= 55
        assert len(c.thumbnail_text) <= 24
        assert len(c.one_line_caption) <= 110
        assert len(c.yt_shorts_title) <= 85

    # Consecutive clips rotate tags
    assert cands[0].ig_hashtags != cands[1].ig_hashtags

    # Empty credit_line produces no double blank lines in Copy formatter equivalent
    local_meta = build_platform_metadata(
        item={"one_line_caption": "Wild moment!"},
        arc_type="scene",
        hook_title="Wild Moment",
        source_channel_name="",
    )
    assert local_meta["credit_line"] == ""
    ig_copy = "\n\n".join(
        [p for p in [local_meta["one_line_caption"], local_meta["credit_line"], " ".join(local_meta["ig_hashtags"])] if p]
    )
    assert "\n\n\n" not in ig_copy


def test_hook_banner_ass_safe_coordinates_and_unchanged_karaoke_timings(tmp_path):
    words = [
        CaptionWord(id="w1", word="यह", start=0.20, end=0.55, emphasis=False),
        CaptionWord(id="w2", word="कमाल", start=0.55, end=1.10, emphasis=True),
        CaptionWord(id="w3", word="है", start=1.10, end=1.50, emphasis=False),
    ]

    # TRACK layout -> banner at y=310
    m_track = ClipManifest(
        clip_id="c1",
        job_id="j1",
        on_screen_hook="यह सुनकर आप चौंक जाएंगे!",
        show_hook_banner=True,
        source_video=VideoDimensions(width=1920, height=1080, fps=30.0),
        shots=[ShotSpec(shot_id="s1", start=0.0, end=8.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[0, 0, 600, 1080])})],
        captions=CaptionsConfig(enabled=True, words=words),
    )
    ass_track = generate_ass_subtitles(m_track, tmp_path / "track.ass").read_text(encoding="utf-8")
    assert "Noto Sans Devanagari" in ass_track
    assert "Dialogue: 1,0:00:00.00,0:00:03.50,HookBanner" in ass_track
    assert "\\pos(504,310)\\fad(0,250)" in ass_track
    # Karaoke timing starts cleanly at 0:00:00.20 without shifting
    assert "Dialogue: 0,0:00:00.20,0:00:01.50,Karaoke" in ass_track
    assert "{\\k35}यह" in ass_track

    # SPLIT layout -> banner at y=820
    m_split = m_track.model_copy(
        update={
            "shots": [
                ShotSpec(
                    shot_id="s1",
                    start=0.0,
                    end=8.0,
                    layout="SPLIT",
                    panes={
                        "top": PaneSpec(crop_box=[0, 0, 600, 540]),
                        "bottom": PaneSpec(crop_box=[700, 0, 1300, 540]),
                    },
                    caption_y=960,
                )
            ]
        }
    )
    ass_split = generate_ass_subtitles(m_split, tmp_path / "split.ass").read_text(encoding="utf-8")
    assert "\\pos(504,820)\\fad(0,250)" in ass_split
