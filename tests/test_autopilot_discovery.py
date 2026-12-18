"""Verification suite for Daily Trending Autopilot Discovery Engine & Zero-Repeat Guard."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.config import get_settings
from backend.database import init_db, reset_db_globals
from backend.discovery.ranker import (
    compute_trend_score,
    filter_non_duplicates,
    normalize_title,
    passes_prefilters,
    select_diverse_top_n,
)
from backend.discovery.rss_fetcher import parse_youtube_rss_xml
from backend.discovery.scheduler import AutopilotService
from backend.discovery.types import RawVideoCandidate
from backend.discovery.youtube_api import enrich_videos_batch, fetch_breaking_search_hits
from backend.main import create_app
from worker.ingest import build_peak_windows, ingest_media


def test_rss_xml_parsing_and_50_id_batch_enrichment():
    now = datetime.now(timezone.utc)
    recent_iso = (now - timedelta(hours=3)).isoformat()
    old_iso = (now - timedelta(hours=72)).isoformat()

    rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns:yt="http://www.youtube.com/xml/schemas/2015"
          xmlns:media="http://search.yahoo.com/mrss/"
          xmlns="http://www.w3.org/2005/Atom">
      <title>Comedy Central IN</title>
      <entry>
        <yt:videoId>vid_fresh_1</yt:videoId>
        <yt:channelId>UC_COMEDY_1</yt:channelId>
        <title>Standup Special Full Set</title>
        <published>{recent_iso}</published>
        <media:group>
          <media:thumbnail url="https://i.ytimg.com/vi/vid_fresh_1/hqdefault.jpg"/>
          <media:community><media:statistics views="42000"/></media:community>
        </media:group>
      </entry>
      <entry>
        <yt:videoId>vid_stale_2</yt:videoId>
        <yt:channelId>UC_COMEDY_1</yt:channelId>
        <title>Old Video 72h</title>
        <published>{old_iso}</published>
      </entry>
    </feed>"""

    parsed = parse_youtube_rss_xml(
        rss_xml,
        channel_id="UC_COMEDY_1",
        channel_name="Comedy Central IN",
        category="comedy",
        now=now,
    )
    assert len(parsed) == 1
    assert parsed[0].youtube_video_id == "vid_fresh_1"
    assert parsed[0].view_count == 42000


@pytest.mark.asyncio
async def test_batch_50_ids_and_search_quota_cap():
    # 65 candidates -> should split into 2 videos.list batch calls (50 + 15)
    cands = [
        RawVideoCandidate(
            youtube_video_id=f"vid_{i:03d}",
            channel_id="UC_CH1",
            channel_name="CH1",
            category="comedy",
            title=f"Title {i}",
            published_at=datetime.now(timezone.utc),
        )
        for i in range(65)
    ]
    batch_sizes: list[int] = []
    search_calls = 0

    async def yt_handler(req: httpx.Request) -> httpx.Response:
        nonlocal search_calls
        if "/videos" in req.url.path:
            ids = req.url.params.get("id", "").split(",")
            batch_sizes.append(len(ids))
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": vid,
                            "snippet": {
                                "channelId": "UC_CH1",
                                "channelTitle": "CH1",
                                "title": f"Enriched {vid}",
                                "categoryId": "23",
                                "liveBroadcastContent": "none",
                            },
                            "contentDetails": {"duration": "PT12M30S"},
                            "statistics": {"viewCount": "150000", "likeCount": "5000", "commentCount": "300"},
                        }
                        for vid in ids
                    ]
                },
            )
        if "/search" in req.url.path:
            search_calls += 1
            return httpx.Response(200, json={"items": [{"id": {"videoId": f"srch_{search_calls}"}}]})
        return httpx.Response(404)

    transport = httpx.MockTransport(yt_handler)
    enriched = await enrich_videos_batch(cands, api_key="test-yt-key", transport=transport)
    assert batch_sizes == [50, 15]
    assert len(enriched) == 65
    assert enriched[0].duration_sec == 750
    assert enriched[0].view_count == 150000

    # Quota guard: even if max_daily_queries=10 is passed, hard-capped at <=4 search.list calls
    hits = await fetch_breaking_search_hits(
        "test-yt-key",
        enabled_categories=["comedy", "vlog", "podcast"],
        enabled_regions=["IN", "US"],
        max_daily_queries=10,
        transport=transport,
    )
    assert search_calls <= 4
    assert len(hits) == search_calls


def test_prefilters_reject_shorts_music_live_and_compilations():
    now = datetime.now(timezone.utc)
    base = dict(
        channel_id="UC_1",
        channel_name="Creator",
        category="comedy",
        published_at=now - timedelta(hours=4),
        view_count=100000,
    )

    short_vid = RawVideoCandidate(youtube_video_id="v1", title="Quick Joke", duration_sec=90, **base)
    music_vid = RawVideoCandidate(youtube_video_id="v2", title="Song Video", duration_sec=240, category_id="10", **base)
    live_vid = RawVideoCandidate(youtube_video_id="v3", title="Playing Live", duration_sec=3600, live_broadcast_content="live", **base)
    comp_vid = RawVideoCandidate(youtube_video_id="v4", title="Samay Raina Best Moments", duration_sec=900, **base)
    valid_vid = RawVideoCandidate(youtube_video_id="v5", title="Full Standup Routine Pune", duration_sec=900, **base)

    assert passes_prefilters(short_vid)[0] is False
    assert passes_prefilters(music_vid)[0] is False
    assert passes_prefilters(live_vid)[0] is False
    assert passes_prefilters(comp_vid)[0] is False
    assert passes_prefilters(valid_vid)[0] is True


def test_velocity_outlier_scoring_and_diversity():
    now = datetime.now(timezone.utc)
    # Routine upload: 100k views in 10h on 100k median channel (1.0x)
    routine = RawVideoCandidate(
        youtube_video_id="v_routine",
        channel_id="UC_A",
        channel_name="A",
        category="comedy",
        title="Routine Set",
        published_at=now - timedelta(hours=10),
        duration_sec=800,
        view_count=100_000,
        like_count=3000,
        comment_count=100,
        channel_median_views=100_000,
    )
    # 3x breakout comedy video: 300k views in 10h on 100k median channel
    breakout = RawVideoCandidate(
        youtube_video_id="v_breakout",
        channel_id="UC_B",
        channel_name="B",
        category="comedy",
        title="Breakout Roast",
        published_at=now - timedelta(hours=10),
        duration_sec=1100,
        view_count=300_000,
        like_count=20000,
        comment_count=1500,
        channel_median_views=100_000,
    )
    # Second video from UC_B (should be capped at 1 per channel per day)
    breakout_2 = RawVideoCandidate(
        youtube_video_id="v_breakout_2",
        channel_id="UC_B",
        channel_name="B",
        category="comedy",
        title="Another From B",
        published_at=now - timedelta(hours=8),
        duration_sec=700,
        view_count=250_000,
        channel_median_views=100_000,
    )
    # Vlog & Podcast candidates for diversity
    vlog_c = RawVideoCandidate(
        youtube_video_id="v_vlog",
        channel_id="UC_V",
        channel_name="V",
        category="vlog",
        title="Crazy Travel Day",
        published_at=now - timedelta(hours=6),
        duration_sec=900,
        view_count=90_000,
        channel_median_views=45_000,
    )
    pod_c = RawVideoCandidate(
        youtube_video_id="v_pod",
        channel_id="UC_P",
        channel_name="P",
        category="podcast",
        title="Deep Founder Interview",
        published_at=now - timedelta(hours=5),
        duration_sec=2400,
        view_count=80_000,
        channel_median_views=40_000,
    )

    for c in (routine, breakout, breakout_2, vlog_c, pod_c):
        compute_trend_score(c, now=now)

    assert breakout.trend_score > routine.trend_score
    assert breakout.outlier_multiplier == 3.0

    picked = select_diverse_top_n(
        [routine, breakout, breakout_2, vlog_c, pod_c],
        limit=3,
        enabled_categories=["comedy", "vlog", "podcast"],
    )
    assert len(picked) == 3
    assert picked[0].youtube_video_id == "v_breakout"
    # Max 1 video per channel_id & diverse categories
    assert len({p.channel_id for p in picked}) == 3
    assert {p.category for p in picked} == {"comedy", "vlog", "podcast"}


def test_zero_repeat_dedup_near_duplicate_14_days():
    now = datetime.now(timezone.utc)
    existing = [
        SimpleNamespace(
            youtube_video_id="vid_done",
            channel_id="UC_1",
            title="India's Got Latent Episode 5 Full Show",
            normalized_title=normalize_title("India's Got Latent Episode 5 Full Show"),
            status="COMPLETED",
            discovered_at=now - timedelta(days=2),
        ),
        SimpleNamespace(
            youtube_video_id="vid_skipped",
            channel_id="UC_2",
            title="Skipped Podcast",
            normalized_title=normalize_title("Skipped Podcast"),
            status="SKIPPED",
            discovered_at=now - timedelta(days=1),
        ),
    ]

    batch = [
        # Exact ID repeat -> rejected
        RawVideoCandidate(
            youtube_video_id="vid_done",
            channel_id="UC_1",
            channel_name="C1",
            category="comedy",
            title="India's Got Latent Episode 5 Full Show",
            published_at=now,
        ),
        # Near-duplicate re-upload on same channel within 14d (ratio >= 0.85) -> rejected
        RawVideoCandidate(
            youtube_video_id="vid_reupload",
            channel_id="UC_1",
            channel_name="C1",
            category="comedy",
            title="India's Got Latent Episode 5 Full Show!",
            published_at=now,
        ),
        # Skipped ID -> rejected
        RawVideoCandidate(
            youtube_video_id="vid_skipped",
            channel_id="UC_2",
            channel_name="C2",
            category="podcast",
            title="Skipped Podcast",
            published_at=now,
        ),
        # Genuinely fresh video -> kept
        RawVideoCandidate(
            youtube_video_id="vid_new",
            channel_id="UC_1",
            channel_name="C1",
            category="comedy",
            title="Brand New Standup Crowd Work Delhi",
            published_at=now,
        ),
    ]
    fresh = filter_non_duplicates(batch, existing, now=now)
    assert [c.youtube_video_id for c in fresh] == ["vid_new"]


@pytest.mark.asyncio
async def test_autopilot_scan_twice_produces_zero_duplicate_jobs(tmp_path, monkeypatch, auth_headers_factory):
    await reset_db_globals()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'ap.db').as_posix()}")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("YOUTUBE_API_KEY", "test-yt-key")
    monkeypatch.setenv("ENABLE_PERSONAL_AUTOPILOT", "true")
    headers = auth_headers_factory()
    await init_db()

    now_iso = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    rss_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns:yt="http://www.youtube.com/xml/schemas/2015"
          xmlns:media="http://search.yahoo.com/mrss/"
          xmlns="http://www.w3.org/2005/Atom">
      <title>Test Creator</title>
      <entry>
        <yt:videoId>ap_vid_001</yt:videoId>
        <yt:channelId>UCAov2BBv1ZJav0c_yHEciAw</yt:channelId>
        <title>Ep 10 Unfiltered Comedy</title>
        <published>{now_iso}</published>
      </entry>
    </feed>"""

    async def rss_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=rss_xml)

    async def yt_handler(req: httpx.Request) -> httpx.Response:
        if "/videos" in req.url.path and req.url.params.get("id"):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": "ap_vid_001",
                            "snippet": {
                                "channelId": "UCAov2BBv1ZJav0c_yHEciAw",
                                "channelTitle": "Samay Raina",
                                "title": "Ep 10 Unfiltered Comedy",
                                "categoryId": "23",
                                "liveBroadcastContent": "none",
                            },
                            "contentDetails": {"duration": "PT25M00S"},
                            "statistics": {"viewCount": "500000", "likeCount": "25000", "commentCount": "1200"},
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"items": []})

    async def llm_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "selected": [
                                        {
                                            "youtube_video_id": "ap_vid_001",
                                            "keep": True,
                                            "reason": "High banter comedy panel",
                                        }
                                    ]
                                }
                            )
                        }
                    }
                ]
            },
        )

    service = AutopilotService()
    run_1 = await service.run_discovery_scan(
        dry_run=False,
        rss_transport=httpx.MockTransport(rss_handler),
        yt_transport=httpx.MockTransport(yt_handler),
        llm_transport=httpx.MockTransport(llm_handler),
    )
    assert run_1["selected_count"] == 1
    assert len(run_1["queued_job_ids"]) == 1

    # Running the scan a second time on the EXACT same RSS/API feed produces 0 duplicate jobs
    run_2 = await service.run_discovery_scan(
        dry_run=False,
        rss_transport=httpx.MockTransport(rss_handler),
        yt_transport=httpx.MockTransport(yt_handler),
        llm_transport=httpx.MockTransport(llm_handler),
    )
    assert run_2["selected_count"] == 0
    assert run_2["queued_job_ids"] == []

    # Verify Autopilot API routes
    app = create_app()
    with TestClient(app) as client:
        cfg_res = client.get("/api/autopilot/config", headers=headers)
        assert cfg_res.status_code == 200
        hist_res = client.get("/api/autopilot/history", headers=headers)
        assert hist_res.status_code == 200
        assert len(hist_res.json()) == 1
        assert hist_res.json()[0]["youtube_video_id"] == "ap_vid_001"
        assert hist_res.json()[0]["status"] == "QUEUED"

    await reset_db_globals()


def test_long_gaming_stream_guard_slices_to_heatmap_peak_windows(tmp_path, monkeypatch):
    # 1. Pure window builder on a 4-hour (14400s) VOD heatmap -> capped within 25-30 min (<= 1680s)
    four_hr_heatmap = [
        {"start_time": float(i * 120), "end_time": float((i + 1) * 120), "value": (0.95 if i in (10, 45, 80, 105) else 0.1)}
        for i in range(120)
    ]
    windows = build_peak_windows(four_hr_heatmap, total_duration=14400.0, padding_sec=60.0, max_total_sec=1680.0)
    total_win_sec = sum(e - s for s, e in windows)
    assert 600.0 <= total_win_sec <= 1680.0
    assert len(windows) >= 2

    # 2. End-to-end ingest_media pre-slicing guard with simulated long VOD
    import worker.ingest as ingest_mod

    monkeypatch.setattr(ingest_mod, "LONG_VOD_THRESHOLD_SEC", 15.0)
    orig_build = ingest_mod.build_peak_windows
    monkeypatch.setattr(
        ingest_mod,
        "build_peak_windows",
        lambda hm, dur, padding_sec=60.0, max_total_sec=1680.0: orig_build(
            hm, dur, padding_sec=3.0, max_total_sec=12.0
        ),
    )
    src_vod = tmp_path / "sim_vod.mp4"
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
            "testsrc2=size=640x360:rate=15:duration=30",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=30",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-g",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src_vod),
        ],
        check=True,
        timeout=60,
    )
    (tmp_path / "heatmap.json").write_text(
        json.dumps([{"start_time": 12.0, "end_time": 14.0, "value": 0.98}]),
        encoding="utf-8",
    )

    trimmed_video, meta, audio_mp3 = ingest_media("upload", str(src_vod), tmp_path / "job_vod")
    assert trimmed_video.name == "peaks_trimmed.mp4"
    assert trimmed_video.exists()
    assert 5.0 <= meta.duration <= 15.0
    assert audio_mp3.exists()
