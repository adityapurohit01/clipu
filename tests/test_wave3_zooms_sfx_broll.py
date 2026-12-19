"""Wave 3 verification tests: Dynamic 1.07x Punch-In Zooms, CC0 SFX + Auto-Ducked Music, and Relevance-Gated Stock B-Roll."""

from __future__ import annotations

import asyncio
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from sqlalchemy import select

from backend.config import get_settings
from backend.database import get_session_factory, init_db, reset_db_globals
from backend.models.saas import StockMediaCacheRecord
from backend.storage.manager import LocalStorageBackend, set_storage_backend_override
from worker.broll import (
    _cache_key,
    detect_monotone_stretches,
    plan_and_fetch_broll,
    search_stock_videos_cached,
)
from worker.manifest import (
    BrollBeatSpec,
    CaptionWord,
    ClipManifest,
    DepthHeroBeat,
    PaneSpec,
    PolishFxConfig,
    ShotSpec,
    TextLayoutConfig,
    TextLayoutForegroundCue,
    TextLayoutWord,
    VideoDimensions,
)
from worker.polish_fx import (
    build_audio_fx_filtergraph,
    build_punch_zoom_filter_lines,
    build_punch_zoom_intervals,
    collect_sfx_cues,
    ensure_cc0_audio_assets,
    resolve_music_bed_path,
)
from worker.renderer import bake_clip_from_clean_plate, probe_media, render_clip_from_manifest


def _make_test_clip(out_path: Path, duration_sec: float = 5.0, w: int = 1080, h: int = 1920, color: str = "blue") -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    src = f"color=c={color}:s={w}x{h}:r=30:d={duration_sec:.2f}" if color != "testsrc" else f"testsrc=size={w}x{h}:rate=30:duration={duration_sec:.2f}"
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        src,
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=320:sample_rate=48000:duration={duration_sec:.2f}",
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


def test_stock_media_cache_24h_ttl_and_expiry_refresh(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "wave3_cache.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("PIXABAY_API_KEY", "test-pixabay-key")
    monkeypatch.setenv("COVERR_API_KEY", "test-coverr-key")
    get_settings.cache_clear()
    asyncio.run(reset_db_globals())

    http_calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        http_calls.append(str(request.url))
        if "pixabay.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "id": 101,
                            "duration": 6,
                            "videos": {
                                "large": {
                                    "url": "https://cdn.pixabay.com/test_stock_101.mp4",
                                    "width": 1080,
                                    "height": 1920,
                                    "thumbnail": "https://cdn.pixabay.com/thumb_101.jpg",
                                }
                            },
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"hits": []})

    try:
        asyncio.run(init_db())
        settings = get_settings()
        transport = httpx.MockTransport(handler)

        # 1st search -> hits Pixabay once & writes 24h cache
        res1 = asyncio.run(
            search_stock_videos_cached("stock market screen", settings=settings, stock_transport=transport)
        )
        assert len(res1) == 1
        assert res1[0].provider == "pixabay"
        assert len(http_calls) == 1

        # 2nd search within 24h -> served from cache, 0 extra HTTP calls
        res2 = asyncio.run(
            search_stock_videos_cached("Stock   Market Screen", settings=settings, stock_transport=transport)
        )
        assert len(res2) == 1
        assert len(http_calls) == 1

        # Force cache expiry past 24h -> refreshes via HTTP on next call
        q_hash, _ = _cache_key("pixabay", "stock market screen")

        async def _expire():
            factory = get_session_factory()
            async with factory() as s:
                row = (
                    await s.execute(select(StockMediaCacheRecord).where(StockMediaCacheRecord.query_hash == q_hash))
                ).scalar_one()
                row.expires_at = datetime.now(timezone.utc) - timedelta(minutes=5)
                await s.commit()

        asyncio.run(_expire())
        res3 = asyncio.run(
            search_stock_videos_cached("stock market screen", settings=settings, stock_transport=transport)
        )
        assert len(res3) == 1
        assert len(http_calls) == 2
    finally:
        asyncio.run(reset_db_globals())
        get_settings.cache_clear()


def test_qwen_relevance_gate_drops_below_7_and_avoids_depth_beats(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "wave3_broll.db"
    storage_root = tmp_path / "storage"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("STORAGE_DIR", str(storage_root))
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("PIXABAY_API_KEY", "test-pixabay")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-openrouter")
    get_settings.cache_clear()
    asyncio.run(reset_db_globals())
    set_storage_backend_override(LocalStorageBackend(get_settings()))

    sample_mp4 = tmp_path / "sample_pixabay.mp4"
    _make_test_clip(sample_mp4, duration_sec=3.5, w=720, h=1280, color="green")
    sample_bytes = sample_mp4.read_bytes()

    # Depth beat occupies [0.5, 4.0]; remaining talking stretch [4.0, 26.0] (>= 10s) gets B-roll
    depth_beats = [DepthHeroBeat(text="8 MONTHS", start_sec=0.5, end_sec=4.0, emphasis="hook")]
    words = [
        CaptionWord(id=f"w{i}", word=tok, start=float(i * 1.1), end=float(i * 1.1 + 0.8))
        for i, tok in enumerate(
            [
                "Opening", "hook", "for", "clip",
                "Now", "watch", "this", "stock", "market", "screen", "rally", "happening",
                "every", "single", "night", "with", "founder", "typing", "laptop", "code", "fast",
            ]
        )
    ]

    slots = detect_monotone_stretches(
        transcript_segments=words,
        depth_beats=depth_beats,
        clip_duration_sec=24.0,
    )
    assert len(slots) >= 1
    for sl in slots:
        # Strictly outside depth_beats [0.5, 4.0]
        assert sl.start_sec >= 4.0 or sl.end_sec <= 0.5

    def llm_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "queries": [
                                        {"id": sl.id, "query": "stock market screen"}
                                        for sl in slots
                                    ]
                                }
                            )
                        }
                    }
                ],
                "usage": {"cost": 0.0005},
            },
        )

    def vlm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        parts = body["messages"][0]["content"]
        img_url = next(p["image_url"]["url"] for p in parts if p.get("type") == "image_url")
        # Candidate 101 scores 5 (<7 -> dropped), Candidate 202 scores 9 (>=7 -> accepted)
        score = 5 if "101" in img_url else 9
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"score": score, "reason": "fit"})}}],
                "usage": {"cost": 0.0004},
            },
        )

    def stock_handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if "pixabay.com/api/videos" in u:
            return httpx.Response(
                200,
                json={
                    "hits": [
                        {
                            "id": 101,
                            "duration": 5,
                            "videos": {
                                "large": {
                                    "url": "https://cdn.pixabay.com/bad_101.mp4",
                                    "width": 1080,
                                    "height": 1920,
                                    "thumbnail": "https://cdn.pixabay.com/thumb_101.jpg",
                                }
                            },
                        },
                        {
                            "id": 202,
                            "duration": 5,
                            "videos": {
                                "large": {
                                    "url": "https://cdn.pixabay.com/good_202.mp4",
                                    "width": 1080,
                                    "height": 1920,
                                    "thumbnail": "https://cdn.pixabay.com/thumb_202.jpg",
                                }
                            },
                        },
                    ]
                },
            )
        if u.endswith(".mp4"):
            return httpx.Response(200, content=sample_bytes, headers={"Content-Type": "video/mp4"})
        return httpx.Response(404)

    try:
        asyncio.run(init_db())
        settings = get_settings()
        clip_dir = tmp_path / "clip_dir"
        beats = asyncio.run(
            plan_and_fetch_broll(
                transcript_segments=words,
                depth_beats=depth_beats,
                clip_duration_sec=24.0,
                clip_dir=clip_dir,
                enable_broll=True,
                settings=settings,
                llm_transport=httpx.MockTransport(llm_handler),
                vlm_transport=httpx.MockTransport(vlm_handler),
                stock_transport=httpx.MockTransport(stock_handler),
            )
        )
        assert len(beats) >= 1
        for b in beats:
            assert b.score >= 7.0
            assert Path(b.local_path).exists()
            assert "bad_101" not in b.local_path
            assert b.start_sec >= 4.0 or b.end_sec <= 0.5

        # Graceful degradation when API keys are unset -> returns [] without crashing
        monkeypatch.setenv("PIXABAY_API_KEY", "")
        monkeypatch.setenv("COVERR_API_KEY", "")
        get_settings.cache_clear()
        empty_beats = asyncio.run(
            plan_and_fetch_broll(
                transcript_segments=words,
                depth_beats=depth_beats,
                clip_duration_sec=24.0,
                clip_dir=clip_dir,
                enable_broll=True,
                settings=get_settings(),
            )
        )
        assert empty_beats == []
    finally:
        set_storage_backend_override(None)
        asyncio.run(reset_db_globals())
        get_settings.cache_clear()


def test_polish_fx_filtergraph_and_real_ffmpeg_bake(tmp_path: Path, monkeypatch) -> None:
    audio_dir = ensure_cc0_audio_assets(tmp_path / "audio_assets")
    assert (audio_dir / "manifest.json").exists()
    assert (audio_dir / "whoosh_soft.wav").exists()
    assert (audio_dir / "lofi_podcast_bed.mp3").exists()

    zoom_ivs = build_punch_zoom_intervals(
        clip_duration_sec=14.0,
        depth_beats=[DepthHeroBeat(text="HOOK", start_sec=0.4, end_sec=2.4)],
        jump_cut_times=[6.0],
        broll_beats=[BrollBeatSpec(id="br_1", query="code", start_sec=8.5, end_sec=11.5, score=8.5)],
    )
    assert len(zoom_ivs) >= 1
    z_lines = build_punch_zoom_filter_lines("0:v", "vz", zoom_ivs)
    joined_z = "\n".join(z_lines)
    assert "scale=1156:2054" in joined_z and "enable='between(" in joined_z

    cues = collect_sfx_cues(
        clip_duration_sec=14.0,
        enable_sfx=True,
        depth_beats=[DepthHeroBeat(text="HOOK", start_sec=0.4, end_sec=2.4)],
        zoom_intervals=zoom_ivs,
        audio_dir=audio_dir,
    )
    assert any(c.sfx_key == "riser_hook" for c in cues)

    bed = resolve_music_bed_path("lofi_podcast", audio_dir=audio_dir)
    assert bed is not None and bed.exists()

    afx = build_audio_fx_filtergraph(
        voice_in_label="0:a",
        out_label="afinal",
        clip_duration_sec=14.0,
        first_input_idx=1,
        sfx_cues=cues,
        music_bed_path=bed,
    )
    joined_afx = "\n".join(afx.filter_lines)
    assert "sidechaincompress=threshold=0.02:ratio=6:attack=25:release=350" in joined_afx
    assert "adelay=" in joined_afx
    assert "amix=" in joined_afx

    # End-to-end real FFmpeg render + deferred bake with 1.07x Zooms + Cue SFX + Auto-Ducked Music + B-roll
    monkeypatch.setenv("ASSETS_AUDIO_DIR", str(audio_dir))
    get_settings.cache_clear()
    try:
        clip_dir = tmp_path / "clip_fx"
        src_clip = clip_dir / "source_clip.mp4"
        broll_mp4 = clip_dir / "broll" / "br_01.mp4"
        _make_test_clip(src_clip, duration_sec=4.0, w=1280, h=720, color="testsrc")
        _make_test_clip(broll_mp4, duration_sec=1.5, w=720, h=1280, color="red")

        manifest = ClipManifest(
            clip_id="clp_w3",
            job_id="job_w3",
            hook_title="Wave 3 Polish",
            on_screen_hook="Watch this jump",
            shots=[
                ShotSpec(
                    shot_id="s1",
                    start=0.0,
                    end=4.0,
                    layout="TRACK",
                    panes={"main": PaneSpec(crop_box=[440, 0, 845, 720])},
                )
            ],
            source_video=VideoDimensions(width=1280, height=720, fps=30.0),
        )
        manifest.captions.template_id = "hormozi_punch"
        manifest.captions.words = [
            CaptionWord(id="w1", word="Market", start=0.2, end=0.9),
            CaptionWord(id="w2", word="growth", start=0.95, end=1.8),
            CaptionWord(id="w3", word="breakout", start=1.9, end=3.5),
        ]
        manifest.text_layout = TextLayoutConfig(
            foreground_cues=[
                TextLayoutForegroundCue(
                    id="fg_001",
                    segment_index=0,
                    template_id="hormozi_punch",
                    start_sec=0.2,
                    end_sec=3.5,
                    lines=["MARKET GROWTH", "BREAKOUT"],
                    words=[
                        TextLayoutWord(text="Market", start_sec=0.2, end_sec=0.9, emphasis=False),
                        TextLayoutWord(text="growth", start_sec=0.95, end_sec=1.8, emphasis=True),
                        TextLayoutWord(text="breakout", start_sec=1.9, end_sec=3.5, emphasis=True),
                    ],
                    x_px=540,
                    y_px=1145,
                    ai_x_px=540,
                    ai_y_px=1145,
                )
            ],
            broll_beats=[
                BrollBeatSpec(
                    id="br_01",
                    query="stock market",
                    start_sec=2.0,
                    end_sec=3.5,
                    score=9.0,
                    local_path=str(broll_mp4),
                    provider="pixabay",
                )
            ],
            fx=PolishFxConfig(
                enable_dynamic_zooms=True,
                enable_sfx=True,
                music_bed="lofi_podcast",
                enable_broll=True,
            ),
        )

        rendered = render_clip_from_manifest(
            manifest=manifest,
            source_clip_path=src_clip,
            output_mp4_path=clip_dir / "rendered.mp4",
            generate_thumbnails=False,
            watermark=False,
        )
        assert rendered.exists()
        info = probe_media(rendered)
        assert info.width == 1080 and info.height == 1920
        assert info.has_audio is True

        # Deferred bake toggling music bed + keeping clean_reframed.mp4 intact
        manifest.text_layout.fx.music_bed = "tech_minimal"
        baked, used_fast, _ = bake_clip_from_clean_plate(manifest, clip_dir)
        assert used_fast is True
        assert baked.exists()
        baked_info = probe_media(baked)
        assert baked_info.width == 1080 and baked_info.height == 1920
    finally:
        get_settings.cache_clear()
