"""YouTube URL -> Multi-Clip Depth Matting Pipeline, Rebase, Singleton & Tier Gating Verification."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import subprocess
from pathlib import Path
from typing import Any

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.database import ClipRecord, JobRecord, get_session_factory, init_db, reset_db_globals
from backend.main import create_app
from backend.models.base import DEV_USER_ID
from backend.models.saas import BrandKitRecord, UserRecord
from worker.highlights import rebase_hero_beats_to_clip
from worker.ingest import MediaMetadata, MediaSourceAdapter, YtDlpMediaAdapter, probe_media
from worker.manifest import DepthHeroBeat
from worker.matting import (
    MODNetBackend,
    MattingBackend,
    clear_matting_singletons,
    get_matting_backend,
)
from worker.pipeline import run_full_pipeline
from worker.transcribe import TranscriptWord


class _CountingPortraitMatting(MattingBackend):
    backend_name = "CountingMockMatte"
    license_name = "MIT"
    model_id = "ZhengPeng7/BiRefNet-matting"

    def __init__(self) -> None:
        self.calls = 0

    def is_available(self) -> bool:
        return True

    def predict_alpha(self, frame_bgr: np.ndarray) -> np.ndarray:
        self.calls += 1
        alpha = np.zeros((256, 144), dtype=np.float32)
        cv2.ellipse(alpha, (72, 128), (24, 92), 0, 0, 360, 1.0, -1)
        return alpha


class _FakeYouTubeAdapter(MediaSourceAdapter):
    def __init__(self, source_mp4: Path) -> None:
        self.source_mp4 = source_mp4
        self.last_heatmap = [{"start_time": 1.0, "end_time": 4.0, "value": 0.95}]
        self.last_source_metadata = {
            "source_title": "YouTube Depth Test Podcast",
            "source_channel_name": "Clipu Creator",
            "source_category": "Podcast",
            "scraped_description_hashtags": ["#podcast", "#clipu"],
            "scraped_video_tags": ["podcast", "highlights"],
        }

    def acquire(self, _source: str, dest_dir: Path) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        out = dest_dir / "yt_source.mp4"
        out.write_bytes(self.source_mp4.read_bytes())
        return out


def _synth_mp4(path: Path, dur: float = 8.0) -> Path:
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
            f"color=c=#1e2530:s=1280x720:r=15:d={dur:.1f}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=340:sample_rate=48000:duration={dur:.1f}",
            "-filter_complex",
            "[0:v]drawbox=x=540:y=120:w=200:h=520:color=#d97706@1.0:t=fill[vout]",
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


def test_1_timestamp_rebasing_and_fallback_beat() -> None:
    # 1) Full-video absolute beats (1422.4-1425.2 on clip starting at 1420.0) -> 2.4-5.2
    abs_beats = [
        {"text": "8 MONTHS", "start_sec": 1422.4, "end_sec": 1425.2, "emphasis": "hook"},
        {"text": "OUT OF BOUNDS", "start_sec": 1495.0, "end_sec": 1498.0, "emphasis": "punchline"},
        {"text": "TOO SHORT", "start_sec": 1430.0, "end_sec": 1430.2, "emphasis": "number"},
    ]
    rebased = rebase_hero_beats_to_clip(
        abs_beats,
        clip_start_sec=1420.0,
        clip_duration_sec=40.0,
        source_slice_offset_sec=0.0,
    )
    assert len(rebased) == 1
    assert rebased[0].text == "8 MONTHS"
    assert abs(rebased[0].start_sec - 2.4) < 1e-3
    assert abs(rebased[0].end_sec - 5.2) < 1e-3

    # 2) Non-zero heatmap source_slice_offset_sec=400.0 -> effective offset = 1420.0 - 400.0 = 1020.0
    hm_beats = [{"text": "PEAK MOMENT", "start_sec": 1022.4, "end_sec": 1025.2, "emphasis": "punchline"}]
    rebased_hm = rebase_hero_beats_to_clip(
        hm_beats,
        clip_start_sec=1420.0,
        clip_duration_sec=40.0,
        source_slice_offset_sec=400.0,
    )
    assert len(rebased_hm) == 1
    assert abs(rebased_hm[0].start_sec - 2.4) < 1e-3
    assert abs(rebased_hm[0].end_sec - 5.2) < 1e-3

    # 3) Empty beats synthesize deterministic fallback opening beat from on_screen_hook + Whisper words
    fb = rebase_hero_beats_to_clip(
        [],
        clip_start_sec=120.0,
        clip_duration_sec=18.0,
        fallback_hook="Wait until you hear this story",
        clip_words=[TranscriptWord(word="Wait", start=0.55, end=0.95)],
    )
    assert len(fb) == 1
    assert fb[0].text == "Wait until"
    assert 0.25 <= fb[0].start_sec < fb[0].end_sec <= 17.75


@pytest.mark.asyncio
async def test_2_e2e_youtube_url_depth_job_clip_first_and_cleanup(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'yt2.db').as_posix()}")
    monkeypatch.setenv("ASSETS_FONTS_DIR", str(Path("./assets/fonts").resolve()))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("COMPUTE_MODE", "local_amd")
    get_settings.cache_clear()
    settings = get_settings()

    # Verify YtDlpMediaAdapter caps download resolution <= 1080p
    assert "height<=1080" in Path("worker/ingest.py").read_text(encoding="utf-8")

    src_mp4 = _synth_mp4(tmp_path / "yt_18s.mp4", dur=18.0)

    async def stt_handler(_req: httpx.Request) -> httpx.Response:
        words = [
            {"word": tok, "start": round(0.5 + i * 0.65, 2), "end": round(0.95 + i * 0.65, 2)}
            for i, tok in enumerate(
                [
                    "Wait", "for", "this", "crazy", "story", "right", "here", "today",
                    "because", "nobody", "expected", "that", "wild", "ending", "ever.",
                ]
            )
        ]
        return httpx.Response(
            200,
            json={
                "language": "en",
                "words": words,
                "segments": [{"text": "Wait for this crazy story right here today.", "start": 0.5, "end": 10.5}],
            },
        )

    async def llm_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        sys_txt = body["messages"][0]["content"]
        if "ordered_indices" in sys_txt:
            content = json.dumps({"ordered_indices": [0]})
        else:
            content = json.dumps(
                {
                    "candidates": [
                        {
                            "source_start": 0.5,
                            "source_end": 10.2,
                            "is_complete_arc": True,
                            "arc_type": "story",
                            "setup_summary": "Setup",
                            "payoff_summary": "Payoff",
                            "hook_title": "YouTube Depth Clip",
                            "on_screen_hook": "WAIT FOR IT",
                            "thumbnail_text": "WAIT NOW",
                            "one_line_caption": "Wait for this moment.",
                            "yt_shorts_title": "Wait for it #Shorts",
                            "ig_hashtags": ["#podcast", "#story", "#clipu"],
                            "yt_hashtags": ["#Shorts", "#podcast", "#clipu"],
                            "depth_hero_beats": [
                                {"text": "WAIT NOW", "start_sec": 0.8, "end_sec": 2.3, "emphasis": "hook"}
                            ],
                            "yt_shorts_score": 90,
                            "ig_reels_score": 88,
                            "best_platform": "youtube_shorts",
                            "axes": {
                                "hook_strength": 90,
                                "standalone_coherence": 88,
                                "emotional_escalation": 86,
                                "information_density_or_payoff": 87,
                                "acoustic_energy": 80,
                            },
                        }
                    ]
                }
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    async def vlm_handler(_req: httpx.Request) -> httpx.Response:
        content = json.dumps(
            {
                "shots": [
                    {
                        "shot_id": "s1",
                        "layout": "TRACK",
                        "two_speakers_simultaneous_ratio": 0.0,
                        "has_headroom_portrait": True,
                        "reason": "Single speaker portrait with headroom",
                    }
                ]
            }
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    counting_matte = _CountingPortraitMatting()
    stages_seen: list[str] = []

    def _progress(stage: str, _pct: int, msg: str, _cost: float = 0.0) -> None:
        stages_seen.append(f"{stage}:{msg}")

    meta, _tr, outputs, _cost = await run_full_pipeline(
        job_id="job_yt_depth1",
        source_type="url",
        source_value="https://youtu.be/dQw4w9WgXcQ",
        target_clips=1,
        template_id="eclipse_depth",
        brand_kit_id="bk_yt_1",
        depth_mode="selective_burst",
        settings=settings,
        progress_cb=_progress,
        media_adapter=_FakeYouTubeAdapter(src_mp4),
        stt_transport=httpx.MockTransport(stt_handler),
        llm_transport=httpx.MockTransport(llm_handler),
        vlm_transport=httpx.MockTransport(vlm_handler),
        matting_backend=counting_matte,
        user_id=DEV_USER_ID,
    )

    assert meta.source_title == "YouTube Depth Test Podcast"
    assert len(outputs) == 1
    out = outputs[0]
    assert out.manifest.captions.template_id == "eclipse_depth"
    assert out.manifest.brand_kit_id == "bk_yt_1"
    assert out.manifest.depth_applied is True
    assert out.manifest.depth_fallback_reason == ""

    clip_dir = out.rendered_path.parent
    fc = (clip_dir / "filter_complex.txt").read_text(encoding="utf-8")
    assert "split=3[v_thumb][v_bg][v_fg_src]" in fc
    assert "alphamerge" in fc

    # Selective matting ran ONLY on hero-beat frames (~1.5s @ 30fps = ~45 frames), NOT full 18s source (540 frames)
    assert 30 <= counting_matte.calls <= 65
    assert (clip_dir / "stacked_depth_proxy.mp4").exists()
    proxy_p = probe_media(clip_dir / "stacked_depth_proxy.mp4")
    assert proxy_p.width == 360 and proxy_p.height == 1280

    # Immediate finally cleanup removed matte_temp.mp4 & reframed_clip.mp4 while preserving deliverables
    assert not (clip_dir / "matte_temp.mp4").exists()
    assert not (clip_dir / "reframed_clip.mp4").exists()
    assert out.rendered_path.exists()
    assert any("Downloading" in s for s in stages_seen)
    assert any("Masking & Rendering" in s for s in stages_seen)
    assert any("Packaging" in s for s in stages_seen)


@pytest.mark.asyncio
async def test_3_mixed_layout_graceful_fallback_portrait_and_split(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'yt3.db').as_posix()}")
    monkeypatch.setenv("ASSETS_FONTS_DIR", str(Path("./assets/fonts").resolve()))
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("COMPUTE_MODE", "local_amd")
    get_settings.cache_clear()
    settings = get_settings()

    src_mp4 = _synth_mp4(tmp_path / "yt_mixed.mp4", dur=22.0)

    async def stt_handler(_req: httpx.Request) -> httpx.Response:
        first_half = [
            {"word": tok, "start": round(0.4 + i * 1.0, 2), "end": round(0.95 + i * 1.0, 2)}
            for i, tok in enumerate(["First", "wild", "story", "happened", "yesterday", "right", "on", "stage", "here", "today."])
        ]
        second_half = [
            {"word": tok, "start": round(11.2 + i * 1.0, 2), "end": round(11.75 + i * 1.0, 2)}
            for i, tok in enumerate(["Second", "heated", "podcast", "debate", "started", "between", "both", "guests", "right", "now."])
        ]
        return httpx.Response(
            200,
            json={
                "language": "en",
                "words": first_half + second_half,
                "segments": [
                    {"text": "First wild story happened yesterday.", "start": 0.4, "end": 9.95},
                    {"text": "Second heated podcast debate started.", "start": 11.2, "end": 20.75},
                ],
            },
        )

    async def llm_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        sys_txt = body["messages"][0]["content"]
        if "ordered_indices" in sys_txt:
            content = json.dumps({"ordered_indices": [0, 1]})
        else:
            content = json.dumps(
                {
                    "candidates": [
                        {
                            "source_start": 0.4,
                            "source_end": 9.8,
                            "is_complete_arc": True,
                            "arc_type": "story",
                            "hook_title": "Clip 1 Portrait",
                            "on_screen_hook": "PORTRAIT HOOK",
                            "thumbnail_text": "PORTRAIT",
                            "one_line_caption": "Portrait story.",
                            "yt_shorts_title": "Portrait #Shorts",
                            "depth_hero_beats": [{"text": "PORTRAIT", "start_sec": 0.8, "end_sec": 2.4, "emphasis": "hook"}],
                            "yt_shorts_score": 92,
                            "ig_reels_score": 90,
                            "best_platform": "both",
                        },
                        {
                            "source_start": 11.2,
                            "source_end": 20.5,
                            "is_complete_arc": True,
                            "arc_type": "debate",
                            "hook_title": "Clip 2 Split",
                            "on_screen_hook": "SPLIT DEBATE",
                            "thumbnail_text": "DEBATE",
                            "one_line_caption": "Two speaker debate.",
                            "yt_shorts_title": "Debate #Shorts",
                            "depth_hero_beats": [{"text": "DEBATE", "start_sec": 11.8, "end_sec": 13.6, "emphasis": "hook"}],
                            "yt_shorts_score": 85,
                            "ig_reels_score": 87,
                            "best_platform": "both",
                        },
                    ]
                }
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    vlm_call_num = {"n": 0}

    async def vlm_handler(_req: httpx.Request) -> httpx.Response:
        vlm_call_num["n"] += 1
        # Clip 1 -> TRACK portrait; Clip 2 -> SPLIT multi-speaker
        is_first = vlm_call_num["n"] == 1
        content = json.dumps(
            {
                "shots": [
                    {
                        "shot_id": "s1",
                        "layout": "TRACK" if is_first else "SPLIT",
                        "two_speakers_simultaneous_ratio": 0.0 if is_first else 0.9,
                        "has_headroom_portrait": is_first,
                        "reason": "Portrait" if is_first else "Two speakers split",
                    }
                ]
            }
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    _m, _tr, outputs, _c = await run_full_pipeline(
        job_id="job_yt_mixed",
        source_type="url",
        source_value="https://youtu.be/mixed12345",
        target_clips=2,
        template_id="eclipse_depth",
        settings=settings,
        media_adapter=_FakeYouTubeAdapter(src_mp4),
        stt_transport=httpx.MockTransport(stt_handler),
        llm_transport=httpx.MockTransport(llm_handler),
        vlm_transport=httpx.MockTransport(vlm_handler),
        matting_backend=_CountingPortraitMatting(),
        user_id=DEV_USER_ID,
    )

    assert len(outputs) == 2
    assert outputs[0].manifest.depth_applied is True
    assert outputs[0].manifest.depth_fallback_reason == ""
    assert outputs[1].manifest.depth_applied is False
    assert outputs[1].manifest.depth_fallback_reason == "non_portrait_layout"
    assert outputs[0].rendered_path.exists()
    assert outputs[1].rendered_path.exists()


def test_4_thread_safe_matting_singleton_and_session_lock(tmp_path: Path, monkeypatch) -> None:
    clear_matting_singletons()
    model_file = tmp_path / "modnet_photographic_portrait_matting.onnx"
    model_file.write_bytes(b"0" * 20_000)
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("COMPUTE_MODE", "local_amd")
    get_settings.cache_clear()

    init_calls = {"count": 0}

    class _FakeSess:
        pass

    import onnxruntime as ort

    def fake_inference_session(_path: str, **_kwargs):
        init_calls["count"] += 1
        return _FakeSess()

    monkeypatch.setattr(ort, "InferenceSession", fake_inference_session)
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])

    def _worker(_idx: int):
        b = get_matting_backend()
        assert isinstance(b, MODNetBackend)
        sess = b._get_session()
        return id(b), id(sess)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker, range(4)))

    assert len({r[0] for r in results}) == 1
    assert len({r[1] for r in results}) == 1
    assert init_calls["count"] == 1
    clear_matting_singletons()


def test_5_youtube_estimate_brand_kit_and_job_propagation(
    tmp_path: Path, monkeypatch, auth_headers_factory
) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'yt5.db').as_posix()}")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    asyncio.run(reset_db_globals())
    headers = auth_headers_factory()

    async def fake_inspect(_url: str, settings=None):
        return {"duration_sec": 120.0, "title": "YouTube Estimate Check", "channel": "Clipu"}

    monkeypatch.setattr("backend.routes.inspect_youtube_url", fake_inspect)

    class _FakeRunner:
        async def enqueue(self, _jid: str) -> None:
            return None

    monkeypatch.setattr("backend.routes.get_job_runner", lambda: _FakeRunner())

    app = create_app()
    with TestClient(app) as client:
        client.get("/api/auth/me", headers=headers)

        # Free user estimate on YouTube URL + eclipse_depth -> DEPTH_REQUIRES_PAID
        r_free = client.post(
            "/api/jobs/estimate",
            headers=headers,
            json={"youtube_url": "https://youtu.be/dQw4w9WgXcQ", "template_id": "eclipse_depth"},
        )
        assert r_free.status_code == 200
        assert r_free.json()["tier_eligible"] is False
        assert r_free.json()["ineligible_code"] == "DEPTH_REQUIRES_PAID"

        # Upgrade user to Pro + create Brand Kit + verify 1.0x / 1.5x / 2.0x + Brand Kit propagation on POST /api/jobs
        async def _set_pro():
            factory = get_session_factory()
            async with factory() as session:
                u = await session.get(UserRecord, DEV_USER_ID)
                assert u is not None
                u.plan_tier = "pro"
                u.credit_balance = 50
                await session.commit()

        asyncio.run(_set_pro())

        kit = client.post(
            "/api/brand-kits",
            headers=headers,
            json={"name": "YT Pro Brand", "overrides": {"active_hex": "#A3E635", "font_name": "Anton"}},
        ).json()

        assert (
            client.post(
                "/api/jobs/estimate",
                headers=headers,
                json={"youtube_url": "https://youtu.be/dQw4w9WgXcQ", "template_id": "eclipse_depth"},
            ).json()["multiplier"]
            == 1.0
        )
        assert (
            client.post(
                "/api/jobs/estimate",
                headers=headers,
                json={
                    "youtube_url": "https://youtu.be/dQw4w9WgXcQ",
                    "template_id": "eclipse_depth",
                    "depth_mode": "full_clip",
                },
            ).json()["multiplier"]
            == 1.5
        )
        assert (
            client.post(
                "/api/jobs/estimate",
                headers=headers,
                json={
                    "youtube_url": "https://youtu.be/dQw4w9WgXcQ",
                    "template_id": "eclipse_depth",
                    "include_nle_kit": True,
                },
            ).json()["multiplier"]
            == 2.0
        )

        # POST /api/jobs with youtube_url + brand_kit_id persists everything onto Job row
        r_job = client.post(
            "/api/jobs",
            headers=headers,
            json={
                "youtube_url": "https://youtu.be/dQw4w9WgXcQ",
                "template_id": "eclipse_depth",
                "brand_kit_id": kit["id"],
                "depth_mode": "full_clip",
                "include_nle_kit": True,
            },
        )
        assert r_job.status_code == 200
        job_body = r_job.json()
        assert job_body["template_id"] == "eclipse_depth"
        assert job_body["brand_kit_id"] == kit["id"]
        assert job_body["template_overrides"]["active_hex"] == "#A3E635"
        assert job_body["depth_mode"] == "full_clip"
        assert job_body["include_nle_kit"] is True
        assert job_body["credits_reserved"] == 4

    asyncio.run(reset_db_globals())
