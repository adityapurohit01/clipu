"""Checkpoint 1 tests: On-Demand AI 9:16 Thumbnails (meta/muse-image-2 -> seedream-5-0-flash fallback)."""

from __future__ import annotations

import asyncio
import base64
import json
import uuid
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import get_settings
from backend.database import ClipRecord, JobRecord, get_session_factory, init_db, reset_db_globals
from backend.main import app
from backend.models.base import DEV_USER_ID
from backend.models.saas import UserRecord
from backend.storage.manager import LocalStorageBackend, set_storage_backend_override
from worker.ai_thumbnail import (
    AiThumbnailError,
    AiThumbnailLimitError,
    generate_ai_thumbnail_for_clip,
)
from worker.manifest import ClipManifest, PaneSpec, ShotSpec, VideoDimensions


def _make_jpeg_bytes(w: int = 1080, h: int = 1920, bgr: tuple[int, int, int] = (40, 120, 220)) -> bytes:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = bgr
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    return buf.tobytes()


def test_ai_thumbnail_primary_payload_and_fallback_to_seedream(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
    monkeypatch.setenv("FRONTEND_BASE_URL", "https://clipu.app")
    get_settings.cache_clear()

    clip_dir = tmp_path / "clp_01"
    clip_dir.mkdir(parents=True, exist_ok=True)
    clean_bytes = _make_jpeg_bytes(1080, 1920, (10, 20, 30))
    clean_jpg = clip_dir / "thumbnail_clean.jpg"
    clean_jpg.write_bytes(clean_bytes)

    manifest = ClipManifest(
        clip_id="clp_01",
        job_id="job_01",
        hook_title="Why Startups Fail",
        on_screen_hook="Biggest Founder Trap",
        shots=[ShotSpec(shot_id="s1", start=0.0, end=3.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[280, 0, 1000, 720])})],
        source_video=VideoDimensions(width=1280, height=720, fps=30.0),
    )
    manifest.thumbnail.thumbnail_text = "FOUNDER TRAP"

    returned_b64 = base64.b64encode(_make_jpeg_bytes(720, 1280, (90, 200, 120))).decode("ascii")
    calls: list[dict] = []

    def primary_then_fallback(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        if body["model"] == "meta/muse-image-2":
            return httpx.Response(429, json={"error": "rate_limited"})
        return httpx.Response(
            200,
            json={
                "data": [{"b64_json": returned_b64}],
                "usage": {"cost": 0.018},
            },
        )

    settings = get_settings()
    try:
        res = asyncio.run(
            generate_ai_thumbnail_for_clip(
                manifest=manifest,
                clip_dir=clip_dir,
                settings=settings,
                images_transport=httpx.MockTransport(primary_then_fallback),
            )
        )
        assert len(calls) == 2
        first_req = calls[0]
        assert first_req["url"].endswith("/images")
        assert first_req["headers"].get("x-title") == "Clipu"
        assert first_req["headers"].get("http-referer") == "https://clipu.app"
        assert first_req["body"]["model"] == "meta/muse-image-2"
        assert first_req["body"]["aspect_ratio"] == "9:16"
        assert first_req["body"]["resolution"] == "1K"
        assert first_req["body"]["output_format"] == "jpeg"
        assert first_req["body"]["n"] == 1
        assert first_req["body"]["input_references"][0]["image_url"]["url"].startswith(
            "data:image/jpeg;base64,"
        )
        assert calls[1]["body"]["model"] == "bytedance-seed/seedream-5-0-flash"

        assert res.model_used == "bytedance-seed/seedream-5-0-flash"
        assert res.cost_usd == 0.018
        assert res.ai_generation_count == 1
        assert res.remaining_for_clip == 2
        # thumbnail_clean.jpg must stay 100% untouched
        assert clean_jpg.read_bytes() == clean_bytes
        # Generated AI image normalized to 1080x1920 JPEG
        out_img = cv2.imread(str(res.output_path))
        assert out_img is not None and out_img.shape[:2] == (1920, 1080)
        assert (clip_dir / "thumbnail_text.jpg").exists()

        # Verify timeout also triggers fallback seamlessly
        def primary_timeout(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if body["model"] == "meta/muse-image-2":
                raise httpx.ReadTimeout("timeout", request=request)
            return httpx.Response(200, json={"data": [{"b64_json": returned_b64}], "usage": {"cost": 0.018}})

        res2 = asyncio.run(
            generate_ai_thumbnail_for_clip(
                manifest=manifest,
                clip_dir=clip_dir,
                regenerate=True,
                settings=settings,
                images_transport=httpx.MockTransport(primary_timeout),
            )
        )
        assert res2.ai_generation_count == 2
        assert res2.remaining_for_clip == 1

        # Verify clean user-facing error when both fail
        def both_fail(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, json={"error": "upstream_down"})

        with pytest.raises(AiThumbnailError):
            asyncio.run(
                generate_ai_thumbnail_for_clip(
                    manifest=manifest,
                    clip_dir=clip_dir,
                    regenerate=True,
                    settings=settings,
                    images_transport=httpx.MockTransport(both_fail),
                )
            )
    finally:
        get_settings.cache_clear()


def test_ai_thumbnail_api_cap_3_and_tenant_isolation(
    tmp_path: Path, monkeypatch, auth_headers_factory
) -> None:
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'ai_thumb.db').as_posix()}")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
    monkeypatch.setenv("MAX_AI_THUMBS_PER_CLIP", "3")
    get_settings.cache_clear()
    asyncio.run(reset_db_globals())
    storage_backend = LocalStorageBackend(get_settings())
    set_storage_backend_override(storage_backend)

    # Confirm pipeline.py NEVER invokes AI thumbnails automatically
    pipeline_src = Path("d:/Desktop/clipu/worker/pipeline.py").read_text(encoding="utf-8")
    assert "ai_thumbnail" not in pipeline_src

    try:
        headers_a = auth_headers_factory(user_id=DEV_USER_ID, email="creator@clipu.test")
        other_user = f"usr_{uuid.uuid4().hex[:8]}"
        job_id = f"job_{uuid.uuid4().hex[:8]}"
        clip_id = "clp_01"

        async def _seed() -> None:
            await init_db()
            factory = get_session_factory()
            async with factory() as s:
                if await s.get(UserRecord, DEV_USER_ID) is None:
                    s.add(UserRecord(id=DEV_USER_ID, email="creator@clipu.test", plan_tier="creator", credit_balance=50))
                if await s.get(UserRecord, other_user) is None:
                    s.add(UserRecord(id=other_user, email="other@clipu.test", plan_tier="creator", credit_balance=50))

                clip_dir = tmp_path / "storage" / "jobs" / job_id / "clips" / clip_id
                clip_dir.mkdir(parents=True, exist_ok=True)
                clean_jpg = clip_dir / "thumbnail_clean.jpg"
                clean_jpg.write_bytes(_make_jpeg_bytes(1080, 1920))
                rendered = clip_dir / "rendered.mp4"
                rendered.write_bytes(b"mp4")

                m = ClipManifest(
                    clip_id=clip_id,
                    job_id=job_id,
                    hook_title="Test Cover",
                    shots=[ShotSpec(shot_id="s1", start=0.0, end=2.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[280, 0, 1000, 720])})],
                    source_video=VideoDimensions(width=1280, height=720, fps=30.0),
                )
                m.thumbnail.thumbnail_text = "TEST COVER"
                m.thumbnail.ai_generation_count = 2  # already generated 2
                m_path = clip_dir / "manifest.json"
                m.save(m_path)

                s.add(JobRecord(id=job_id, user_id=DEV_USER_ID, status="completed", stage="completed", progress=100, source_type="upload", source_value="x.mp4"))
                s.add(
                    ClipRecord(
                        job_id=job_id,
                        clip_id=clip_id,
                        virality_score=85,
                        hook_title="Test Cover",
                        social_caption="Caption",
                        virality_reason="Good",
                        duration_sec=2.0,
                        manifest_path=str(m_path),
                        source_clip_path=str(rendered),
                        rendered_path=str(rendered),
                    )
                )
                await s.commit()

        asyncio.run(_seed())

        # Mock OpenRouter /images transport without interfering with Supabase JWKS httpx.AsyncClient
        fake_b64 = base64.b64encode(_make_jpeg_bytes(1080, 1920, (200, 80, 40))).decode("ascii")
        real_gen = generate_ai_thumbnail_for_clip

        async def _mock_gen(**kwargs):
            kwargs["images_transport"] = httpx.MockTransport(
                lambda _req: httpx.Response(200, json={"data": [{"b64_json": fake_b64}], "usage": {"cost": 0.01}})
            )
            return await real_gen(**kwargs)

        monkeypatch.setattr("backend.routes.generate_ai_thumbnail_for_clip", _mock_gen)

        with TestClient(app) as client:
            # 3rd generation succeeds (2 -> 3)
            ok_res = client.post(
                f"/api/jobs/{job_id}/clips/{clip_id}/thumbnail/ai",
                headers=headers_a,
                json={"style_hint": "High contrast studio lighting"},
            )
            assert ok_res.status_code == 200, ok_res.text
            data = ok_res.json()
            assert data["model_used"] == "meta/muse-image-2"
            assert data["ai_generation_count"] == 3
            assert data["remaining_for_clip"] == 0

            # Serving generated AI variant works
            get_ai = client.get(data["image_url"], headers=headers_a)
            assert get_ai.status_code == 200

            # 4th generation hits MAX_AI_THUMBS_PER_CLIP=3 -> HTTP 429
            cap_res = client.post(
                f"/api/jobs/{job_id}/clips/{clip_id}/thumbnail/ai",
                headers=headers_a,
                json={},
            )
            assert cap_res.status_code == 429

            # Another tenant receives 404
            headers_b = auth_headers_factory(user_id=other_user, email="other@clipu.test")
            iso_res = client.post(
                f"/api/jobs/{job_id}/clips/{clip_id}/thumbnail/ai",
                headers=headers_b,
                json={},
            )
            assert iso_res.status_code == 404
    finally:
        set_storage_backend_override(None)
        asyncio.run(reset_db_globals())
        get_settings.cache_clear()
