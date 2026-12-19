"""Tests for browser-safe signed media URLs, expiry/tampering guards, tenant isolation, and billing endpoints."""

from __future__ import annotations

import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import get_settings
from backend.database import ClipRecord, JobRecord, get_session_factory, init_db, reset_db_globals
from backend.main import create_app
from backend.models.base import DEV_USER_ID
from backend.models.saas import UserRecord
from backend.storage.manager import sign_local_media_url
from worker.manifest import (
    ClipManifest,
    PaneSpec,
    ShotSpec,
    ThumbnailCandidate,
    ThumbnailConfig,
    VideoDimensions,
)


def _make_mp4(path: Path, dur: float = 2.0) -> Path:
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
            f"color=c=0x1e293b:s=360x640:r=15:d={dur}",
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


async def _seed_user_job_clip(
    tmp_path: Path,
    *,
    job_id: str = "job_media_1",
    clip_id: str = "clp_01",
    user_id: str = DEV_USER_ID,
    email: str = "owner@clipu.test",
    assets_expired: bool = False,
) -> None:
    clip_dir = tmp_path / "storage" / "jobs" / job_id / "clips" / clip_id
    mp4 = _make_mp4(clip_dir / "rendered.mp4", dur=2.0)
    src = _make_mp4(clip_dir / "source_clip.mp4", dur=2.0)

    thumb_text = clip_dir / "thumbnail_text.jpg"
    thumb_clean = clip_dir / "thumbnail_clean.jpg"
    cand1 = clip_dir / "thumb_candidate_1.jpg"
    img = np.full((1920, 1080, 3), 210, dtype=np.uint8)
    cv2.imwrite(str(thumb_text), img)
    cv2.imwrite(str(thumb_clean), img)
    cv2.imwrite(str(cand1), img)

    manifest = ClipManifest(
        clip_id=clip_id,
        job_id=job_id,
        hook_title="Signed URL Hook",
        on_screen_hook="Signed Hook Line",
        yt_shorts_title="Signed Shorts #Shorts",
        one_line_caption="Signed URL caption test.",
        source_video=VideoDimensions(width=360, height=640, fps=15.0),
        shots=[
            ShotSpec(
                shot_id="s1",
                start=0.0,
                end=2.0,
                layout="TRACK",
                panes={"main": PaneSpec(crop_box=[0, 0, 360, 640])},
            )
        ],
        thumbnail=ThumbnailConfig(
            active_candidate_index=1,
            show_text_overlay=True,
            thumbnail_text="TEST HOOK",
            clean_path=str(thumb_clean),
            rendered_path=str(thumb_text),
            candidates=[
                ThumbnailCandidate(index=1, path=str(cand1), timestamp_sec=1.0, score=0.9)
            ],
        ),
    )
    m_path = clip_dir / "manifest.json"
    manifest.save(m_path)

    factory = get_session_factory()
    async with factory() as session:
        if not await session.get(UserRecord, user_id):
            session.add(UserRecord(id=user_id, email=email, credit_balance=30))
            await session.flush()
        session.add(
            JobRecord(
                id=job_id,
                user_id=user_id,
                source_type="upload",
                source_value=str(src),
                status="COMPLETED",
                stage="completed",
                progress=1.0,
                expires_at=(
                    datetime.now(timezone.utc) - timedelta(days=1)
                    if assets_expired
                    else datetime.now(timezone.utc) + timedelta(days=7)
                ),
                assets_expired=assets_expired,
            )
        )
        session.add(
            ClipRecord(
                job_id=job_id,
                clip_id=clip_id,
                hook_title="Signed URL Hook",
                social_caption="Signed URL caption test.",
                manifest_path=str(m_path),
                source_clip_path=str(src),
                rendered_path=str(mp4),
            )
        )
        await session.commit()


def _replace_query_param(url: str, key: str, value: str) -> str:
    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    qs[key] = [value]
    return urlunparse(parsed._replace(query=urlencode(qs, doseq=True)))


@pytest.mark.asyncio
async def test_signed_media_urls_load_without_bearer_and_support_range(
    tmp_path, monkeypatch, auth_headers_factory
):
    await reset_db_globals()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'media1.db').as_posix()}")
    monkeypatch.setenv("MEDIA_SIGNING_SECRET", "clipu-test-signing-secret-123")
    owner_headers = auth_headers_factory(user_id=DEV_USER_ID, email="owner@clipu.test")
    await init_db()
    await _seed_user_job_clip(tmp_path)

    app = create_app()
    with TestClient(app) as client:
        job_res = client.get("/api/jobs/job_media_1", headers=owner_headers)
        assert job_res.status_code == 200
        clip_from_job = job_res.json()["clips"][0]
        assert "sig=" in clip_from_job["video_url"]
        assert "sig=" in clip_from_job["thumb_text_url"]
        assert "sig=" in clip_from_job["thumb_clean_url"]
        assert "sig=" in clip_from_job["preview_source_url"]

        clip_res = client.get("/api/clips/job_media_1:clp_01", headers=owner_headers)
        assert clip_res.status_code == 200
        clip_detail = clip_res.json()
        assert "sig=" in clip_detail["video_url"]
        assert "sig=" in clip_detail["preview_source_url"]

        signed_res = client.get("/api/clips/job_media_1:clp_01/signed-urls", headers=owner_headers)
        assert signed_res.status_code == 200
        signed = signed_res.json()
        assert "sig=" in signed["video_url"]
        assert "sig=" in signed["thumb_text_url"]
        assert "sig=" in signed["thumb_clean_url"]
        assert "sig=" in signed["source_url"]

        # Load video & thumbnails WITHOUT Authorization header (browser <video>/<img>)
        v_res = client.get(signed["video_url"])
        assert v_res.status_code == 200
        assert len(v_res.content) > 1000

        range_res = client.get(signed["video_url"], headers={"Range": "bytes=0-511"})
        assert range_res.status_code in (200, 206)

        t1 = client.get(signed["thumb_text_url"])
        assert t1.status_code == 200
        assert t1.headers["content-type"].startswith("image/")

        t2 = client.get(signed["thumb_clean_url"])
        assert t2.status_code == 200
        assert t2.headers["content-type"].startswith("image/")

    await reset_db_globals()


@pytest.mark.asyncio
async def test_signed_media_rejects_tampered_and_expired_urls_and_expired_jobs(
    tmp_path, monkeypatch, auth_headers_factory
):
    await reset_db_globals()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'media2.db').as_posix()}")
    monkeypatch.setenv("MEDIA_SIGNING_SECRET", "clipu-test-signing-secret-123")
    owner_headers = auth_headers_factory(user_id=DEV_USER_ID, email="owner@clipu.test")
    await init_db()
    await _seed_user_job_clip(tmp_path, job_id="job_live", assets_expired=False)
    await _seed_user_job_clip(tmp_path, job_id="job_old", assets_expired=True)

    app = create_app()
    with TestClient(app) as client:
        signed = client.get("/api/clips/job_live:clp_01/signed-urls", headers=owner_headers).json()
        video_url = signed["video_url"]

        tampered = _replace_query_param(video_url, "sig", "deadbeef00000000")
        assert client.get(tampered).status_code == 403

        expired_sig = _replace_query_param(video_url, "exp", str(int(time.time()) - 10))
        assert client.get(expired_sig).status_code == 403

        # Expired job assets return 410 Gone on both /signed-urls and signed local media route
        old_signed_res = client.get("/api/clips/job_old:clp_01/signed-urls", headers=owner_headers)
        assert old_signed_res.status_code == 410
        signed_old_media = sign_local_media_url(
            "job_old:clp_01",
            "video",
            "clipu-test-signing-secret-123",
        )
        assert client.get(signed_old_media).status_code == 410
        assert client.get("/api/clips/job_old:clp_01/bundle", headers=owner_headers).status_code == 410

    await reset_db_globals()


@pytest.mark.asyncio
async def test_cross_tenant_isolation_returns_404_and_billing_endpoints_work(
    tmp_path, monkeypatch, auth_headers_factory, make_test_jwt
):
    await reset_db_globals()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'media3.db').as_posix()}")
    monkeypatch.setenv("MEDIA_SIGNING_SECRET", "clipu-test-signing-secret-123")
    user_a_headers = auth_headers_factory(user_id="user-a-uuid", email="a@clipu.test")
    user_b_headers = {"Authorization": f"Bearer {make_test_jwt(user_id='user-b-uuid', email='b@clipu.test')}"}
    await init_db()
    await _seed_user_job_clip(tmp_path, job_id="job_tenant_a", user_id="user-a-uuid", email="a@clipu.test")

    app = create_app()
    with TestClient(app) as client:
        # User B must receive 404 on every User A route
        assert client.get("/api/jobs/job_tenant_a", headers=user_b_headers).status_code == 404
        assert client.get("/api/clips/job_tenant_a:clp_01", headers=user_b_headers).status_code == 404
        assert client.get("/api/clips/job_tenant_a:clp_01/signed-urls", headers=user_b_headers).status_code == 404
        assert client.get("/api/clips/job_tenant_a:clp_01/download?asset=video", headers=user_b_headers).status_code == 404
        assert client.get("/api/clips/job_tenant_a:clp_01/bundle", headers=user_b_headers).status_code == 404

        # Auth + billing routes verify shapes and INR/USD prices
        me = client.get("/api/auth/me", headers=user_a_headers)
        assert me.status_code == 200
        assert me.json()["user"]["credit_balance"] == 30

        bal = client.get("/api/billing/balance", headers=user_a_headers)
        assert bal.status_code == 200
        assert bal.json()["credit_balance"] == 30

        plans = client.get("/api/billing/plans")
        assert plans.status_code == 200
        packs = plans.json()
        assert len(packs) == 4
        assert {"micro_99", "starter_100", "creator_350", "pro_1000"}.issubset(
            {p.get("code") for p in packs}
        )
        assert all(p.get("display_price") and p.get("display_price_inr") for p in packs)

        ledger = client.get("/api/billing/ledger", headers=user_a_headers)
        assert ledger.status_code == 200
        assert isinstance(ledger.json(), list)

    await reset_db_globals()
