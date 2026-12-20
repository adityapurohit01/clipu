"""Comprehensive SaaS platform verification tests for Clipu (Sections 1-6 + Section 8)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import httpx
import jwt
import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.auth.supabase_auth import clear_jwks_cache, ensure_user_provisioned, set_jwks_transport
from backend.billing.credits import calculate_credit_cost, recover_orphaned_jobs, refund_job_credits, reserve_job_credits
from backend.billing.payments import MOCK_WEBHOOK_SECRET, sign_standard_webhook
from backend.config import Settings, get_settings, validate_runtime_security
from backend.database import ClipRecord, JobRecord, get_session_factory, init_db, reset_db_globals
from backend.job_runner import LocalSequentialJobRunner
from backend.main import create_app
from backend.models.base import DEV_USER_ID, SIGNUP_BONUS_CREDITS
from backend.models.saas import CreditTransactionRecord, PaymentOrderRecord, UserRecord
from backend.storage.cleanup import sweep_expired_job_assets
from backend.storage.manager import R2StorageBackend, set_storage_backend_override
from worker.ingest import probe_media
from worker.manifest import CaptionWord, CaptionsConfig, ClipManifest, PaneSpec, ShotSpec, VideoDimensions
from worker.renderer import render_clip_from_manifest


def _generate_rsa_jwk_pair(kid: str = "key-1"):
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub_jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(priv.public_key()))
    pub_jwk["kid"] = kid
    pub_jwk["alg"] = "RS256"
    pub_jwk["use"] = "sig"
    return priv, pub_jwk


def _make_jwt(
    priv_key,
    sub: str,
    email: str,
    kid: str = "key-1",
    aud: str = "authenticated",
    iss: str = "https://example.supabase.co/auth/v1",
) -> str:
    now = int(time.time())
    return jwt.encode(
        {
            "sub": sub,
            "email": email,
            "user_metadata": {"full_name": email.split("@")[0].title()},
            "iat": now,
            "exp": now + 3600,
            "aud": aud,
            "iss": iss,
        },
        priv_key,
        algorithm="RS256",
        headers={"kid": kid},
    )


def _make_tiny_mp4(path: Path, dur: float = 4.0) -> Path:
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
            f"testsrc2=size=640x360:rate=15:duration={dur}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=44100:duration={dur}",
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


def _make_tiny_jpg(path: Path, color_bgr: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.zeros((1920, 1080, 3), dtype=np.uint8)
    img[:] = color_bgr
    cv2.imwrite(str(path), img)
    return path


@pytest.mark.asyncio
async def test_auth_migration_jwks_tenant_isolation_and_prod_security(tmp_path, monkeypatch):
    # 1. Production security guardrails must fail closed on unsafe dev flags
    with pytest.raises(RuntimeError, match="DEV_AUTH_BYPASS"):
        validate_runtime_security(Settings(APP_ENV="production", DEV_AUTH_BYPASS=True, PAYMENT_PROVIDER="dodo"))
    with pytest.raises(RuntimeError, match="PAYMENT_PROVIDER=mock"):
        validate_runtime_security(Settings(APP_ENV="production", DEV_AUTH_BYPASS=False, PAYMENT_PROVIDER="mock"))

    # 2. Legacy SQLite clipforge.db migration backfills user_id safely without crashing on NOT NULL/FK
    db_file = tmp_path / "legacy_clipforge.db"
    conn = sqlite3.connect(db_file)
    conn.executescript(
        """
        CREATE TABLE jobs (
            id VARCHAR(64) PRIMARY KEY,
            source_type VARCHAR(16) NOT NULL,
            source_value TEXT NOT NULL,
            original_filename VARCHAR(255),
            status VARCHAR(24) NOT NULL DEFAULT 'completed',
            stage VARCHAR(48) NOT NULL DEFAULT 'completed',
            progress INTEGER NOT NULL DEFAULT 100,
            message TEXT NOT NULL DEFAULT 'Done',
            error TEXT,
            target_clips INTEGER NOT NULL DEFAULT 6,
            created_at DATETIME,
            updated_at DATETIME
        );
        INSERT INTO jobs (id, source_type, source_value, status) VALUES ('job_old_01', 'upload', 'old.mp4', 'completed');
        CREATE TABLE clips (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id VARCHAR(64) NOT NULL,
            clip_id VARCHAR(64) NOT NULL,
            virality_score INTEGER NOT NULL DEFAULT 50,
            virality_reason TEXT NOT NULL DEFAULT '',
            hook_title VARCHAR(255) NOT NULL DEFAULT '',
            social_caption TEXT NOT NULL DEFAULT '',
            manifest_path TEXT NOT NULL,
            source_clip_path TEXT NOT NULL,
            rendered_path TEXT NOT NULL,
            render_version INTEGER NOT NULL DEFAULT 1,
            created_at DATETIME
        );
        """
    )
    conn.commit()
    conn.close()

    await reset_db_globals()
    clear_jwks_cache()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("DEV_AUTH_BYPASS", "false")
    monkeypatch.setenv("PAYMENT_PROVIDER", "mock")
    monkeypatch.setenv("SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("ENABLE_LEGACY_AUTOPILOT", "false")
    get_settings.cache_clear()

    await init_db()
    factory = get_session_factory()
    async with factory() as session:
        migrated_job = await session.get(JobRecord, "job_old_01")
        assert migrated_job is not None
        assert migrated_job.user_id == DEV_USER_ID

    # 3. Mocked JWKS + concurrent auto-provisioning grants 30 signup credits exactly once
    priv_key, jwk_pub = _generate_rsa_jwk_pair(kid="kid-test-1")
    jwks_calls = 0

    async def jwks_handler(request: httpx.Request) -> httpx.Response:
        nonlocal jwks_calls
        jwks_calls += 1
        assert request.url.path == "/auth/v1/.well-known/jwks.json"
        return httpx.Response(200, json={"keys": [jwk_pub]})

    set_jwks_transport(httpx.MockTransport(jwks_handler))

    # Concurrent calls for brand-new User A
    user_a_id = "11111111-1111-4111-8111-111111111111"
    user_b_id = "22222222-2222-4222-8222-222222222222"
    u_res = await asyncio.gather(
        ensure_user_provisioned(user_a_id, "alice@example.com", "Alice"),
        ensure_user_provisioned(user_a_id, "alice@example.com", "Alice"),
        ensure_user_provisioned(user_a_id, "alice@example.com", "Alice"),
    )
    assert all(u.credit_balance == SIGNUP_BONUS_CREDITS for u in u_res)

    async with factory() as session:
        txs = (
            await session.execute(
                select(CreditTransactionRecord).where(CreditTransactionRecord.user_id == user_a_id)
            )
        ).scalars().all()
        assert len(txs) == 1
        assert txs[0].delta == 30 and txs[0].reason == "signup_bonus"

    # Seed a job & clip owned by User A
    clip_dir = (tmp_path / "storage" / "jobs" / "job_a1" / "clips" / "clp_01")
    clip_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = _make_tiny_mp4(clip_dir / "rendered.mp4", dur=3.0)
    src_path = _make_tiny_mp4(clip_dir / "source_clip.mp4", dur=3.0)
    _make_tiny_jpg(clip_dir / "thumbnail_text.jpg", (20, 40, 200))
    _make_tiny_jpg(clip_dir / "thumbnail_clean.jpg", (40, 200, 20))
    manifest = ClipManifest(
        clip_id="clp_01",
        job_id="job_a1",
        hook_title="Alice Viral Hook",
        yt_shorts_title="Alice Shorts Title",
        one_line_caption="Alice caption",
        source_video=VideoDimensions(width=640, height=360, fps=15.0),
        shots=[ShotSpec(shot_id="s1", start=0.0, end=3.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[200, 0, 402, 360])})],
    )
    manifest_path = clip_dir / "manifest.json"
    manifest.save(manifest_path)

    async with factory() as session:
        session.add(
            JobRecord(
                id="job_a1",
                user_id=user_a_id,
                source_type="upload",
                source_value=str(src_path),
                status="completed",
                stage="completed",
                progress=100,
                credits_reserved=2,
            )
        )
        session.add(
            ClipRecord(
                job_id="job_a1",
                clip_id="clp_01",
                virality_score=88,
                hook_title="Alice Viral Hook",
                social_caption="Alice caption",
                manifest_path=str(manifest_path),
                source_clip_path=str(src_path),
                rendered_path=str(mp4_path),
            )
        )
        await session.commit()

    token_a = _make_jwt(priv_key, user_a_id, "alice@example.com", kid="kid-test-1")
    token_b = _make_jwt(priv_key, user_b_id, "bob@example.com", kid="kid-test-1")

    app = create_app()
    with TestClient(app) as client:
        # Unauthenticated request rejected (DEV_AUTH_BYPASS=false)
        assert client.get("/api/billing/me").status_code == 401

        # Legacy autopilot disabled returns 404
        assert client.get("/api/autopilot/config", headers={"Authorization": f"Bearer {token_a}"}).status_code == 404

        # Owner User A sees job + clip + JWKS cached cleanly
        res_a = client.get("/api/jobs/job_a1", headers={"Authorization": f"Bearer {token_a}"})
        assert res_a.status_code == 200
        assert res_a.json()["id"] == "job_a1"

        # User B gets auto-provisioned with 30 credits and gets 404 across every User A resource
        res_b_me = client.get("/api/billing/me", headers={"Authorization": f"Bearer {token_b}"})
        assert res_b_me.status_code == 200
        assert res_b_me.json()["user"]["credit_balance"] == 30

        b_headers = {"Authorization": f"Bearer {token_b}"}
        assert client.get("/api/jobs/job_a1", headers=b_headers).status_code == 404
        assert client.get("/api/clips/job_a1:clp_01", headers=b_headers).status_code == 404
        assert client.get("/api/clips/job_a1:clp_01/download?asset=video", headers=b_headers).status_code == 404
        assert client.get("/api/clips/job_a1:clp_01/bundle", headers=b_headers).status_code == 404
        assert client.post("/api/clips/clp_01/rerender?job_id=job_a1", headers=b_headers).status_code == 404
        assert client.get("/api/jobs/job_a1/clips/clp_01/video", headers=b_headers).status_code == 404
        assert jwks_calls == 1

    set_jwks_transport(None)
    clear_jwks_cache()
    await reset_db_globals()
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_atomic_credits_anti_toctou_refunds_and_orphan_recovery(tmp_path, monkeypatch):
    await reset_db_globals()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'credits.db').as_posix()}")
    monkeypatch.setenv("DEV_AUTH_BYPASS", "true")
    monkeypatch.setenv("PAYMENT_PROVIDER", "mock")
    get_settings.cache_clear()
    await init_db()

    # 1. Estimate pricing (ceil(61/60) == 2) & live stream rejection
    import backend.routes as routes_mod

    async def probe_vod(url: str, settings=None):
        if "live" in url:
            from fastapi import HTTPException

            raise HTTPException(status_code=400, detail="Active live streams are not supported.")
        return {"duration_sec": 400.0, "title": "Server Verified 400s Video"}

    monkeypatch.setattr(routes_mod, "inspect_youtube_url", probe_vod)

    assert calculate_credit_cost(60.0) == 1
    assert calculate_credit_cost(61.0) == 2
    assert calculate_credit_cost(400.0) == 7

    app = create_app()
    with TestClient(app) as client:
        est = client.post("/api/jobs/estimate", json={"url": "https://youtu.be/test61"})
        assert est.status_code == 200
        assert est.json()["estimated_credits"] == 7  # ceil(400/60)
        assert est.json()["will_watermark"] is True

        live_est = client.post("/api/jobs/estimate", json={"url": "https://youtu.be/live_stream"})
        assert live_est.status_code == 400

        # Anti-TOCTOU: forged low client duration / credit fields ignored; server probes 400s -> debits 7 credits
        create_res = client.post(
            "/api/jobs/url",
            json={
                "url": "https://youtu.be/test400",
                "target_clips": 2,
                "estimated_credits": 1,
                "source_duration_sec": 10.0,
            },
        )
        assert create_res.status_code == 200
        created = create_res.json()
        assert created["credits_reserved"] == 7

        me_after = client.get("/api/billing/me").json()
        assert me_after["user"]["credit_balance"] == 23  # 30 - 7

    # 2. Concurrent atomic debit cannot drive credit_balance < 0 (excess raises HTTP 402)
    factory = get_session_factory()
    async with factory() as session:
        session.add(UserRecord(id="u_conc", email="conc@clipu.local", plan_tier="pro", credit_balance=5))
        await session.flush()
        for i in range(4):
            session.add(JobRecord(id=f"j_conc_{i}", user_id="u_conc", source_type="url", source_value="u", credits_reserved=0, status="completed"))
        await session.commit()

    results = await asyncio.gather(
        *(reserve_job_credits("u_conc", f"j_conc_{i}", 2) for i in range(4)),
        return_exceptions=True,
    )
    successes = [r for r in results if isinstance(r, int)]
    failures = [r for r in results if not isinstance(r, int)]
    assert len(successes) == 2
    assert len(failures) == 2
    assert all(getattr(e, "status_code", None) == 402 for e in failures)
    async with factory() as session:
        u_conc = await session.get(UserRecord, "u_conc")
        assert u_conc is not None and u_conc.credit_balance == 1

    # 3. Pipeline crash AND 0-clip completion trigger exactly one idempotent refund
    import backend.job_runner as jr_mod

    runner = LocalSequentialJobRunner()
    async with factory() as session:
        session.add(JobRecord(id="j_zero", user_id="u_conc", source_type="url", source_value="u", credits_reserved=4, status="queued"))
        session.add(JobRecord(id="j_crash", user_id="u_conc", source_type="url", source_value="u", credits_reserved=3, status="queued"))
        await session.commit()

    async def fake_pipeline_zero(**kwargs):
        from worker.ingest import MediaMetadata
        from worker.transcribe import TranscriptResult

        return (
            MediaMetadata(width=1920, height=1080, fps=30.0, duration=60.0, has_audio=True, video_codec="h264"),
            TranscriptResult(words=[], segments=[], energy_timeline=[], peak_seconds=[], duration=60.0, language="en"),
            [],
            0.0,
        )

    monkeypatch.setattr(jr_mod, "run_full_pipeline", fake_pipeline_zero)
    await runner._execute_job("j_zero")
    assert await refund_job_credits("j_zero") is False  # Already refunded cleanly; never double-refund

    async with factory() as session:
        u_conc = await session.get(UserRecord, "u_conc")
        j_zero = await session.get(JobRecord, "j_zero")
        assert u_conc is not None and u_conc.credit_balance == 5  # 1 + 4 refunded
        assert j_zero is not None and j_zero.status == "failed" and j_zero.credits_refunded is True

    # Real _worker_loop crash refund on j_crash
    async def fake_pipeline_crash(**kwargs):
        raise RuntimeError("Simulated pipeline crash")

    monkeypatch.setattr(jr_mod, "run_full_pipeline", fake_pipeline_crash)
    await runner.start()
    try:
        await runner.enqueue("j_crash")
        await asyncio.wait_for(runner._queue.join(), timeout=5.0)
    finally:
        await runner.stop()
    assert await refund_job_credits("j_crash") is False
    async with factory() as session:
        u_conc = await session.get(UserRecord, "u_conc")
        j_crash = await session.get(JobRecord, "j_crash")
        assert u_conc is not None and u_conc.credit_balance == 8  # 5 + 3 refunded
        assert j_crash is not None and j_crash.status == "failed" and j_crash.credits_refunded is True

    # 4. Startup orphan recovery marks stuck processing job FAILED & refunds once
    async with factory() as session:
        session.add(JobRecord(id="j_orphan", user_id="u_conc", source_type="url", source_value="u", credits_reserved=6, status="processing"))
        await session.commit()

    recovered = await recover_orphaned_jobs()
    assert "j_orphan" in recovered
    async with factory() as session:
        orphan = await session.get(JobRecord, "j_orphan")
        u_conc = await session.get(UserRecord, "u_conc")
        assert orphan is not None and orphan.status == "failed" and "restart" in (orphan.error or "").lower()
        assert u_conc is not None and u_conc.credit_balance == 14  # 8 + 6 refunded

    await reset_db_globals()
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_dodo_webhook_security_and_replay_idempotency(tmp_path, monkeypatch):
    await reset_db_globals()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'pay.db').as_posix()}")
    monkeypatch.setenv("DEV_AUTH_BYPASS", "true")
    monkeypatch.setenv("PAYMENT_PROVIDER", "dodo")
    monkeypatch.setenv("DODO_PAYMENTS_API_KEY", "test_dodo_key")
    monkeypatch.setenv("DODO_PAYMENTS_WEBHOOK_KEY", MOCK_WEBHOOK_SECRET)
    monkeypatch.setenv("DODO_PRODUCT_MAP", json.dumps({"creator_350": "pdt_creator_350"}))
    get_settings.cache_clear()
    await init_db()

    app = create_app()
    with TestClient(app) as client:
        # Insert pending order directly or via mocked checkout
        factory = get_session_factory()
        async with factory() as session:
            session.add(
                PaymentOrderRecord(
                    id="ord_dodo_1",
                    user_id=DEV_USER_ID,
                    provider="dodo",
                    pack_code="creator_350",
                    amount_minor=2400,
                    currency="USD",
                    credits_granted=350,
                    status="PENDING",
                )
            )
            await session.commit()

        payload = {
            "type": "payment.succeeded",
            "data": {
                "payment_id": "pay_dodo_unique_99",
                "total_amount": 2400,
                "currency": "USD",
                "metadata": {
                    "order_id": "ord_dodo_1",
                    "user_id": DEV_USER_ID,
                    "pack_code": "creator_350",
                },
            },
        }
        raw_bytes = json.dumps(payload).encode("utf-8")
        now_ts = int(time.time())

        # Invalid signature -> 400
        bad_sig = client.post(
            "/api/billing/webhooks/dodo",
            content=raw_bytes,
            headers={
                "webhook-id": "msg_bad_1",
                "webhook-timestamp": str(now_ts),
                "webhook-signature": "v1,AAAAAAAAAAAAAAAAAAAAAAAAAAA=",
            },
        )
        assert bad_sig.status_code == 400

        # Expired timestamp (> 5 min old) -> 400
        stale_ts = now_ts - 400
        stale_sig = sign_standard_webhook("msg_stale", stale_ts, raw_bytes, MOCK_WEBHOOK_SECRET)
        bad_replay = client.post(
            "/api/billing/webhooks/dodo",
            content=raw_bytes,
            headers={
                "webhook-id": "msg_stale",
                "webhook-timestamp": str(stale_ts),
                "webhook-signature": stale_sig,
            },
        )
        assert bad_replay.status_code == 400

        # Valid signed webhook -> grants +350 credits & upgrades free -> creator
        valid_sig = sign_standard_webhook("msg_ok_1", now_ts, raw_bytes, MOCK_WEBHOOK_SECRET)
        headers_ok = {
            "webhook-id": "msg_ok_1",
            "webhook-timestamp": str(now_ts),
            "webhook-signature": valid_sig,
        }
        r_ok = client.post("/api/billing/webhooks/dodo", content=raw_bytes, headers=headers_ok)
        assert r_ok.status_code == 200
        assert r_ok.json()["already_processed"] is False
        assert r_ok.json()["credits_granted"] == 350
        assert r_ok.json()["plan_tier"] == "creator"

        # Replay exact webhook -> idempotent, NO double credits
        r_dup = client.post("/api/billing/webhooks/dodo", content=raw_bytes, headers=headers_ok)
        assert r_dup.status_code == 200
        assert r_dup.json()["already_processed"] is True

        me = client.get("/api/billing/me").json()
        assert me["user"]["credit_balance"] == 380  # 30 signup + 350 pack
        assert me["user"]["plan_tier"] == "creator"

    await reset_db_globals()
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_tier_guardrails_and_single_pass_ass_watermark_render(tmp_path, monkeypatch):
    await reset_db_globals()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'tier.db').as_posix()}")
    monkeypatch.setenv("DEV_AUTH_BYPASS", "true")
    monkeypatch.setenv("ASSETS_FONTS_DIR", str(Path("./assets/fonts").resolve()))
    get_settings.cache_clear()
    await init_db()

    import backend.routes as routes_mod

    async def probe_16_min(url: str, settings=None):
        return {"duration_sec": 16 * 60.0, "title": "16 Min Podcast"}

    monkeypatch.setattr(routes_mod, "inspect_youtube_url", probe_16_min)

    app = create_app()
    with TestClient(app) as client:
        # Free tier rejects > 15 min video
        over_res = client.post("/api/jobs/url", json={"url": "https://youtu.be/long16"})
        assert over_res.status_code == 400
        assert "15 minutes" in over_res.json()["detail"]

        # Upgrade dev user to paid creator with 100 credits -> allows 16 min & clean HD
        factory = get_session_factory()
        async with factory() as session:
            u = await session.get(UserRecord, DEV_USER_ID)
            assert u is not None
            u.plan_tier = "creator"
            u.credit_balance = 100
            await session.commit()

        paid_res = client.post("/api/jobs/url", json={"url": "https://youtu.be/long16"})
        assert paid_res.status_code == 200
        assert paid_res.json()["is_watermarked"] is False

    # Render real 4s MP4 with watermark=True (Free) vs watermark=False (Paid) using single-pass ASS
    src_mp4 = _make_tiny_mp4(tmp_path / "src.mp4", dur=4.0)
    common_shots = [ShotSpec(shot_id="s1", start=0.0, end=4.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[200, 0, 402, 360])})]

    m_free = ClipManifest(
        clip_id="clp_free",
        job_id="job_wm",
        watermark=True,
        show_hook_banner=False,
        source_video=VideoDimensions(width=640, height=360, fps=15.0),
        shots=common_shots,
        captions=CaptionsConfig(enabled=False, words=[CaptionWord(id="w1", word="Hi", start=0.1, end=0.5)]),
    )
    m_paid = m_free.model_copy(deep=True)
    m_paid.clip_id = "clp_paid"
    m_paid.watermark = False

    free_dir = tmp_path / "free_dir"
    paid_dir = tmp_path / "paid_dir"
    free_dir.mkdir(parents=True, exist_ok=True)
    paid_dir.mkdir(parents=True, exist_ok=True)
    out_free = free_dir / "rendered.mp4"
    out_paid = paid_dir / "rendered.mp4"
    settings = get_settings()
    render_clip_from_manifest(m_free, src_mp4, out_free, settings=settings, generate_thumbnails=False)
    render_clip_from_manifest(m_paid, src_mp4, out_paid, settings=settings, generate_thumbnails=False)

    ass_text = (free_dir / "clip.ass").read_text(encoding="utf-8")
    assert "Made with Clipu" not in ass_text
    assert "Style: Watermark" not in ass_text
    paid_ass_text = (paid_dir / "clip.ass").read_text(encoding="utf-8")
    assert "Made with Clipu" not in paid_ass_text

    # Compare pixel region around single PNG top-left safe-zone watermark (x=48, y=130, 172x54) on frame 30
    def _read_mid_frame(video_path: Path) -> np.ndarray:
        cap = cv2.VideoCapture(str(video_path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
        ok, frame = cap.read()
        cap.release()
        assert ok
        return frame

    fr_free = _read_mid_frame(out_free)
    fr_paid = _read_mid_frame(out_paid)
    roi_diff = np.abs(fr_free[120:200, 35:235].astype(np.int16) - fr_paid[120:200, 35:235].astype(np.int16))
    assert np.sum(np.max(roi_diff, axis=2) > 10) > 150  # Visible PNG watermark badge present on Free only

    # Verify faststart (moov atom before mdat), yuv420p, 48kHz AAC, <= 180s
    raw_head = out_paid.read_bytes()[:65536]
    assert raw_head.find(b"moov") != -1 and raw_head.find(b"moov") < raw_head.find(b"mdat")
    meta = probe_media(out_paid)
    assert meta.duration <= 180.0
    assert meta.width == 1080 and meta.height == 1920

    ffp = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(out_paid)],
        text=True,
    )
    streams = json.loads(ffp)["streams"]
    v_stream = next(s for s in streams if s["codec_type"] == "video")
    a_stream = next(s for s in streams if s["codec_type"] == "audio")
    assert v_stream["pix_fmt"] == "yuv420p"
    assert a_stream["codec_name"] == "aac"
    assert int(a_stream["sample_rate"]) == 48000

    await reset_db_globals()
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_local_hmac_urls_mocked_r2_zip_kit_and_expiry_cleanup(tmp_path, monkeypatch):
    await reset_db_globals()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'store.db').as_posix()}")
    monkeypatch.setenv("DEV_AUTH_BYPASS", "true")
    monkeypatch.setenv("MEDIA_SIGNING_SECRET", "unit-test-hmac-secret")
    get_settings.cache_clear()
    await init_db()

    clip_dir = tmp_path / "storage" / "jobs" / "job_kit" / "clips" / "clp_01"
    mp4 = _make_tiny_mp4(clip_dir / "rendered.mp4", dur=3.0)
    src = _make_tiny_mp4(clip_dir / "source_clip.mp4", dur=3.0)
    t_text = _make_tiny_jpg(clip_dir / "thumbnail_text.jpg", (255, 255, 0))
    t_clean = _make_tiny_jpg(clip_dir / "thumbnail_clean.jpg", (0, 255, 255))

    manifest = ClipManifest(
        clip_id="clp_01",
        job_id="job_kit",
        hook_title="Why Creators Quit Too Early",
        yt_shorts_title="Why Creators Quit Too Early #Shorts",
        one_line_caption="Send this to a friend who almost quit!",
        on_screen_hook="Wait until the end!",
        yt_hashtags=["#Shorts", "#Creators"],
        ig_hashtags=["#creators", "#storytime", "#podcast"],
        credit_line="Credit: CreatorPod",
        source_video=VideoDimensions(width=640, height=360, fps=15.0),
        shots=[ShotSpec(shot_id="s1", start=0.0, end=3.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[200, 0, 402, 360])})],
    )
    m_path = clip_dir / "manifest.json"
    manifest.save(m_path)

    factory = get_session_factory()
    async with factory() as session:
        session.add(
            JobRecord(
                id="job_kit",
                user_id=DEV_USER_ID,
                source_type="upload",
                source_value=str(src),
                status="completed",
                stage="completed",
                progress=100,
                expires_at=datetime.now(timezone.utc) + timedelta(days=7),
            )
        )
        session.add(
            ClipRecord(
                job_id="job_kit",
                clip_id="clp_01",
                hook_title="Why Creators Quit Too Early",
                social_caption=manifest.one_line_caption,
                manifest_path=str(m_path),
                source_clip_path=str(src),
                rendered_path=str(mp4),
            )
        )
        await session.commit()

    app = create_app()
    with TestClient(app) as client:
        # 1. Local HMAC signed inline preview URL works WITHOUT Authorization header
        job_json = client.get("/api/jobs/job_kit").json()
        clip_json = job_json["clips"][0]
        signed_video_url = clip_json["preview_video_url"]
        assert "/api/media/local/" in signed_video_url

        media_res = client.get(signed_video_url)
        assert media_res.status_code == 200 and len(media_res.content) > 1000

        # Tampered HMAC signature -> 403
        tampered = signed_video_url[:-6] + "000000"
        assert client.get(tampered).status_code == 403

        # 2. Download Export Kit ZIP bundle (ZIP_STORED, contains MP4 + both thumbnails + post_copy.txt)
        zip_res = client.get("/api/clips/job_kit:clp_01/bundle")
        assert zip_res.status_code == 200
        zip_bytes = tmp_path / "out_kit.zip"
        zip_bytes.write_bytes(zip_res.content)
        with zipfile.ZipFile(zip_bytes, "r") as zf:
            names = zf.namelist()
            infos = zf.infolist()
            assert all(info.compress_type == zipfile.ZIP_STORED for info in infos)
            assert any(n.endswith("_clip.mp4") for n in names)
            assert any(n.endswith("_thumbnail_text.jpg") for n in names)
            assert any(n.endswith("_thumbnail_clean.jpg") for n in names)
            assert "post_copy.txt" in names
            copy_txt = zf.read("post_copy.txt").decode("utf-8")
            assert "Why Creators Quit Too Early #Shorts" in copy_txt
            assert "Credit: CreatorPod" in copy_txt
            assert "#instagram" not in copy_txt and "#creators" in copy_txt

    # 3. Mocked R2 upload -> deletes local temp files + generates presigned URLs
    class _FakeS3Client:
        def __init__(self) -> None:
            self.objects: dict[str, bytes] = {}
            self.deleted: list[str] = []

        def upload_file(self, Filename: str, Bucket: str, Key: str, ExtraArgs: dict[str, Any] | None = None):
            self.objects[Key] = Path(Filename).read_bytes()

        def generate_presigned_url(self, ClientMethod: str, Params: dict[str, Any], ExpiresIn: int):
            disp = Params.get("ResponseContentDisposition", "inline")
            return f"https://r2.fake.local/{Params['Bucket']}/{Params['Key']}?disp={disp}"

        def download_file(self, Bucket: str, Key: str, Filename: str):
            Path(Filename).write_bytes(self.objects[Key])

        def delete_object(self, Bucket: str, Key: str):
            self.objects.pop(Key, None)
            self.deleted.append(Key)

    fake_s3 = _FakeS3Client()
    r2_cfg = Settings(STORAGE_BACKEND="r2", R2_BUCKET="clipu-priv", STORAGE_DIR=tmp_path / "storage")
    r2 = R2StorageBackend(settings=r2_cfg, s3_client=fake_s3)

    keys = r2.upload_clip_assets(DEV_USER_ID, "job_r2", "clp_01", mp4, t_text, t_clean)
    assert keys["video_object_key"] == f"users/{DEV_USER_ID}/jobs/job_r2/clips/clp_01/rendered.mp4"
    assert not mp4.exists() and not t_text.exists() and not t_clean.exists()
    assert len(fake_s3.objects) == 3

    try:
        set_storage_backend_override(r2)
        async with factory() as session:
            session.add(
                JobRecord(
                    id="job_r2",
                    user_id=DEV_USER_ID,
                    source_type="url",
                    source_value="https://youtu.be/r2",
                    status="completed",
                    stage="completed",
                    progress=100,
                    expires_at=datetime.now(timezone.utc) - timedelta(hours=2),
                    assets_expired=False,
                )
            )
            session.add(
                ClipRecord(
                    job_id="job_r2",
                    clip_id="clp_01",
                    hook_title="R2 Clip",
                    manifest_path=str(m_path),
                    source_clip_path=str(src),
                    rendered_path=str(mp4),
                    video_object_key=keys["video_object_key"],
                    thumb_text_object_key=keys["thumb_text_object_key"],
                    thumb_clean_object_key=keys["thumb_clean_object_key"],
                )
            )
            await session.commit()

        with TestClient(app) as client:
            dl_url_res = client.get("/api/clips/job_r2:clp_01/download?asset=thumb_clean")
            assert dl_url_res.status_code == 200
            assert "attachment" in dl_url_res.json()["url"]

        # 4. Expiry cleanup deletes expired R2 assets & marks assets_expired=True while keeping unexpired job_kit
        sweep_res = await sweep_expired_job_assets(settings=r2_cfg, storage=r2)
        assert sweep_res["expired_jobs_count"] == 1
        assert len(fake_s3.deleted) >= 3

        with TestClient(app) as client:
            assert client.get("/api/clips/job_r2:clp_01/bundle").status_code == 410
            assert client.get("/api/clips/job_r2:clp_01/download?asset=video").status_code == 410
            assert client.get("/api/clips/job_kit:clp_01").json()["assets_expired"] is False
    finally:
        set_storage_backend_override(None)
        await reset_db_globals()
        get_settings.cache_clear()
