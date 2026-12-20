"""Sprint 3 Verification: Stacked-alpha depth proxy, NLE Round-Trip Kit, Brand Kits CRUD, & Free/Paid/Pro tier gating."""

from __future__ import annotations

import asyncio
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.database import ClipRecord, JobRecord, get_session_factory, reset_db_globals
from backend.main import create_app
from backend.models.base import DEV_USER_EMAIL, DEV_USER_ID
from backend.models.saas import UserRecord
from worker.ingest import probe_media
from worker.manifest import (
    AudioConfig,
    CaptionWord,
    CaptionsConfig,
    ClipManifest,
    DepthHeroBeat,
    PaneSpec,
    ShotSpec,
    VideoDimensions,
)
from worker.matting import MattingBackend
from worker.renderer import render_clip_from_manifest


class _MockPortraitMatting(MattingBackend):
    backend_name = "MockMatte"
    license_name = "MIT"
    model_id = "ZhengPeng7/BiRefNet-matting"

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def is_available(self) -> bool:
        return True

    def predict_alpha(self, frame_bgr: np.ndarray) -> np.ndarray:
        if self.fail:
            raise RuntimeError("Simulated matte runtime failure")
        alpha = np.zeros((256, 144), dtype=np.float32)
        cv2.ellipse(alpha, (72, 128), (24, 90), 0, 0, 360, 1.0, -1)
        return alpha


def _synth_3s_mp4(path: Path) -> Path:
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
            "color=c=#202832:s=1280x720:r=12:d=3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=320:sample_rate=48000:duration=3",
            "-filter_complex",
            "[0:v]drawbox=x=540:y=140:w=200:h=500:color=#d97706@1.0:t=fill[vout]",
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


async def _set_user_tier_and_credits(user_id: str, plan_tier: str, credits: int) -> None:
    factory = get_session_factory()
    async with factory() as session:
        user = await session.get(UserRecord, user_id)
        assert user is not None
        user.plan_tier = plan_tier
        user.credit_balance = credits
        await session.commit()


async def _get_user_credits(user_id: str) -> int:
    factory = get_session_factory()
    async with factory() as session:
        user = await session.get(UserRecord, user_id)
        assert user is not None
        return int(user.credit_balance)


def test_1_tier_gating_multipliers_and_depth_preview_frame(
    tmp_path: Path, monkeypatch, auth_headers_factory
) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 's3_t1.db').as_posix()}")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    asyncio.run(reset_db_globals())
    headers = auth_headers_factory()

    async def fake_inspect(_url: str, settings=None):
        return {"duration_sec": 120.0, "title": "Two Minute Video", "channel": "Clipu"}

    monkeypatch.setattr("backend.routes.inspect_youtube_url", fake_inspect)

    class _FakeRunner:
        async def enqueue(self, _jid: str) -> None:
            return None

    monkeypatch.setattr("backend.routes.get_job_runner", lambda: _FakeRunner())

    app = create_app()
    with TestClient(app) as client:
        # Ensure user is Free with 30 credits
        client.get("/api/auth/me", headers=headers)
        asyncio.run(_set_user_tier_and_credits(DEV_USER_ID, "free", 30))

        # Free user blocked from full 1080p eclipse_depth export with 403 DEPTH_REQUIRES_PAID & 0 debit
        r_free_depth = client.post(
            "/api/jobs/url",
            headers=headers,
            json={"url": "https://youtu.be/dQw4w9WgXcQ", "template_id": "eclipse_depth"},
        )
        assert r_free_depth.status_code == 403
        assert r_free_depth.json()["detail"]["code"] == "DEPTH_REQUIRES_PAID"
        assert asyncio.run(_get_user_credits(DEV_USER_ID)) == 30

        # Free user CAN preview 1 frame on their own uploaded video before upgrading
        src_mp4 = _synth_3s_mp4(tmp_path / "prev.mp4")
        with open(src_mp4, "rb") as f:
            r_prev = client.post(
                "/api/jobs/depth-preview-frame",
                headers=headers,
                files={"file": ("prev.mp4", f, "video/mp4")},
                data={"template_id": "eclipse_depth", "hero_text": "8 MONTHS"},
            )
        assert r_prev.status_code == 200
        prev_body = r_prev.json()
        assert prev_body["image_base64"].startswith("data:image/jpeg;base64,")
        assert prev_body["hero_text"] == "8 MONTHS"

        # Paid (Starter) user succeeds on selective depth at 1.0x (120s -> 2 credits)
        asyncio.run(_set_user_tier_and_credits(DEV_USER_ID, "starter", 30))
        r_paid = client.post(
            "/api/jobs/url",
            headers=headers,
            json={"url": "https://youtu.be/dQw4w9WgXcQ", "template_id": "eclipse_depth"},
        )
        assert r_paid.status_code == 200
        assert r_paid.json()["credits_reserved"] == 2
        assert asyncio.run(_get_user_credits(DEV_USER_ID)) == 28

        # Starter user blocked from full_clip continuous mode
        r_paid_full = client.post(
            "/api/jobs/url",
            headers=headers,
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "template_id": "eclipse_depth",
                "depth_mode": "full_clip",
            },
        )
        assert r_paid_full.status_code == 403
        assert r_paid_full.json()["detail"]["code"] == "FULL_DEPTH_REQUIRES_PRO"

        # Pro user deducts 1.5x for full_clip (120s = 2 min -> ceil(2 * 1.5) = 3 credits)
        asyncio.run(_set_user_tier_and_credits(DEV_USER_ID, "pro", 30))
        r_pro_full = client.post(
            "/api/jobs/url",
            headers=headers,
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "template_id": "eclipse_depth",
                "depth_mode": "full_clip",
            },
        )
        assert r_pro_full.status_code == 200
        assert r_pro_full.json()["credits_reserved"] == 3
        assert asyncio.run(_get_user_credits(DEV_USER_ID)) == 27

        # Pro user deducts 2.0x for batch NLE (120s -> ceil(2 * 2.0) = 4 credits)
        async def _complete_active():
            from sqlalchemy import update as _sa_upd

            factory = get_session_factory()
            async with factory() as session:
                await session.execute(_sa_upd(JobRecord).values(status="completed"))
                await session.commit()

        asyncio.run(_complete_active())
        r_pro_nle = client.post(
            "/api/jobs/url",
            headers=headers,
            json={
                "url": "https://youtu.be/dQw4w9WgXcQ",
                "template_id": "eclipse_depth",
                "include_nle_kit": True,
            },
        )
        assert r_pro_nle.status_code == 200
        assert r_pro_nle.json()["credits_reserved"] == 4
        assert asyncio.run(_get_user_credits(DEV_USER_ID)) == 23

    asyncio.run(reset_db_globals())


def test_2_estimate_multipliers_across_tiers(
    tmp_path: Path, monkeypatch, auth_headers_factory
) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 's3_t2.db').as_posix()}")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    asyncio.run(reset_db_globals())
    headers = auth_headers_factory()

    async def fake_inspect(_url: str, settings=None):
        return {"duration_sec": 120.0, "title": "Estimate Video", "channel": "Clipu"}

    monkeypatch.setattr("backend.routes.inspect_youtube_url", fake_inspect)

    app = create_app()
    with TestClient(app) as client:
        client.get("/api/auth/me", headers=headers)

        # Free tier: standard=1.0x eligible, selective_depth=1.0x ineligible
        asyncio.run(_set_user_tier_and_credits(DEV_USER_ID, "free", 30))
        e_std = client.post(
            "/api/jobs/estimate",
            headers=headers,
            json={"url": "https://youtu.be/dQw4w9WgXcQ", "template_id": "hormozi_punch"},
        ).json()
        assert e_std["multiplier"] == 1.0
        assert e_std["estimated_credits"] == 2
        assert e_std["tier_eligible"] is True

        e_free_depth = client.post(
            "/api/jobs/estimate",
            headers=headers,
            json={"url": "https://youtu.be/dQw4w9WgXcQ", "template_id": "eclipse_depth"},
        ).json()
        assert e_free_depth["tier_eligible"] is False
        assert e_free_depth["ineligible_code"] == "DEPTH_REQUIRES_PAID"

        # Pro tier: selective=1.0x (2cr), full_clip=1.5x (3cr), batch_nle=2.0x (4cr)
        asyncio.run(_set_user_tier_and_credits(DEV_USER_ID, "pro", 30))
        e_sel = client.post(
            "/api/jobs/estimate",
            headers=headers,
            json={"url": "https://youtu.be/dQw4w9WgXcQ", "template_id": "eclipse_depth", "depth_mode": "selective_burst"},
        ).json()
        assert e_sel["multiplier"] == 1.0
        assert e_sel["estimated_credits"] == 2
        assert e_sel["tier_eligible"] is True

        e_full = client.post(
            "/api/jobs/estimate",
            headers=headers,
            json={"url": "https://youtu.be/dQw4w9WgXcQ", "template_id": "eclipse_depth", "depth_mode": "full_clip"},
        ).json()
        assert e_full["multiplier"] == 1.5
        assert e_full["estimated_credits"] == 3
        assert e_full["tier_eligible"] is True

        e_nle = client.post(
            "/api/jobs/estimate",
            headers=headers,
            json={"url": "https://youtu.be/dQw4w9WgXcQ", "template_id": "eclipse_depth", "include_nle_kit": True},
        ).json()
        assert e_nle["multiplier"] == 2.0
        assert e_nle["estimated_credits"] == 4
        assert e_nle["tier_eligible"] is True

    asyncio.run(reset_db_globals())


def test_3_nle_upgrade_atomic_refund_zip_stored_and_tenant_isolation(
    tmp_path: Path, monkeypatch, auth_headers_factory
) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 's3_t3.db').as_posix()}")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    asyncio.run(reset_db_globals())
    headers_a = auth_headers_factory(user_id=DEV_USER_ID, email=DEV_USER_EMAIL)

    src = _synth_3s_mp4(tmp_path / "src_nle.mp4")
    job_dir = tmp_path / "storage" / "jobs" / "job_nle1"
    clip_dir = job_dir / "clips" / "c1"
    clip_dir.mkdir(parents=True)
    src_copy = clip_dir / "source_clip.mp4"
    src_copy.write_bytes(src.read_bytes())

    manifest = ClipManifest(
        clip_id="c1",
        job_id="job_nle1",
        language="en",
        hook_title="NLE Test Hook",
        has_headroom_portrait=True,
        depth_hero_beats=[DepthHeroBeat(text="8 MONTHS", start_sec=0.2, end_sec=1.6, emphasis="hook")],
        source_video=VideoDimensions(width=1280, height=720, fps=12.0),
        output_video=VideoDimensions(width=1080, height=1920, fps=12.0),
        shots=[
            ShotSpec(
                shot_id="s1",
                start=0.0,
                end=3.0,
                layout="TRACK",
                panes={"main": PaneSpec(crop_box=[280, 0, 685, 720])},
                caption_y=1160,
            )
        ],
        captions=CaptionsConfig(
            preset="hormozi_yellow",
            template_id="eclipse_depth",
            words=[
                CaptionWord(id="w1", word="Eight", start=0.2, end=0.7, emphasis=True),
                CaptionWord(id="w2", word="months", start=0.7, end=1.3),
            ],
        ),
        audio=AudioConfig(target_lufs=-14.0, silence_trim_ms=0),
    )
    manifest_path = manifest.save(clip_dir / "manifest.json")
    rendered_mp4 = clip_dir / "rendered.mp4"
    render_clip_from_manifest(
        manifest=manifest,
        source_clip_path=src_copy,
        output_mp4_path=rendered_mp4,
        settings=Settings(),
        generate_thumbnails=False,
        watermark=False,
        matting_backend=_MockPortraitMatting(),
    )

    app = create_app()
    with TestClient(app) as client:
        client.get("/api/auth/me", headers=headers_a)
        asyncio.run(_set_user_tier_and_credits(DEV_USER_ID, "creator", 20))

        async def _seed_job_and_clip():
            factory = get_session_factory()
            async with factory() as session:
                session.add(
                    JobRecord(
                        id="job_nle1",
                        user_id=DEV_USER_ID,
                        source_type="upload",
                        source_value=str(src_copy),
                        status="completed",
                        stage="completed",
                        progress=100,
                        is_watermarked=False,
                    )
                )
                await session.flush()
                session.add(
                    ClipRecord(
                        job_id="job_nle1",
                        clip_id="c1",
                        hook_title="NLE Test Hook",
                        manifest_path=str(manifest_path),
                        source_clip_path=str(src_copy),
                        rendered_path=str(rendered_mp4),
                        video_object_key=str(rendered_mp4),
                        depth_proxy_object_key=str(clip_dir / "stacked_depth_proxy.mp4"),
                    )
                )
                await session.commit()

        asyncio.run(_seed_job_and_clip())

        import time as _time

        def _poll_nle_status(target_statuses: set[str], timeout_s: float = 15.0) -> dict:
            deadline = _time.monotonic() + timeout_s
            last_body: dict = {}
            while _time.monotonic() < deadline:
                rs = client.get("/api/clips/job_nle1:c1/nle-kit/status", headers=headers_a)
                assert rs.status_code == 200, rs.text
                last_body = rs.json()
                if last_body.get("status") in target_statuses:
                    return last_body
                _time.sleep(0.05)
            raise AssertionError(f"NLE status poll timed out; last={last_body}")

        # 1) Failing matte backend returns 202 and async failure triggers atomic +5 credit refund
        monkeypatch.setattr("worker.nle_export.select_matting_backend", lambda **_kw: _MockPortraitMatting(fail=True))
        r_fail = client.post("/api/clips/job_nle1:c1/nle-kit", headers=headers_a)
        assert r_fail.status_code == 202, r_fail.text
        assert r_fail.json()["status"] == "processing"
        fail_status = _poll_nle_status({"failed"})
        assert fail_status["status"] == "failed"
        assert fail_status["error"]
        assert asyncio.run(_get_user_credits(DEV_USER_ID)) == 20

        # 2) Working matte backend returns 202, dedups concurrent POST, debits +5 credits, and transitions to ready
        monkeypatch.setattr("worker.nle_export.select_matting_backend", lambda **_kw: _MockPortraitMatting(fail=False))
        r_ok = client.post("/api/clips/job_nle1:c1/nle-kit", headers=headers_a)
        assert r_ok.status_code == 202, r_ok.text
        assert r_ok.json()["status"] == "processing"
        assert r_ok.json()["credits_charged"] == 5

        r_dup = client.post("/api/clips/job_nle1:c1/nle-kit", headers=headers_a)
        assert r_dup.status_code in (200, 202)
        assert r_dup.json()["credits_charged"] == 0

        ok_status = _poll_nle_status({"ready"}, timeout_s=30.0)
        assert ok_status["nle_unlocked"] is True
        assert asyncio.run(_get_user_credits(DEV_USER_ID)) == 15

        # Cached subsequent call returns 200 immediately at 0 cost
        r_cached = client.post("/api/clips/job_nle1:c1/nle-kit", headers=headers_a)
        assert r_cached.status_code == 200
        assert r_cached.json()["status"] == "ready"
        assert r_cached.json()["nle_unlocked"] is True
        assert r_cached.json()["credits_charged"] == 0

        # Calling bundle?include_nle=true streams ZIP_STORED archive containing all NLE deliverables & cleans temp ZIP
        before_zips = set(Path(tempfile.gettempdir()).glob("clipu_bundle_*.zip"))
        r_zip = client.get("/api/clips/job_nle1:c1/bundle?include_nle=true", headers=headers_a)
        assert r_zip.status_code == 200
        after_zips = set(Path(tempfile.gettempdir()).glob("clipu_bundle_*.zip"))
        assert after_zips - before_zips == set()

        zip_bytes_path = tmp_path / "downloaded_nle.zip"
        zip_bytes_path.write_bytes(r_zip.content)
        with zipfile.ZipFile(zip_bytes_path, "r") as zf:
            names = zf.namelist()
            for info in zf.infolist():
                assert info.compress_type == zipfile.ZIP_STORED
            assert any(n.endswith("_clean.mp4") for n in names)
            assert any(n.endswith("_luma_matte.mp4") for n in names)
            srt_names = [n for n in names if n.endswith("_captions.srt")]
            assert len(srt_names) == 1
            srt_text = zf.read(srt_names[0]).decode("utf-8")
            assert "eight" in srt_text.lower()
            assert "\\p1" not in srt_text
            assert "{" not in srt_text
            assert any(n.endswith("_captions.ass") for n in names)
            assert any(n.endswith("_depth_hero.ass") for n in names)
            assert "NLE_GUIDE.txt" in names
            guide = zf.read("NLE_GUIDE.txt").decode("utf-8")
            assert "Premiere Pro" in guide and "DaVinci Resolve" in guide and "After Effects" in guide

        # Tenant isolation: another user gets 404 on NLE upgrade and bundle
        headers_b = auth_headers_factory(user_id="user_other_b", email="other_b@clipu.test")
        client.get("/api/auth/me", headers=headers_b)
        assert client.get("/api/clips/job_nle1:c1/bundle?include_nle=true", headers=headers_b).status_code == 404
        assert client.post("/api/clips/job_nle1:c1/nle-kit", headers=headers_b).status_code == 404

    asyncio.run(reset_db_globals())


def test_4_brand_kits_crud_tier_caps_and_tenant_isolation(
    tmp_path: Path, monkeypatch, auth_headers_factory
) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 's3_t4.db').as_posix()}")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    asyncio.run(reset_db_globals())
    headers_a = auth_headers_factory(user_id=DEV_USER_ID, email=DEV_USER_EMAIL)

    app = create_app()
    with TestClient(app) as client:
        client.get("/api/auth/me", headers=headers_a)

        # Free blocked
        asyncio.run(_set_user_tier_and_credits(DEV_USER_ID, "free", 30))
        r_free = client.post(
            "/api/brand-kits",
            headers=headers_a,
            json={"name": "My Free Kit", "overrides": {"active_hex": "#FFE600"}},
        )
        assert r_free.status_code == 403
        assert r_free.json()["detail"]["code"] == "BRAND_KIT_REQUIRES_PAID"

        # Starter / Creator: max 1 kit
        asyncio.run(_set_user_tier_and_credits(DEV_USER_ID, "starter", 30))
        r_k1 = client.post(
            "/api/brand-kits",
            headers=headers_a,
            json={"name": "Kit One", "overrides": {"font_name": "Anton", "active_hex": "#FFE600"}},
        )
        assert r_k1.status_code == 201
        kit1_id = r_k1.json()["id"]

        r_k2 = client.post(
            "/api/brand-kits",
            headers=headers_a,
            json={"name": "Kit Two", "overrides": {"active_hex": "#E54826"}},
        )
        assert r_k2.status_code == 403
        assert r_k2.json()["detail"]["code"] == "BRAND_KIT_LIMIT_REACHED"

        # Pro: unlimited kits
        asyncio.run(_set_user_tier_and_credits(DEV_USER_ID, "pro", 30))
        r_k2_pro = client.post(
            "/api/brand-kits",
            headers=headers_a,
            json={"name": "Kit Two Pro", "overrides": {"active_hex": "#168457"}},
        )
        assert r_k2_pro.status_code == 201
        assert len(client.get("/api/brand-kits", headers=headers_a).json()) == 2

        # Tenant B cannot patch or delete User A's kit
        headers_b = auth_headers_factory(user_id="user_b_kits", email="b_kits@clipu.test")
        client.get("/api/auth/me", headers=headers_b)
        assert client.patch(f"/api/brand-kits/{kit1_id}", headers=headers_b, json={"name": "Hacked"}).status_code == 404
        assert client.delete(f"/api/brand-kits/{kit1_id}", headers=headers_b).status_code == 404

    asyncio.run(reset_db_globals())


def test_5_stacked_depth_proxy_dimensions_and_signed_url_security(
    tmp_path: Path, monkeypatch, auth_headers_factory
) -> None:
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 's3_t5.db').as_posix()}")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    asyncio.run(reset_db_globals())
    headers = auth_headers_factory()

    src = _synth_3s_mp4(tmp_path / "src_proxy.mp4")
    clip_dir = tmp_path / "storage" / "jobs" / "job_p1" / "clips" / "c1"
    clip_dir.mkdir(parents=True)
    src_copy = clip_dir / "source_clip.mp4"
    src_copy.write_bytes(src.read_bytes())

    manifest = ClipManifest(
        clip_id="c1",
        job_id="job_p1",
        language="en",
        has_headroom_portrait=True,
        depth_hero_beats=[DepthHeroBeat(text="8 MONTHS", start_sec=0.2, end_sec=1.8, emphasis="hook")],
        source_video=VideoDimensions(width=1280, height=720, fps=12.0),
        output_video=VideoDimensions(width=1080, height=1920, fps=12.0),
        shots=[
            ShotSpec(
                shot_id="s1",
                start=0.0,
                end=3.0,
                layout="TRACK",
                panes={"main": PaneSpec(crop_box=[280, 0, 685, 720])},
                caption_y=1160,
            )
        ],
        captions=CaptionsConfig(
            preset="hormozi_yellow",
            template_id="eclipse_depth",
            words=[CaptionWord(id="w1", word="Eight", start=0.2, end=0.8, emphasis=True)],
        ),
    )
    manifest_path = manifest.save(clip_dir / "manifest.json")
    rendered_mp4 = clip_dir / "rendered.mp4"
    render_clip_from_manifest(
        manifest=manifest,
        source_clip_path=src_copy,
        output_mp4_path=rendered_mp4,
        settings=Settings(),
        generate_thumbnails=False,
        watermark=False,
        matting_backend=_MockPortraitMatting(),
    )

    proxy_path = clip_dir / "stacked_depth_proxy.mp4"
    assert proxy_path.exists()
    proxy_probe = probe_media(proxy_path)
    assert proxy_probe.width == 540
    assert proxy_probe.height == 1920
    assert proxy_probe.has_audio is True

    app = create_app()
    with TestClient(app) as client:
        client.get("/api/auth/me", headers=headers)

        async def _seed():
            factory = get_session_factory()
            async with factory() as session:
                session.add(
                    JobRecord(
                        id="job_p1",
                        user_id=DEV_USER_ID,
                        source_type="upload",
                        source_value=str(src_copy),
                        status="completed",
                        stage="completed",
                        progress=100,
                    )
                )
                await session.flush()
                session.add(
                    ClipRecord(
                        job_id="job_p1",
                        clip_id="c1",
                        hook_title="Proxy Hook",
                        manifest_path=str(manifest_path),
                        source_clip_path=str(src_copy),
                        rendered_path=str(rendered_mp4),
                        video_object_key=str(rendered_mp4),
                        depth_proxy_object_key=str(proxy_path),
                    )
                )
                await session.commit()

        asyncio.run(_seed())

        urls_res = client.get("/api/clips/job_p1:c1/signed-urls", headers=headers)
        assert urls_res.status_code == 200
        proxy_url = urls_res.json()["depth_proxy_url"]
        assert "depth_proxy" in proxy_url and "sig=" in proxy_url

        # Signed URL loads cleanly WITHOUT Authorization: Bearer header
        r_media = client.get(proxy_url)
        assert r_media.status_code == 200
        assert r_media.headers["content-type"].startswith("video/mp4")

        # Tampered or expired signatures fail with 403
        tampered = proxy_url.replace("sig=", "sig=deadbeef")
        assert client.get(tampered).status_code == 403
        expired = proxy_url.split("exp=")[0] + "exp=1000000&" + proxy_url.split("exp=")[1].split("&", 1)[1]
        assert client.get(expired).status_code == 403

    asyncio.run(reset_db_globals())
