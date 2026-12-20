"""Security & architectural hardening verification suite (Audit Section 8)."""

from __future__ import annotations

import subprocess
import tempfile
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import MAX_UPLOAD_BYTES, Settings, get_settings
from backend.database import ClipRecord, JobRecord, get_session_factory, init_db, reset_db_globals
from backend.discovery.scheduler import AutopilotService
from backend.main import create_app
from backend.models.base import DEV_USER_ID
from backend.models.saas import UserRecord
from backend.storage.manager import R2StorageBackend, set_storage_backend_override
from backend.utils.ytdlp_config import build_ytdlp_cli_args, build_ytdlp_opts
from worker.manifest import CaptionWord, CaptionsConfig, ClipManifest, PaneSpec, ShotSpec, VideoDimensions
from worker.renderer import render_clip_from_manifest


def _make_colored_mp4(path: Path, dur: float = 4.0) -> Path:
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
            f"color=c=0x1e293b:s=640x360:r=15:d={dur}",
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


@pytest.mark.asyncio
async def test_1_personal_autopilot_disabled_skips_cron_and_returns_404(tmp_path, monkeypatch, auth_headers_factory):
    await reset_db_globals()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'ap_off.db').as_posix()}")
    monkeypatch.setenv("ENABLE_PERSONAL_AUTOPILOT", "false")
    monkeypatch.setenv("ENABLE_LEGACY_AUTOPILOT", "false")
    headers = auth_headers_factory()
    await init_db()

    svc = AutopilotService()
    await svc.start()
    try:
        assert svc._started is False
        assert svc._scheduler.running is False
    finally:
        await svc.stop()

    app = create_app()
    with TestClient(app) as client:
        for path in (
            "/api/autopilot/config",
            "/api/autopilot/channels",
            "/api/autopilot/history",
        ):
            r = client.get(path, headers=headers)
            assert r.status_code == 404
        r_scan = client.post("/api/autopilot/scan", json={"dry_run": True}, headers=headers)
        assert r_scan.status_code == 404

    await reset_db_globals()


@pytest.mark.asyncio
async def test_1b_on_demand_discovery_top5_dry_run_only(tmp_path, monkeypatch, auth_headers_factory):
    import asyncio
    from backend.discovery.scheduler import get_autopilot_service

    await reset_db_globals()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'disc_top5.db').as_posix()}")
    monkeypatch.setenv("ENABLE_PERSONAL_AUTOPILOT", "false")
    headers = auth_headers_factory()
    await init_db()

    svc = get_autopilot_service()
    svc.dismiss_background_dry_run_result()

    called_with: list[bool | None] = []

    async def _fake_scan(self, dry_run: bool | None = None, **_kw):
        called_with.append(dry_run)
        await asyncio.sleep(0.05)
        return {
            "dry_run": True,
            "total_scanned": 12,
            "after_prefilters": 8,
            "after_dedup": 6,
            "selected_count": 1,
            "queued_job_ids": [],
            "picks": [],
        }

    monkeypatch.setattr(AutopilotService, "run_discovery_scan", _fake_scan)

    app = create_app()
    with TestClient(app) as client:
        assert client.post("/api/discovery/trending-top5").status_code == 401
        assert client.get("/api/discovery/trending-top5").status_code == 401

        start_res = client.post("/api/discovery/trending-top5", headers=headers)
        assert start_res.status_code == 200
        assert start_res.json()["scanning"] is True

        # Wait briefly for detached background task to finish (independent of HTTP connection)
        import time as _t
        deadline = _t.monotonic() + 3.0
        final_body = None
        while _t.monotonic() < deadline:
            poll = client.get("/api/discovery/trending-top5", headers=headers)
            assert poll.status_code == 200
            final_body = poll.json()
            if not final_body["scanning"]:
                break
            _t.sleep(0.05)

        assert final_body is not None
        assert final_body["scanning"] is False
        assert final_body["result"]["dry_run"] is True
        assert final_body["result"]["queued_job_ids"] == []
        assert final_body["result"]["total_scanned"] == 12
        assert called_with == [True]

        del_res = client.delete("/api/discovery/trending-top5", headers=headers)
        assert del_res.status_code == 200
        assert client.get("/api/discovery/trending-top5", headers=headers).json()["result"] is None

    await reset_db_globals()


def test_2_libass_watermark_no_drawtext_and_clean_thumbnail(tmp_path):
    # Static code verification: zero drawtext calls in worker/renderer.py
    renderer_src = Path("worker/renderer.py").read_text(encoding="utf-8")
    assert "drawtext" not in renderer_src

    src = _make_colored_mp4(tmp_path / "src.mp4", dur=4.0)
    shots = [ShotSpec(shot_id="s1", start=0.0, end=4.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[200, 0, 402, 360])})]

    m_wm = ClipManifest(
        clip_id="clp_wm",
        job_id="job_wm",
        watermark=True,
        show_hook_banner=False,
        source_video=VideoDimensions(width=640, height=360, fps=15.0),
        shots=shots,
        captions=CaptionsConfig(enabled=False, words=[CaptionWord(id="w1", word="Test", start=0.1, end=0.5)]),
    )
    m_clean = m_wm.model_copy(deep=True)
    m_clean.clip_id = "clp_clean"
    m_clean.watermark = False

    wm_dir = tmp_path / "wm_out"
    clean_dir = tmp_path / "clean_out"
    wm_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)

    settings = Settings(STORAGE_DIR=tmp_path, ASSETS_FONTS_DIR=Path("./assets/fonts").resolve())
    wm_mp4 = wm_dir / "rendered.mp4"
    clean_mp4 = clean_dir / "rendered.mp4"
    render_clip_from_manifest(m_wm, src, wm_mp4, settings=settings, generate_thumbnails=True)
    render_clip_from_manifest(m_clean, src, clean_mp4, settings=settings, generate_thumbnails=True)

    fg_txt = (wm_dir / "filter_complex.txt").read_text(encoding="utf-8")
    assert "drawtext" not in fg_txt
    assert "[wm_badge]overlay=x=48:y=130" in fg_txt
    if (wm_dir / "clip.ass").exists():
        ass_txt = (wm_dir / "clip.ass").read_text(encoding="utf-8")
        assert "Made with Clipu" not in ass_txt

    # Clean thumbnail extracted BEFORE ass= has ZERO watermark even when watermark=True
    wm_thumb_clean = cv2.imread(str(wm_dir / "thumbnail_clean.jpg"))
    paid_thumb_clean = cv2.imread(str(clean_dir / "thumbnail_clean.jpg"))
    assert wm_thumb_clean is not None and paid_thumb_clean is not None
    diff_clean = np.abs(wm_thumb_clean.astype(np.int16) - paid_thumb_clean.astype(np.int16))
    assert float(np.mean(diff_clean)) < 1.5


@pytest.mark.asyncio
async def test_3_server_enforces_credits_tier_cap_upload_413_and_r2_presign(tmp_path, monkeypatch, auth_headers_factory):
    await reset_db_globals()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'sec.db').as_posix()}")
    headers = auth_headers_factory()
    await init_db()

    import backend.job_runner as jr_mod
    import backend.routes as routes_mod

    called_dur = 400.0

    async def probe_stub(_url: str, settings=None):
        return {"duration_sec": called_dur, "title": "Server Probed"}

    async def noop_enqueue(_self, _job_id: str) -> None:
        return None

    monkeypatch.setattr(routes_mod, "inspect_youtube_url", probe_stub)
    monkeypatch.setattr(jr_mod.LocalSequentialJobRunner, "enqueue", noop_enqueue)

    app = create_app()
    with TestClient(app) as client:
        # Ignore client-tampered estimated_credits=1 & duration_sec=10 -> deduct 7 credits (ceil(400/60))
        res_ok = client.post(
            "/api/jobs",
            json={
                "url": "https://youtu.be/real400",
                "estimated_credits": 1,
                "duration_sec": 10.0,
                "source_duration_sec": 10.0,
                "credit_cost": 1,
            },
            headers=headers,
        )
        assert res_ok.status_code == 200
        assert res_ok.json()["credits_reserved"] == 7

        me = client.get("/api/billing/me", headers=headers).json()
        assert me["user"]["credit_balance"] == 23

        # Free tier rejects > 15 min even if client tries to claim 10s
        called_dur = 16 * 60.0
        res_over = client.post(
            "/api/jobs",
            json={"url": "https://youtu.be/too_long", "estimated_credits": 1, "duration_sec": 10.0},
            headers=headers,
        )
        assert res_over.status_code == 400
        assert "15 minutes" in res_over.json()["detail"]

        # Verify no extra credits were deducted on rejection
        assert client.get("/api/billing/me", headers=headers).json()["user"]["credit_balance"] == 23

        # 2 GB hard upload limit returns HTTP 413 on /api/uploads/presign and /api/jobs
        res_413 = client.post(
            "/api/uploads/presign",
            json={
                "filename": "huge.mp4",
                "content_type": "video/mp4",
                "file_size_bytes": MAX_UPLOAD_BYTES + 1,
            },
            headers=headers,
        )
        assert res_413.status_code == 413

        # Presigned R2 upload endpoint issues PUT URL when STORAGE_BACKEND=r2
        class _FakePresignS3:
            def generate_presigned_url(self, ClientMethod: str, Params: dict[str, Any], ExpiresIn: int):
                return f"https://r2.fake.local/{Params['Bucket']}/{Params['Key']}?method={ClientMethod}&exp={ExpiresIn}"

        r2_cfg = Settings(STORAGE_BACKEND="r2", R2_BUCKET="clipu-priv", STORAGE_DIR=tmp_path / "storage")
        set_storage_backend_override(R2StorageBackend(settings=r2_cfg, s3_client=_FakePresignS3()))
        try:
            presign_res = client.post(
                "/api/uploads/presign",
                json={"filename": "podcast.mp4", "content_type": "video/mp4", "file_size_bytes": 5_000_000},
                headers=headers,
            )
            assert presign_res.status_code == 200
            pdata = presign_res.json()
            assert pdata["method"] == "PUT"
            assert pdata["object_key"].startswith(f"uploads/{DEV_USER_ID}/")
            assert "put_object" in pdata["upload_url"]
        finally:
            set_storage_backend_override(None)

    await reset_db_globals()


def test_4_ytdlp_proxy_url_injected_only_when_configured():
    empty_cfg = Settings(YTDLP_PROXY_URL="")
    opts_empty = build_ytdlp_opts(settings=empty_cfg, runtime_override={"name": "node", "version": "22.0.0", "status": "ok"})
    cli_empty = build_ytdlp_cli_args(settings=empty_cfg, runtime_override={"name": "node", "version": "22.0.0", "status": "ok"})
    assert "proxy" not in opts_empty
    assert "--proxy" not in cli_empty

    proxy_url = "http://user:pass@res.proxy.local:8080"
    proxy_cfg = Settings(YTDLP_PROXY_URL=proxy_url)
    opts_proxy = build_ytdlp_opts(settings=proxy_cfg, runtime_override={"name": "node", "version": "22.0.0", "status": "ok"})
    cli_proxy = build_ytdlp_cli_args(settings=proxy_cfg, runtime_override={"name": "node", "version": "22.0.0", "status": "ok"})
    assert opts_proxy["proxy"] == proxy_url
    assert "--proxy" in cli_proxy and cli_proxy[cli_proxy.index("--proxy") + 1] == proxy_url


@pytest.mark.asyncio
async def test_5_zip_bundle_zip_stored_real_on_screen_hook_and_temp_cleanup(tmp_path, monkeypatch, auth_headers_factory):
    await reset_db_globals()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'zip.db').as_posix()}")
    headers = auth_headers_factory()
    await init_db()

    clip_dir = tmp_path / "storage" / "jobs" / "job_z1" / "clips" / "clp_01"
    mp4 = _make_colored_mp4(clip_dir / "rendered.mp4", dur=2.0)
    src = _make_colored_mp4(clip_dir / "source_clip.mp4", dur=2.0)
    img = np.zeros((1920, 1080, 3), dtype=np.uint8)
    cv2.imwrite(str(clip_dir / "thumbnail_text.jpg"), img)
    cv2.imwrite(str(clip_dir / "thumbnail_clean.jpg"), img)

    manifest = ClipManifest(
        clip_id="clp_01",
        job_id="job_z1",
        hook_title="Exact Hook Title",
        yt_shorts_title="Exact Shorts Title #Shorts",
        one_line_caption="Share this real tip!",
        on_screen_hook="Wait for frame 2!",
        yt_hashtags=["#Shorts", "#Clipu"],
        ig_hashtags=["#creators", "#storytime", "#podcast"],
        credit_line="",
        source_video=VideoDimensions(width=640, height=360, fps=15.0),
        shots=[ShotSpec(shot_id="s1", start=0.0, end=2.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[200, 0, 402, 360])})],
    )
    m_path = clip_dir / "manifest.json"
    manifest.save(m_path)

    factory = get_session_factory()
    async with factory() as session:
        # Ensure provisioned before inserting job
        await init_db()
        if not await session.get(UserRecord, DEV_USER_ID):
            session.add(UserRecord(id=DEV_USER_ID, email="dev@clipu.local", credit_balance=30))
            await session.flush()
        session.add(
            JobRecord(
                id="job_z1",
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
                job_id="job_z1",
                clip_id="clp_01",
                hook_title="Exact Hook Title",
                social_caption=manifest.one_line_caption,
                manifest_path=str(m_path),
                source_clip_path=str(src),
                rendered_path=str(mp4),
            )
        )
        await session.commit()

    tmp_root = Path(tempfile.gettempdir())
    before_zips = set(tmp_root.glob("clipu_bundle_*.zip"))

    app = create_app()
    with TestClient(app) as client:
        res = client.get("/api/clips/job_z1:clp_01/bundle", headers=headers)
        assert res.status_code == 200

    # BackgroundTask runs before/on response completion -> no leaked temp ZIP files
    after_zips = set(tmp_root.glob("clipu_bundle_*.zip"))
    assert after_zips - before_zips == set()

    out_zip = tmp_path / "downloaded.zip"
    out_zip.write_bytes(res.content)
    with zipfile.ZipFile(out_zip, "r") as zf:
        assert all(info.compress_type == zipfile.ZIP_STORED for info in zf.infolist())
        copy_txt = zf.read("post_copy.txt").decode("utf-8")
        assert "=== ON-SCREEN HOOK ===" in copy_txt
        assert "Wait for frame 2!" in copy_txt
        assert "hook_variants" not in copy_txt.lower()
        assert "viral hook variants" not in copy_txt.lower()

    await reset_db_globals()


@pytest.mark.asyncio
async def test_6_supabase_jwt_rejects_wrong_aud_iss_and_expired(tmp_path, monkeypatch, auth_headers_factory, make_test_jwt):
    await reset_db_globals()
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'jwt.db').as_posix()}")
    valid_headers = auth_headers_factory()
    await init_db()

    bad_aud = make_test_jwt(aud="anon")
    bad_iss = make_test_jwt(iss="https://wrong-project.supabase.co/auth/v1")
    expired = make_test_jwt(exp_offset_sec=-120)

    app = create_app()
    with TestClient(app) as client:
        assert client.get("/api/billing/me", headers=valid_headers).status_code == 200
        assert client.get("/api/billing/me", headers={"Authorization": f"Bearer {bad_aud}"}).status_code == 401
        assert client.get("/api/billing/me", headers={"Authorization": f"Bearer {bad_iss}"}).status_code == 401
        assert client.get("/api/billing/me", headers={"Authorization": f"Bearer {expired}"}).status_code == 401

    await reset_db_globals()
