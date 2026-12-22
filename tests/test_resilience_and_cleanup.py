"""Verification tests for yt-dlp bot-check resilience, cached health checks, and Windows-safe disk cleanup."""

from __future__ import annotations

import os
import shutil
import sys
import time
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.database import JobRecord, get_session_factory, init_db, reset_db_globals
from backend.discovery.types import RawVideoCandidate
from backend.discovery.youtube_api import _enrich_via_ytdlp
from backend.main import app
from backend.system.health import clear_health_cache
from backend.utils.ytdlp_config import (
    YtDlpBotCheckError,
    build_ytdlp_cli_args,
    build_ytdlp_opts,
    detect_js_runtime,
)
from worker.cleanup import cleanup_job_raw_media, sweep_expired_raw_media
from worker.ingest import YtDlpMediaAdapter


def test_ytdlp_helper_sleep_conditional_cookies_and_node_fallback(tmp_path, monkeypatch):
    # Simulate deno absent, node present
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/node" if name == "node" else None)
    monkeypatch.setattr("backend.utils.ytdlp_config._probe_binary_version", lambda cmd: "22.19.0")

    rt = detect_js_runtime("auto")
    assert rt == {"name": "node", "version": "22.19.0", "status": "ok"}

    # Missing cookies path -> cookiefile omitted
    s_no_cookies = Settings(
        STORAGE_DIR=tmp_path,
        YTDLP_SLEEP_REQUESTS=3.5,
        YTDLP_COOKIES_PATH=str(tmp_path / "missing_cookies.txt"),
    )
    opts_no = build_ytdlp_opts(settings=s_no_cookies)
    cli_no = build_ytdlp_cli_args(settings=s_no_cookies)
    assert opts_no["sleep_interval_requests"] == 3.5
    assert opts_no["js_runtimes"] == {"node": {}}
    assert "cookiefile" not in opts_no
    assert "--js-runtimes" in cli_no and "node" in cli_no
    assert "--cookies" not in cli_no

    # Existing cookies path -> cookiefile & --cookies attached
    cookie_file = tmp_path / "cookies.txt"
    cookie_file.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")
    s_with_cookies = Settings(
        STORAGE_DIR=tmp_path,
        YTDLP_SLEEP_REQUESTS=2.0,
        YTDLP_COOKIES_PATH=str(cookie_file),
    )
    opts_yes = build_ytdlp_opts(settings=s_with_cookies)
    cli_yes = build_ytdlp_cli_args(settings=s_with_cookies)
    assert opts_yes["cookiefile"] == str(cookie_file)
    assert "--cookies" in cli_yes and str(cookie_file) in cli_yes


def test_spawn_parallel_video_download_includes_js_runtime_and_ejs_args(tmp_path, monkeypatch):
    from worker.ingest import spawn_parallel_video_download

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/node" if name == "node" else None)
    monkeypatch.setattr("backend.utils.ytdlp_config._probe_binary_version", lambda cmd: "22.19.0")

    captured: dict[str, list[str]] = {}

    class DummyProc:
        pass

    def fake_popen(cmd, **_kwargs):
        captured["cmd"] = list(cmd)
        return DummyProc()

    monkeypatch.setattr("worker.ingest.subprocess.Popen", fake_popen)
    cookie_file = tmp_path / "cookies.txt"
    cookie_file.write_text("# Netscape HTTP Cookie File\n", encoding="utf-8")

    spawn_parallel_video_download(
        "https://youtu.be/Xb98mxez3O0",
        tmp_path / "source",
        concurrent_fragments=8,
        proxy_url="http://127.0.0.1:8888",
        cookies_path=str(cookie_file),
    )

    cmd = captured["cmd"]
    assert "--js-runtimes" in cmd and "node" in cmd
    assert "--remote-components" in cmd and "ejs:github" in cmd
    assert "--sleep-requests" in cmd
    assert "--fragment-retries" in cmd
    assert "--proxy" in cmd and "http://127.0.0.1:8888" in cmd
    assert "--cookies" in cmd and str(cookie_file) in cmd


def test_bot_check_fails_fast_without_retry_loop(tmp_path, monkeypatch):
    call_count = 0

    class FakeYoutubeDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            nonlocal call_count
            call_count += 1
            raise RuntimeError("ERROR: [youtube] Sign in to confirm you're not a bot.")

    fake_mod = types.ModuleType("yt_dlp")
    fake_mod.YoutubeDL = FakeYoutubeDL  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "yt_dlp", fake_mod)

    adapter = YtDlpMediaAdapter()
    with pytest.raises(YtDlpBotCheckError) as exc_info:
        adapter.acquire("https://youtu.be/dQw4w9WgXcQ", tmp_path)

    assert call_count == 1
    msg = str(exc_info.value)
    assert "yt-dlp[default]" in msg
    assert "cookies.txt" in msg

    # Discovery enrich also aborts remaining candidates on bot-check
    call_count = 0
    cands = [
        RawVideoCandidate("v1", "c1", "Ch1", "comedy", "T1", "u1", "2026-12-18T00:00:00Z"),
        RawVideoCandidate("v2", "c1", "Ch1", "comedy", "T2", "u2", "2026-12-18T00:00:00Z"),
    ]
    _enrich_via_ytdlp(cands)
    assert call_count == 1


def _populate_job_tree(job_dir: Path) -> dict[str, Path]:
    (job_dir / "source").mkdir(parents=True, exist_ok=True)
    (job_dir / "audio_chunks").mkdir(parents=True, exist_ok=True)
    clip_dir = job_dir / "clips" / "clp_01"
    (clip_dir / "thumbs_raw").mkdir(parents=True, exist_ok=True)

    raw_src = job_dir / "source_video.mp4"
    raw_src.write_bytes(b"R" * 4096)
    raw_dl = job_dir / "source" / "raw.mp4"
    raw_dl.write_bytes(b"S" * 2048)
    raw_part = job_dir / "source_video.mp4.part"
    raw_part.write_bytes(b"P" * 512)
    chunk0 = job_dir / "audio_chunks" / "chunk_000.mp3"
    chunk0.write_bytes(b"A" * 1024)
    raw_thumb = clip_dir / "thumbs_raw" / "frame_0001.jpg"
    raw_thumb.write_bytes(b"T" * 512)

    rendered = clip_dir / "rendered.mp4"
    rendered.write_bytes(b"V" * 1000)
    src_clip = clip_dir / "source_clip.mp4"
    src_clip.write_bytes(b"C" * 1000)
    thumb_text = clip_dir / "thumbnail_text.jpg"
    thumb_text.write_bytes(b"J" * 500)
    thumb_clean = clip_dir / "thumbnail_clean.jpg"
    thumb_clean.write_bytes(b"K" * 500)
    manifest = clip_dir / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")

    return {
        "raw_src": raw_src,
        "raw_dl": raw_dl,
        "raw_part": raw_part,
        "chunk0": chunk0,
        "raw_thumb": raw_thumb,
        "rendered": rendered,
        "src_clip": src_clip,
        "thumb_text": thumb_text,
        "thumb_clean": thumb_clean,
        "manifest": manifest,
    }


def test_cleanup_preserves_deliverables_skips_active_and_handles_permission_error(tmp_path, monkeypatch):
    storage_root = tmp_path / "storage"
    done_dir = storage_root / "jobs" / "job_done"
    running_dir = storage_root / "jobs" / "job_running"
    queued_dir = storage_root / "jobs" / "job_queued"

    done_files = _populate_job_tree(done_dir)
    run_files = _populate_job_tree(running_dir)
    q_files = _populate_job_tree(queued_dir)

    # Make completed job's raw files appear 30 hours old (> 24h TTL)
    old_ts = time.time() - 30 * 3600
    for f in (done_files["raw_src"], done_files["raw_dl"], done_files["raw_part"], done_files["chunk0"], done_files["raw_thumb"]):
        os.utime(f, (old_ts, old_ts))

    # Active RUNNING and QUEUED jobs must NEVER be cleaned
    assert cleanup_job_raw_media(running_dir, "RUNNING")["deleted_files_count"] == 0
    assert cleanup_job_raw_media(queued_dir, "QUEUED")["deleted_files_count"] == 0
    assert run_files["raw_src"].exists() and q_files["raw_src"].exists()

    # Simulate Windows PermissionError lock on raw_dl during sweep
    orig_unlink = Path.unlink

    def guarded_unlink(self: Path, *args, **kwargs):
        if self.name == "raw.mp4" and self.parent.parent.name == "job_done":
            raise PermissionError("WinError 32 simulated lock")
        return orig_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", guarded_unlink)

    sweep_res = sweep_expired_raw_media(
        storage_root=storage_root,
        ttl_hours=24,
        status_lookup={"job_done": "COMPLETED", "job_running": "RUNNING", "job_queued": "QUEUED"},
    )
    assert sweep_res["deleted_files_count"] >= 4
    assert sweep_res["skipped_locked_count"] >= 1
    assert sweep_res["freed_bytes"] > 0

    # Unlocked raw temp files were deleted
    assert not done_files["raw_src"].exists()
    assert not done_files["raw_part"].exists()
    assert not done_files["chunk0"].exists()
    assert not done_files["raw_thumb"].exists()
    assert done_files["raw_dl"].exists()  # skipped safely on PermissionError

    # Active job raw files stayed untouched
    assert run_files["raw_src"].exists()
    assert q_files["raw_src"].exists()

    # All deliverables + source_clip.mp4 are 100% intact
    for keep_key in ("rendered", "src_clip", "thumb_text", "thumb_clean", "manifest"):
        assert done_files[keep_key].exists()


@pytest.mark.asyncio
async def test_system_health_cache_and_cleanup_endpoints(tmp_path, monkeypatch, auth_headers_factory):
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path.as_posix()}/sys.db")
    headers = auth_headers_factory()
    clear_health_cache()
    await reset_db_globals()
    await init_db()

    done_dir = tmp_path / "jobs" / "job_sys_done"
    done_files = _populate_job_tree(done_dir)
    factory = get_session_factory()
    async with factory() as session:
        session.add(
            JobRecord(
                id="job_sys_done",
                source_type="url",
                source_value="https://youtu.be/abc",
                status="completed",
                stage="completed",
                progress=100,
            )
        )
        await session.commit()

    probe_calls = 0
    import backend.system.health as health_mod

    orig_probe = health_mod._probe_static_tools

    def counting_probe(preferred_js_runtime: str = "auto"):
        nonlocal probe_calls
        probe_calls += 1
        return orig_probe(preferred_js_runtime)

    monkeypatch.setattr(health_mod, "_probe_static_tools", counting_probe)

    with TestClient(app) as client:
        r1 = client.get("/api/system/health")
        assert r1.status_code == 200
        h1 = r1.json()
        assert "yt_dlp_version" in h1
        assert isinstance(h1["yt_dlp_ejs_installed"], bool)
        assert h1["js_runtime"]["status"] in ("ok", "missing")
        assert h1["cookies_file_status"] == "not_configured"
        assert h1["storage"]["raw_cache_bytes"] > 0
        assert h1["storage"]["rendered_outputs_bytes"] > 0

        # Second call hits 5-minute TTL cache (probe_calls stays 1)
        r2 = client.get("/api/system/health")
        assert r2.status_code == 200
        assert probe_calls == 1

        # On-demand cleanup frees raw files while preserving deliverables & source_clip.mp4
        rc = client.post("/api/system/cleanup", json={"force_completed": True}, headers=headers)
        assert rc.status_code == 200
        cb = rc.json()
        assert cb["deleted_files_count"] >= 5
        assert cb["skipped_locked_count"] == 0
        assert cb["freed_bytes"] > 0
        assert cb["remaining_raw_bytes"] == 0
        assert done_files["src_clip"].exists()
        assert done_files["rendered"].exists()
        assert done_files["thumb_text"].exists()

    clear_health_cache()
    await reset_db_globals()
    get_settings.cache_clear()
