"""Verification tests for zero-overhead single-pass thumbnail tap, scoring, libass Hindi/Latin overlay, and API."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.database import ClipRecord, JobRecord, get_session_factory, init_db, reset_db_globals
from backend.main import app
from worker.manifest import (
    CaptionWord,
    CaptionsConfig,
    ClipManifest,
    PaneSpec,
    ShotSpec,
    ThumbnailConfig,
    VideoDimensions,
)
from worker.renderer import render_clip_from_manifest
from worker.thumbnail import render_thumbnail_overlay


def _make_multiscene_mp4(path: Path, dur: float = 6.0) -> Path:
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


def test_single_pass_thumbnail_tap_candidates_and_hindi_latin_overlays(tmp_path):
    src = _make_multiscene_mp4(tmp_path / "source_clip.mp4", dur=6.0)
    clip_dir = tmp_path / "jobs" / "job_t" / "clips" / "clp_01"
    clip_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = clip_dir / "rendered.mp4"

    manifest = ClipManifest(
        clip_id="clp_01",
        job_id="job_t",
        on_screen_hook="Watch till the end!",
        show_hook_banner=True,
        thumbnail=ThumbnailConfig(
            active_candidate_index=1,
            show_text_overlay=True,
            thumbnail_text="INSANE COMEBACK",
        ),
        source_video=VideoDimensions(width=1280, height=720, fps=30.0),
        shots=[
            ShotSpec(
                shot_id="s1",
                start=0.0,
                end=6.0,
                layout="TRACK",
                panes={"main": PaneSpec(mode="STATIONARY", crop_box=[400, 0, 804, 720])},
            )
        ],
        captions=CaptionsConfig(
            enabled=True,
            words=[CaptionWord(id="w1", word="HELLO", start=0.2, end=1.2, emphasis=True)],
        ),
    )

    settings = Settings(STORAGE_DIR=tmp_path)
    render_clip_from_manifest(
        manifest=manifest,
        source_clip_path=src,
        output_mp4_path=out_mp4,
        settings=settings,
        generate_thumbnails=True,
        energy_100ms=[0.2] * 20 + [0.9] * 20 + [0.1] * 20,
    )

    # thumbs_raw must be cleaned up
    assert not (clip_dir / "thumbs_raw").exists()

    # Clean + Text JPGs must exist at 1080x1920
    clean_jpg = clip_dir / "thumbnail_clean.jpg"
    text_jpg = clip_dir / "thumbnail_text.jpg"
    assert clean_jpg.exists() and text_jpg.exists()

    img_clean = cv2.imread(str(clean_jpg))
    img_text = cv2.imread(str(text_jpg))
    assert img_clean is not None and img_clean.shape[:2] == (1920, 1080)
    assert img_text is not None and img_text.shape[:2] == (1920, 1080)
    # Text overlay visibly modifies pixels strictly inside the 3:4 safe box (x: 80..1000, y: 240..1680)
    diff = np.abs(img_text.astype(np.int16) - img_clean.astype(np.int16))
    strong_diff = np.max(diff, axis=2) > 30
    assert np.sum(strong_diff) > 500
    assert np.sum(strong_diff[:240, :]) == 0
    assert np.sum(strong_diff[1680:, :]) == 0
    assert np.sum(strong_diff[:, :80]) == 0
    assert np.sum(strong_diff[:, 1000:]) == 0

    # Up to 3 candidates, spaced >= 1.5s apart
    cands = manifest.thumbnail.candidates
    assert len(cands) == 3
    for i in range(len(cands)):
        assert Path(cands[i].path).exists()
        for j in range(i + 1, len(cands)):
            assert abs(cands[i].timestamp_sec - cands[j].timestamp_sec) >= 1.5

    # Devanagari Hindi overlay via FFmpeg libass renders cleanly inside safe box
    hindi_text_jpg = clip_dir / "thumbnail_hindi.jpg"
    render_thumbnail_overlay(
        clean_jpg_path=clean_jpg,
        output_clean_jpg=clean_jpg,
        output_text_jpg=hindi_text_jpg,
        thumbnail_text="कमाल हो गया",
        show_text_overlay=True,
        fonts_dir=settings.assets_fonts_dir,
    )
    img_hi = cv2.imread(str(hindi_text_jpg))
    assert img_hi is not None and img_hi.shape[:2] == (1920, 1080)
    diff_hi = np.abs(img_hi.astype(np.int16) - img_clean.astype(np.int16))
    strong_hi = np.max(diff_hi, axis=2) > 30
    assert np.sum(strong_hi) > 300
    assert np.sum(strong_hi[:240, :]) == 0
    assert np.sum(strong_hi[1680:, :]) == 0
    assert np.sum(strong_hi[:, :80]) == 0
    assert np.sum(strong_hi[:, 1000:]) == 0


@pytest.mark.asyncio
async def test_thumbnail_api_swap_and_toggle(tmp_path, monkeypatch, auth_headers_factory):
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{tmp_path.as_posix()}/thumb.db")
    headers = auth_headers_factory()
    await reset_db_globals()
    await init_db()

    src = _make_multiscene_mp4(tmp_path / "src.mp4", dur=6.0)
    clip_dir = tmp_path / "jobs" / "job_th" / "clips" / "clp_01"
    clip_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = clip_dir / "rendered.mp4"
    manifest_path = clip_dir / "manifest.json"

    manifest = ClipManifest(
        clip_id="clp_01",
        job_id="job_th",
        thumbnail=ThumbnailConfig(thumbnail_text="INITIAL HOOK", show_text_overlay=True),
        source_video=VideoDimensions(width=1280, height=720, fps=30.0),
        shots=[ShotSpec(shot_id="s1", start=0.0, end=6.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[400, 0, 804, 720])})],
    )
    render_clip_from_manifest(manifest, src, out_mp4, settings=get_settings(), generate_thumbnails=True)
    manifest.save(manifest_path)

    factory = get_session_factory()
    async with factory() as session:
        session.add(JobRecord(id="job_th", source_type="upload", source_value=str(src), status="completed", stage="completed", progress=100))
        session.add(
            ClipRecord(
                job_id="job_th",
                clip_id="clp_01",
                manifest_path=str(manifest_path),
                source_clip_path=str(src),
                rendered_path=str(out_mp4),
            )
        )
        await session.commit()

    with TestClient(app) as client:
        r_upd = client.post(
            "/api/clips/clp_01/thumbnail?job_id=job_th",
            json={"active_candidate_index": 2, "show_text_overlay": False, "thumbnail_text": "NEW COVER"},
            headers=headers,
        )
        assert r_upd.status_code == 200
        body = r_upd.json()
        assert body["thumbnail"]["active_candidate_index"] == 2
        assert body["thumbnail"]["show_text_overlay"] is False
        assert body["thumbnail"]["thumbnail_text"] == "NEW COVER"

        r_get = client.get("/api/jobs/job_th/clips/clp_01/thumbnail?kind=text", headers=headers)
        assert r_get.status_code == 200
        assert r_get.headers["content-type"] == "image/jpeg"

        # With overlay off, text_jpg equals candidate_2 clean bytes
        cand2_bytes = (clip_dir / "thumb_candidate_2.jpg").read_bytes()
        assert len(cand2_bytes) > 1000
        assert r_get.content == (clip_dir / "thumbnail_clean.jpg").read_bytes()

    await reset_db_globals()
    get_settings.cache_clear()
