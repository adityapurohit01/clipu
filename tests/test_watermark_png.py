"""Checkpoint 2 verification: Official Clipu PNG Watermark, Single-Pass FFmpeg overlay, ffprobe, PNG frame extraction & Free-tier enforcement."""

from __future__ import annotations

import asyncio
import json
import subprocess
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.config import get_settings
from backend.database import ClipRecord, JobRecord, get_session_factory, init_db, reset_db_globals
from backend.main import app
from backend.models.base import DEV_USER_ID
from backend.models.saas import UserRecord
from backend.storage.manager import LocalStorageBackend, set_storage_backend_override
from worker.manifest import CaptionsConfig, CaptionWord, ClipManifest, PaneSpec, ShotSpec, VideoDimensions
from worker.renderer import bake_clip_from_clean_plate, probe_media, render_clip_from_manifest
from worker.watermark import ensure_clipu_watermark_png


def _make_source_mp4(out_path: Path, dur: float = 3.0) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c=#1F2937:s=640x360:r=24:d={dur:.2f}",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:sample_rate=48000:duration={dur:.2f}",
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
    return out_path


def test_official_clipu_png_watermark_render_ffprobe_and_frame_extraction(tmp_path: Path) -> None:
    wm_png = ensure_clipu_watermark_png(tmp_path / "branding" / "clipu_watermark.png")
    assert wm_png.exists()
    rgba = cv2.imread(str(wm_png), cv2.IMREAD_UNCHANGED)
    assert rgba is not None and rgba.shape == (54, 172, 4)
    # Alpha channel has both transparent background and opaque badge pixels
    assert int(rgba[:, :, 3].min()) == 0
    assert int(rgba[:, :, 3].max()) >= 200

    src = _make_source_mp4(tmp_path / "src.mp4", dur=3.0)
    shots = [ShotSpec(shot_id="s1", start=0.0, end=3.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[200, 0, 402, 360])})]

    m_free = ClipManifest(
        clip_id="clp_wm",
        job_id="job_wm",
        watermark=True,
        show_hook_banner=False,
        source_video=VideoDimensions(width=640, height=360, fps=24.0),
        shots=shots,
        captions=CaptionsConfig(enabled=False, words=[CaptionWord(id="w1", word="Test", start=0.1, end=0.5)]),
    )
    m_paid = m_free.model_copy(deep=True)
    m_paid.clip_id = "clp_paid"
    m_paid.watermark = False

    settings = get_settings()
    settings.assets_branding_dir = wm_png.parent
    free_dir = tmp_path / "free"
    paid_dir = tmp_path / "paid"
    free_mp4 = render_clip_from_manifest(m_free, src, free_dir / "rendered.mp4", settings=settings, generate_thumbnails=True)
    paid_mp4 = render_clip_from_manifest(m_paid, src, paid_dir / "rendered.mp4", settings=settings, generate_thumbnails=True)

    # Zero drawtext anywhere in generated FFmpeg filtergraph; uses PNG asset overlay (single watermark, zero ASS duplicate)
    fc = (free_dir / "filter_complex.txt").read_text(encoding="utf-8")
    assert "drawtext" not in fc
    assert "[wm_badge]overlay=x=48:y=130" in fc
    ass_free = (free_dir / "clip.ass").read_text(encoding="utf-8")
    assert "Made with Clipu" not in ass_free

    # ffprobe checks on Free & Paid outputs (broadcast tv BT.709 range on BOTH)
    info = probe_media(free_mp4)
    assert info.width == 1080 and info.height == 1920
    assert info.has_audio is True and info.duration <= 180.0
    for target_mp4 in (free_mp4, paid_mp4):
        ffp = json.loads(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(target_mp4)],
                text=True,
            )
        )
        v_stream = next(s for s in ffp["streams"] if s["codec_type"] == "video")
        a_stream = next(s for s in ffp["streams"] if s["codec_type"] == "audio")
        assert v_stream["pix_fmt"] == "yuv420p"
        assert v_stream.get("color_range") == "tv"
        assert a_stream["sample_rate"] == "48000"

    # Extract actual PNG frame at t=1.5s via FFmpeg and compare top-left PNG badge region vs Paid clean frame
    free_frame_png = tmp_path / "free_frame.png"
    paid_frame_png = tmp_path / "paid_frame.png"
    for vid, png_out in ((free_mp4, free_frame_png), (paid_mp4, paid_frame_png)):
        p = subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", "1.5", "-i", str(vid), "-frames:v", "1", str(png_out)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert p.returncode == 0, p.stderr

    fr_img = cv2.imread(str(free_frame_png))
    pd_img = cv2.imread(str(paid_frame_png))
    assert fr_img is not None and pd_img is not None
    # Top-left PNG badge occupies x=[48..220], y=[130..184]
    badge_diff = np.abs(fr_img[130:184, 48:220].astype(np.int16) - pd_img[130:184, 48:220].astype(np.int16))
    assert int(np.sum(np.max(badge_diff, axis=2) > 15)) > 1500
    # Vermilion Clipu play-frame icon mark visible inside badge
    vermilion_patch = fr_img[139:175, 58:94]
    assert float(np.mean(vermilion_patch[:, :, 2])) > float(np.mean(vermilion_patch[:, :, 0])) + 30.0

    # clean_reframed.mp4 and thumbnail_clean.jpg must stay 100% watermark-free
    clean_thumb_free = cv2.imread(str(free_dir / "thumbnail_clean.jpg"))
    clean_thumb_paid = cv2.imread(str(paid_dir / "thumbnail_clean.jpg"))
    assert clean_thumb_free is not None and clean_thumb_paid is not None
    assert float(np.mean(np.abs(clean_thumb_free.astype(np.int16) - clean_thumb_paid.astype(np.int16)))) < 1.5

    # Deferred bake also burns PNG watermark on Free tier
    baked_free, used_fast, _ = bake_clip_from_clean_plate(m_free, free_dir, settings=settings)
    assert used_fast is True and baked_free.exists()


def test_free_tier_watermark_cannot_be_bypassed_on_patch_or_bake(
    tmp_path: Path, monkeypatch, auth_headers_factory
) -> None:
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{(tmp_path / 'wm_sec.db').as_posix()}")
    get_settings.cache_clear()
    asyncio.run(reset_db_globals())
    set_storage_backend_override(LocalStorageBackend(get_settings()))

    try:
        headers = auth_headers_factory(user_id=DEV_USER_ID, email="free@clipu.test")
        job_id = f"job_{uuid.uuid4().hex[:8]}"
        clip_id = "clp_01"

        async def _seed() -> None:
            await init_db()
            factory = get_session_factory()
            async with factory() as s:
                u = await s.get(UserRecord, DEV_USER_ID)
                if u is None:
                    s.add(UserRecord(id=DEV_USER_ID, email="free@clipu.test", plan_tier="free", credit_balance=30))
                else:
                    u.plan_tier = "free"

                clip_dir = tmp_path / "storage" / "jobs" / job_id / "clips" / clip_id
                clip_dir.mkdir(parents=True, exist_ok=True)
                src = _make_source_mp4(clip_dir / "source_clip.mp4", dur=2.0)
                m = ClipManifest(
                    clip_id=clip_id,
                    job_id=job_id,
                    watermark=True,
                    source_video=VideoDimensions(width=640, height=360, fps=24.0),
                    shots=[ShotSpec(shot_id="s1", start=0.0, end=2.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[200, 0, 402, 360])})],
                    captions=CaptionsConfig(words=[CaptionWord(id="w1", word="Free", start=0.1, end=0.6)]),
                )
                m_path = clip_dir / "manifest.json"
                m.save(m_path)
                rendered = clip_dir / "rendered.mp4"
                render_clip_from_manifest(m, src, rendered, generate_thumbnails=False, watermark=True)

                s.add(
                    JobRecord(
                        id=job_id,
                        user_id=DEV_USER_ID,
                        status="completed",
                        stage="completed",
                        progress=100,
                        source_type="upload",
                        source_value="free.mp4",
                        is_watermarked=True,
                    )
                )
                s.add(
                    ClipRecord(
                        job_id=job_id,
                        clip_id=clip_id,
                        virality_score=80,
                        hook_title="Free Clip",
                        social_caption="Caption",
                        virality_reason="Hook",
                        duration_sec=2.0,
                        manifest_path=str(m_path),
                        source_clip_path=str(src),
                        rendered_path=str(rendered),
                    )
                )
                await s.commit()

        asyncio.run(_seed())

        with TestClient(app) as client:
            # Attempt to sneak watermark=False via PATCH /manifest -> server must force watermark=True
            tampered = ClipManifest.load(tmp_path / "storage" / "jobs" / job_id / "clips" / clip_id / "manifest.json")
            tampered.watermark = False
            patch_res = client.patch(
                f"/api/jobs/{job_id}/clips/{clip_id}/manifest",
                headers=headers,
                json={"manifest": tampered.model_dump(mode="json"), "rerender": False},
            )
            assert patch_res.status_code == 200
            assert patch_res.json()["manifest"]["watermark"] is True

            # POST /bake also enforces watermark=True on Free tier
            bake_res = client.post(
                f"/api/jobs/{job_id}/clips/{clip_id}/bake",
                headers=headers,
                json={},
            )
            assert bake_res.status_code == 200
            assert bake_res.json()["manifest"]["watermark"] is True
    finally:
        set_storage_backend_override(None)
        asyncio.run(reset_db_globals())
        get_settings.cache_clear()
