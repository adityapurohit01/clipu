"""Tests for Spatial Person Mapping, AI Smart Placement, Interactive text_layout libass & Fast Deferred HD Bake."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import subprocess
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.config import Settings, get_settings
from backend.database import ClipRecord, JobRecord, get_session_factory, init_db, reset_db_globals
from backend.main import create_app
from backend.models.base import DEV_USER_ID
from backend.models.saas import UserRecord
from worker.captions import generate_ass_subtitles, generate_depth_hero_ass
from worker.cleanup import cleanup_job_raw_media
from worker.ingest import probe_media
from worker.manifest import (
    CaptionWord,
    CaptionsConfig,
    ClipManifest,
    DepthHeroBeat,
    PaneSpec,
    ShotSpec,
    VideoDimensions,
)
from worker.matting import MattingBackend
from worker.renderer import bake_clip_from_clean_plate, render_clip_from_manifest
from worker.spatial_layout import build_scene_layout_map, compute_smart_text_layout
from worker.tracker import TrackedFace


class _CountingMockMatting(MattingBackend):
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
        cv2.ellipse(alpha, (72, 128), (26, 88), 0, 0, 360, 1.0, -1)
        return alpha


def _synth_4s_mp4(path: Path) -> Path:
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
            "color=c=#22262E:s=1280x720:r=12:d=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=320:sample_rate=48000:duration=4",
            "-filter_complex",
            "[0:v]drawbox=x=540:y=120:w=200:h=500:color=#E54826@1.0:t=fill[vout]",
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


def test_1_spatial_mapping_1person_face_avoidance_and_2frame_split_seam() -> None:
    # A) 1-person TRACK shot where speaker's face sits low in frame around y=620..760 source (~y=1100..1350 output)
    shot_track = ShotSpec(
        shot_id="s1",
        start=0.0,
        end=4.0,
        layout="TRACK",
        panes={"main": PaneSpec(crop_box=[440, 0, 845, 720])},
    )
    low_face_track = TrackedFace(
        track_id=1,
        boxes_by_frame={0: (560.0, 390.0, 720.0, 490.0), 10: (562.0, 392.0, 722.0, 492.0)},
    )
    smap_1p = build_scene_layout_map(
        shots=[shot_track],
        tracks_by_shot={"s1": [low_face_track]},
        src_w=1280,
        src_h=720,
    )
    assert len(smap_1p.segments) == 1
    assert smap_1p.segments[0].zones[0].slot == "primary"
    face_box = smap_1p.segments[0].zones[0].face_box

    manifest_1p = ClipManifest(
        clip_id="c1",
        job_id="j1",
        language="hi",
        has_headroom_portrait=True,
        depth_hero_beats=[DepthHeroBeat(text="8 MONTHS", start_sec=0.3, end_sec=2.5, emphasis="hook")],
        source_video=VideoDimensions(width=1280, height=720, fps=12.0),
        shots=[shot_track],
        captions=CaptionsConfig(
            template_id="eclipse_depth",
            words=[
                CaptionWord(id="w1", word="आठ", start=0.2, end=0.8, emphasis=True),
                CaptionWord(id="w2", word="महीने", start=0.9, end=1.6, emphasis=False),
                CaptionWord(id="w3", word="लगे।", start=1.7, end=2.4, emphasis=False),
            ],
        ),
    )
    tl_1p = compute_smart_text_layout(manifest=manifest_1p, scene_layout_map=smap_1p)
    assert len(tl_1p.foreground_cues) >= 1
    cue_y = tl_1p.foreground_cues[0].y_px
    # Must stay inside 2026 safe zone [288, 1248] AND outside the face vertical band
    assert 288 <= cue_y <= 1248
    assert not (face_box[1] - 45 <= cue_y <= face_box[3] + 45)
    assert len(tl_1p.depth_beats) == 1
    assert 320 <= tl_1p.depth_beats[0].y_px <= 780

    # B) 2-frame SPLIT shot -> top & bottom zones + clear_seam_band placement
    shot_split = ShotSpec(
        shot_id="s1",
        start=0.0,
        end=4.0,
        layout="SPLIT",
        panes={
            "top": PaneSpec(crop_box=[100, 0, 910, 720]),
            "bottom": PaneSpec(crop_box=[400, 0, 1210, 720]),
        },
        caption_y=960,
    )
    left_tr = TrackedFace(track_id=1, boxes_by_frame={0: (250.0, 160.0, 410.0, 320.0)})
    right_tr = TrackedFace(track_id=2, boxes_by_frame={0: (780.0, 180.0, 940.0, 340.0)})
    smap_split = build_scene_layout_map(
        shots=[shot_split],
        tracks_by_shot={"s1": [left_tr, right_tr]},
        src_w=1280,
        src_h=720,
    )
    seg_sp = smap_split.segments[0]
    assert seg_sp.clear_seam_band is not None
    assert [z.slot for z in seg_sp.zones] == ["top", "bottom"]

    manifest_split = ClipManifest(
        clip_id="c2",
        job_id="j1",
        source_video=VideoDimensions(width=1280, height=720, fps=12.0),
        shots=[shot_split],
        captions=CaptionsConfig(
            template_id="hormozi_punch",
            words=[
                CaptionWord(id="w1", word="Split", start=0.2, end=0.8),
                CaptionWord(id="w2", word="seam", start=0.9, end=1.4),
            ],
        ),
    )
    tl_split = compute_smart_text_layout(manifest=manifest_split, scene_layout_map=smap_split)
    seam_lo, seam_hi = seg_sp.clear_seam_band
    assert seam_lo <= tl_split.foreground_cues[0].y_px <= seam_hi


def test_2_text_layout_libass_rotation_scale_and_devanagari_newlines(tmp_path: Path) -> None:
    manifest = ClipManifest(
        clip_id="c_ass",
        job_id="j_ass",
        language="hi",
        has_headroom_portrait=True,
        source_video=VideoDimensions(width=1280, height=720, fps=12.0),
        shots=[ShotSpec(shot_id="s1", start=0.0, end=4.0, layout="TRACK")],
        captions=CaptionsConfig(template_id="desi_podcast_pill"),
    )
    manifest.text_layout = compute_smart_text_layout(manifest=manifest)
    from worker.manifest import TextLayoutDepthBeat, TextLayoutForegroundCue, TextLayoutWord

    manifest.text_layout.foreground_cues = [
        TextLayoutForegroundCue(
            id="fg_001",
            segment_index=0,
            template_id="desi_podcast_pill",
            start_sec=0.2,
            end_sec=2.0,
            lines=["पहली लाइन", "दूसरी लाइन"],
            words=[
                TextLayoutWord(text="पहली", start_sec=0.2, end_sec=0.6, emphasis=False),
                TextLayoutWord(text="लाइन", start_sec=0.6, end_sec=1.0, emphasis=False),
                TextLayoutWord(text="दूसरी", start_sec=1.0, end_sec=1.4, emphasis=True),
                TextLayoutWord(text="लाइन", start_sec=1.4, end_sec=2.0, emphasis=False),
            ],
            x_px=410,
            y_px=980,
            ai_x_px=504,
            ai_y_px=1150,
            scale=1.25,
            rotation_deg=12.0,
            is_user_overridden=True,
        )
    ]
    manifest.text_layout.depth_beats = [
        TextLayoutDepthBeat(
            id="db_001",
            template_id="eclipse_depth",
            start_sec=0.3,
            end_sec=2.5,
            emphasis="hook",
            lines=["8 MONTHS"],
            x_px=580,
            y_px=470,
            ai_x_px=540,
            ai_y_px=510,
            scale=1.15,
            rotation_deg=-8.0,
            layer="behind",
            is_user_overridden=True,
        )
    ]

    fg_ass = generate_ass_subtitles(manifest, tmp_path / "fg.ass", include_depth_hero=False)
    fg_text = fg_ass.read_text(encoding="utf-8")
    assert r"\pos(410,980)" in fg_text
    assert r"\fsp0" in fg_text
    assert r"\frz-12.0" in fg_text
    assert r"\fscx125\fscy125" in fg_text
    assert r"\N" in fg_text

    depth_ass = generate_depth_hero_ass(manifest, tmp_path / "depth.ass")
    depth_text = depth_ass.read_text(encoding="utf-8")
    assert r"\pos(580,470)" in depth_text
    assert r"\frz8.0" in depth_text
    assert r"\fscx115" in depth_text


def test_3_clean_plate_zero_rematting_fast_bake_and_incremental_matting(tmp_path: Path) -> None:
    src = _synth_4s_mp4(tmp_path / "bake_src.mp4")
    clip_dir = tmp_path / "jobs" / "job_b1" / "clips" / "clp_01"
    clip_dir.mkdir(parents=True)
    src_copy = clip_dir / "source_clip.mp4"
    src_copy.write_bytes(src.read_bytes())

    shot = ShotSpec(
        shot_id="s1",
        start=0.0,
        end=4.0,
        layout="TRACK",
        panes={"main": PaneSpec(crop_box=[280, 0, 685, 720])},
    )
    manifest = ClipManifest(
        clip_id="clp_01",
        job_id="job_b1",
        language="en",
        has_headroom_portrait=True,
        depth_hero_beats=[DepthHeroBeat(text="8 MONTHS", start_sec=0.3, end_sec=1.6, emphasis="hook")],
        source_video=VideoDimensions(width=1280, height=720, fps=12.0),
        output_video=VideoDimensions(width=1080, height=1920, fps=12.0),
        shots=[shot],
        captions=CaptionsConfig(
            template_id="eclipse_depth",
            words=[
                CaptionWord(id="w1", word="Eight", start=0.3, end=0.9, emphasis=True),
                CaptionWord(id="w2", word="months", start=1.0, end=1.6, emphasis=False),
                CaptionWord(id="w3", word="later", start=2.2, end=3.1, emphasis=True),
            ],
        ),
    )
    manifest.scene_layout_map = build_scene_layout_map(shots=[shot], src_w=1280, src_h=720)
    manifest.text_layout = compute_smart_text_layout(manifest=manifest, scene_layout_map=manifest.scene_layout_map)

    mock_matting = _CountingMockMatting()
    rendered_mp4 = clip_dir / "rendered.mp4"
    render_clip_from_manifest(
        manifest=manifest,
        source_clip_path=src_copy,
        output_mp4_path=rendered_mp4,
        settings=Settings(),
        generate_thumbnails=True,
        watermark=False,
        matting_backend=mock_matting,
    )
    assert (clip_dir / "clean_reframed.mp4").exists()
    assert (clip_dir / "depth_matte.mp4").exists()
    assert len(manifest.depth_matte_intervals) == 1
    calls_initial = mock_matting.calls
    assert calls_initial > 0

    # Cleanup preserves clean_reframed.mp4 and depth_matte.mp4
    cleanup_job_raw_media(tmp_path / "jobs" / "job_b1", "COMPLETED")
    assert (clip_dir / "clean_reframed.mp4").exists()
    assert (clip_dir / "depth_matte.mp4").exists()

    # A) Drag cue + scale/rotate within existing matte intervals -> ZERO re-matting!
    assert manifest.text_layout is not None
    manifest.text_layout.foreground_cues[0].x_px = 420
    manifest.text_layout.foreground_cues[0].y_px = 1040
    manifest.text_layout.foreground_cues[0].rotation_deg = 10.0
    manifest.text_layout.depth_beats[0].x_px = 520
    manifest.text_layout.depth_beats[0].y_px = 470

    mock_matting.calls = 0
    out_fast, used_fast, rematted = bake_clip_from_clean_plate(
        manifest=manifest,
        clip_dir=clip_dir,
        settings=Settings(),
        matting_backend=mock_matting,
    )
    assert out_fast.exists()
    assert used_fast is True
    assert rematted == []
    assert mock_matting.calls == 0

    # B) Move depth beat to a NEW uncovered interval [2.2, 3.3] -> Incremental matting ONLY on uncovered span
    manifest.text_layout.depth_beats[0].start_sec = 2.2
    manifest.text_layout.depth_beats[0].end_sec = 3.3
    out_inc, used_fast_inc, rematted_inc = bake_clip_from_clean_plate(
        manifest=manifest,
        clip_dir=clip_dir,
        settings=Settings(),
        matting_backend=mock_matting,
    )
    assert out_inc.exists()
    assert used_fast_inc is True
    assert len(rematted_inc) == 1
    assert mock_matting.calls > 0
    assert probe_media(out_inc).width == 1080


def test_4_api_patch_text_layout_bake_tenant_isolation_and_migration(
    tmp_path: Path, monkeypatch, auth_headers_factory
) -> None:
    db_file = tmp_path / "spatial_bake.db"
    # Verify SQLite auto-migration adds new spatial/clean columns to legacy clips table
    conn = sqlite3.connect(db_file)
    conn.execute(
        "CREATE TABLE users (id VARCHAR(64) PRIMARY KEY, email VARCHAR(255) UNIQUE NOT NULL, "
        "full_name VARCHAR(255), plan_tier VARCHAR(24) NOT NULL DEFAULT 'free', "
        "credit_balance INTEGER NOT NULL DEFAULT 0, created_at DATETIME, updated_at DATETIME)"
    )
    conn.execute(
        "CREATE TABLE jobs (id VARCHAR(64) PRIMARY KEY, source_type VARCHAR(16) NOT NULL, "
        "source_value TEXT NOT NULL, original_filename VARCHAR(255), status VARCHAR(24) NOT NULL, "
        "stage VARCHAR(32) NOT NULL, progress INTEGER NOT NULL, message TEXT NOT NULL, error TEXT, "
        "target_clips INTEGER NOT NULL, created_at DATETIME, updated_at DATETIME)"
    )
    conn.execute(
        "CREATE TABLE clips (id INTEGER PRIMARY KEY AUTOINCREMENT, job_id VARCHAR(64), clip_id VARCHAR(32) NOT NULL, "
        "virality_score INTEGER NOT NULL, virality_reason TEXT NOT NULL, hook_title VARCHAR(255) NOT NULL, "
        "social_caption TEXT NOT NULL, manifest_path TEXT NOT NULL, source_clip_path TEXT NOT NULL, "
        "rendered_path TEXT NOT NULL, render_version INTEGER NOT NULL, created_at DATETIME)"
    )
    conn.commit()
    conn.close()

    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("STORAGE_DIR", str(tmp_path / "storage"))
    get_settings.cache_clear()
    asyncio.run(reset_db_globals())
    asyncio.run(init_db())

    conn = sqlite3.connect(db_file)
    clip_cols = {r[1] for r in conn.execute("PRAGMA table_info(clips)").fetchall()}
    conn.close()
    assert {
        "clean_object_key",
        "depth_matte_object_key",
        "depth_matte_intervals_json",
        "scene_layout_map_json",
        "text_layout_json",
    }.issubset(clip_cols)

    headers = auth_headers_factory()
    other_headers = auth_headers_factory("other-user-uuid", "other@clipu.local")

    clip_dir = tmp_path / "storage" / "jobs" / "job_s1" / "clips" / "c1"
    clip_dir.mkdir(parents=True)
    src = _synth_4s_mp4(clip_dir / "source_clip.mp4")

    shot = ShotSpec(shot_id="s1", start=0.0, end=4.0, layout="TRACK", panes={"main": PaneSpec(crop_box=[280, 0, 685, 720])})
    manifest = ClipManifest(
        clip_id="c1",
        job_id="job_s1",
        source_video=VideoDimensions(width=1280, height=720, fps=12.0),
        output_video=VideoDimensions(width=1080, height=1920, fps=12.0),
        shots=[shot],
        captions=CaptionsConfig(
            template_id="hormozi_punch",
            words=[CaptionWord(id="w1", word="Clean", start=0.2, end=0.9, emphasis=True)],
        ),
    )
    manifest.scene_layout_map = build_scene_layout_map(shots=[shot], src_w=1280, src_h=720)
    manifest.text_layout = compute_smart_text_layout(manifest=manifest, scene_layout_map=manifest.scene_layout_map)
    rendered_mp4 = clip_dir / "rendered.mp4"
    render_clip_from_manifest(
        manifest=manifest,
        source_clip_path=src,
        output_mp4_path=rendered_mp4,
        settings=get_settings(),
        generate_thumbnails=False,
        watermark=False,
    )
    manifest_path = manifest.save(clip_dir / "manifest.json")
    clean_mp4 = clip_dir / "clean_reframed.mp4"
    assert clean_mp4.exists()

    app = create_app()
    with TestClient(app) as client:
        client.get("/api/auth/me", headers=headers)
        client.get("/api/auth/me", headers=other_headers)
        asyncio.run(_set_user_tier_and_credits(DEV_USER_ID, "creator", 100))

        async def _seed():
            factory = get_session_factory()
            async with factory() as session:
                session.add(
                    JobRecord(
                        id="job_s1",
                        user_id=DEV_USER_ID,
                        source_type="upload",
                        source_value=str(src),
                        original_filename="test.mp4",
                        status="completed",
                        stage="completed",
                        progress=100,
                        is_watermarked=False,
                    )
                )
                session.add(
                    ClipRecord(
                        job_id="job_s1",
                        clip_id="c1",
                        manifest_path=str(manifest_path),
                        source_clip_path=str(src),
                        rendered_path=str(rendered_mp4),
                        video_object_key=str(rendered_mp4),
                        clean_object_key=str(clean_mp4),
                        scene_layout_map_json=manifest.scene_layout_map.model_dump_json(),
                        text_layout_json=manifest.text_layout.model_dump_json(),
                        template_id="hormozi_punch",
                    )
                )
                await session.commit()

        asyncio.run(_seed())

        # Signed clean video URL loads with 200 without Bearer headers
        clip_res = client.get("/api/clips/job_s1%3Ac1", headers=headers)
        assert clip_res.status_code == 200
        clean_url = clip_res.json()["preview_clean_video_url"]
        assert clean_url
        assert client.get(clean_url).status_code == 200

        # Tenant isolation -> 404 for another user
        assert client.patch(
            "/api/clips/job_s1%3Ac1/text-layout",
            json={"text_layout": manifest.text_layout.model_dump()},
            headers=other_headers,
        ).status_code == 404
        assert client.post("/api/clips/job_s1%3Ac1/bake", headers=other_headers).status_code == 404

        # PATCH text-layout updates coords without bumping render_version
        updated_tl = manifest.text_layout.model_copy(deep=True)
        updated_tl.foreground_cues[0].x_px = 480
        updated_tl.foreground_cues[0].y_px = 920
        updated_tl.foreground_cues[0].rotation_deg = 15.0
        updated_tl.foreground_cues[0].is_user_overridden = True
        patch_res = client.patch(
            "/api/clips/job_s1%3Ac1/text-layout",
            json={"text_layout": updated_tl.model_dump()},
            headers=headers,
        )
        assert patch_res.status_code == 200
        assert client.get("/api/clips/job_s1%3Ac1", headers=headers).json()["render_version"] == 1

        # POST /bake executes Fast Deferred HD Bake & bumps render_version -> 2
        bake_res = client.post("/api/clips/job_s1%3Ac1/bake", headers=headers)
        assert bake_res.status_code == 200
        bjson = bake_res.json()
        assert bjson["used_fast_bake"] is True
        assert bjson["render_version"] == 2
        assert bjson["rematted_intervals"] == []
        assert bjson["manifest"]["text_layout"]["foreground_cues"][0]["y_px"] == 920

    asyncio.run(reset_db_globals())
