"""Regression tests for visual framing, depth legibility, HookBar anchoring, outro trim, and thumbnails."""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path

import cv2
import numpy as np

from backend.config import get_settings
from worker import pipeline as pipe_mod
from worker.camera_smoother import solve_camera_shots
from worker.layout_router import ShotLayoutDecision
from worker.manifest import (
    CaptionWord,
    CaptionsConfig,
    ClipManifest,
    DepthHeroBeat,
    SceneLayoutMap,
    ScenePersonZone,
    SceneLayoutSegment,
    ShotSpec,
    VideoDimensions,
)
from worker.matte_stabilizer import evaluate_and_adjust_hero_readability
from worker.pipeline import run_full_pipeline
from worker.shots import ShotBoundary
from worker.spatial_layout import compute_smart_text_layout
from worker.thumbnail import score_thumbnail_frame
from worker.tracker import TrackedFace
from worker.transcribe import TranscriptResult, TranscriptSegment, TranscriptWord


def test_depth_text_box_occlusion_promotes_center_covered_short_phrase():
    # Simulate a close-up head (420px wide at center x=330..750, y=150..500):
    # Full 1080px strip mean is ~38% (<=52%!), yet over "WHAT THE" box (~544px wide) occlusion is ~77% (>54%)!
    h, w = 1920, 1080
    matte = np.zeros((h, w), dtype=np.uint8)
    matte[150:550, 330:750] = 255
    mattes = [matte for _ in range(12)]

    adjusted = evaluate_and_adjust_hero_readability(
        mattes,
        fps=10.0,
        beats=[DepthHeroBeat(text="WHAT THE", start_sec=0.0, end_sec=1.0, y_pos=294)],
    )
    assert adjusted[0].promote_to_front is True


def test_hook_bar_avoids_chin_and_mic_zone_on_tight_closeup():
    manifest = ClipManifest(
        clip_id="clp_hb",
        job_id="job_hb",
        source_video=VideoDimensions(width=1920, height=1080, fps=30.0),
        hook_title="Sumit Goa pahunch gaya!",
        on_screen_hook="Sumit Goa pahunch gaya!",
        show_hook_banner=True,
        arc_type="story",
        has_headroom_portrait=True,
        shots=[ShotSpec(shot_id="s1", start=0.0, end=10.0, layout="TRACK")],
        captions=CaptionsConfig(template_id="eclipse_depth", words=[]),
        depth_hero_beats=[DepthHeroBeat(text="SUMIT GOA", start_sec=0.4, end_sec=3.0, y_pos=220)],
    )
    # Close-up face bbox: eyebrows at y=240, chin at y=655 (min_crown_y ~ 115 -> zero top room!)
    smap = SceneLayoutMap(
        segments=[
            SceneLayoutSegment(
                shot_id="s1",
                start_sec=0.0,
                end_sec=10.0,
                layout="TRACK",
                zones=[ScenePersonZone(slot="primary", face_box=[180, 240, 560, 655], torso_box=[80, 660, 740, 1700])],
            )
        ]
    )
    manifest.scene_layout_map = smap
    tl = compute_smart_text_layout(manifest=manifest, scene_layout_map=smap)
    assert tl.hook_bar is not None and tl.hook_bar.enabled is True
    # Must NEVER land over chin/mic (600..850); anchors cleanly in pre-caption lower safe band (965)
    assert not (600 <= tl.hook_bar.y_px <= 850)
    assert tl.hook_bar.y_px == 965


def test_stage_walk_responsive_pan_and_wide_stage_tightening():
    fps = 25.0
    shot = ShotBoundary("s1", 0.0, 2.0, 0, 50)
    # Brisk walk across stage (~400px/sec) on a wide distant stage shot (face_h = 85px < 11% of 1080)
    boxes = {
        f: (900.0 - (f * 16.0), 300.0, 975.0 - (f * 16.0), 385.0)
        for f in range(50)
    }
    tr = TrackedFace(track_id=1, boxes_by_frame=boxes, asd_scores_by_frame={f: 0.9 for f in range(50)})
    specs = solve_camera_shots(
        shots=[shot],
        layout_decisions={"s1": ShotLayoutDecision("s1", "TRACK")},
        tracks_by_shot={"s1": [tr]},
        src_w=1920,
        src_h=1080,
        fps=fps,
    )
    pane = specs[0].panes["main"]
    assert pane.mode == "DYNAMIC_PAN"
    assert len(pane.keyframes) >= 6  # 0.25s fast-pan sampling
    # Final keyframe catches up cleanly near final speaker center (937 - 49*16 = 153) without slicing off face
    final_kf = pane.keyframes[-1]
    assert final_kf.zoom >= 1.20
    crop_center_x = (final_kf.crop_box[0] + final_kf.crop_box[2]) * 0.5
    assert crop_center_x <= 320.0  # stays within crop without lagging 300+ px behind


def test_face_first_thumbnail_scoring_penalizes_wide_blur_poster(tmp_path: Path):
    # Frame A: sharp graphic promo poster (high Laplacian variance, 0 faces) in WIDE_BLUR shot
    poster = np.full((1920, 1080, 3), 235, dtype=np.uint8)
    for y in range(400, 1400, 60):
        cv2.putText(poster, "TOUR DATES BOOK NOW", (140, y), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (20, 20, 20), 5)
    poster_p = tmp_path / "frame_005.jpg"
    cv2.imwrite(str(poster_p), poster)

    # Frame B: natural stage speaker frame (softer contrast, tracked face present)
    stage = np.full((1920, 1080, 3), 30, dtype=np.uint8)
    cv2.circle(stage, (540, 500), 140, (160, 130, 110), -1)
    stage_p = tmp_path / "frame_002.jpg"
    cv2.imwrite(str(stage_p), stage)

    shots = [
        ShotSpec(shot_id="s1", start=0.0, end=4.0, layout="TRACK"),
        ShotSpec(shot_id="s2", start=4.0, end=7.0, layout="WIDE_BLUR"),
    ]
    tracks = {
        "s1": [
            TrackedFace(
                track_id=1,
                boxes_by_frame={30: (400.0, 250.0, 680.0, 590.0), 60: (400.0, 250.0, 680.0, 590.0)},
                asd_scores_by_frame={30: 0.9, 60: 0.9},
            )
        ],
        "s2": [],
    }

    s_face = score_thumbnail_frame(stage_p, 2.0, fps=30.0, shots=shots, tracks_by_shot=tracks, energy_100ms=[0.4] * 70, src_w=1080, src_h=1920)
    s_poster = score_thumbnail_frame(poster_p, 5.0, fps=30.0, shots=shots, tracks_by_shot=tracks, energy_100ms=[0.9] * 70, src_w=1080, src_h=1920)
    assert s_face > s_poster * 2.0


def test_trailing_faceless_outro_promo_slate_trimmed_before_render(tmp_path: Path, monkeypatch):
    # Create 6s synthetic clip: s1 (0..4s) + s2 (4..6s)
    src_mp4 = tmp_path / "src.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=0x203040:s=320x240:r=25:d=6",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=6",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src_mp4),
        ],
        check=True,
    )
    settings = get_settings().model_copy(update={"storage_dir": tmp_path / "storage", "compute_mode": "local_amd"})

    def fake_ingest(source_type, source_value, job_dir, adapter=None):
        mp3 = job_dir / "audio_16k_mono.mp3"
        mp3.write_bytes(b"ID3")
        from worker.ingest import MediaMetadata
        return src_mp4, MediaMetadata(width=320, height=240, fps=25.0, duration=6.0, has_audio=True), mp3

    async def fake_stt(**_kw):
        return TranscriptResult(
            words=[TranscriptWord(word="Hello", start=0.2, end=1.0), TranscriptWord(word="bye", start=2.8, end=3.7)],
            segments=[TranscriptSegment(text="Hello bye", start=0.2, end=3.7)],
            energy_timeline=[0.4] * 60,
            peak_seconds=[],
            duration=6.0,
            language="en",
        )

    async def fake_curate(**_kw):
        from worker.highlights import HighlightCandidate
        from worker.manifest import EDLSegment, ViralityAxes
        return [
            HighlightCandidate(
                clip_id="clp_01", virality_score=88, virality_axes=ViralityAxes(),
                virality_reason="Story", hook_title="Story", social_caption="Story",
                segments=[EDLSegment(source_start=0.0, source_end=5.8, role="body")],
                source_start=0.0, source_end=5.8,
            )
        ]

    def fake_slice(source_video, candidates, transcript, job_dir, **_kw):
        c = candidates[0]
        c_dir = job_dir / "clips" / c.clip_id
        c_dir.mkdir(parents=True, exist_ok=True)
        out_c = c_dir / "source_clip.mp4"
        out_c.write_bytes(src_mp4.read_bytes())
        c.clip_words = list(transcript.words)
        return [(c, out_c)]

    async def fake_vlm(**_kw):
        return {
            "s1": ShotLayoutDecision("s1", "TRACK", has_headroom_portrait=True),
            "s2": ShotLayoutDecision("s2", "WIDE_BLUR", has_headroom_portrait=False),
        }, "mock_vlm"

    def fake_track(**_kw):
        return {
            "s1": [TrackedFace(1, {0: (100, 50, 200, 150), 99: (100, 50, 200, 150)}, {0: 0.9, 99: 0.9})],
            "s2": [],
        }, "yunet", "mar"

    monkeypatch.setattr(pipe_mod, "ingest_media", fake_ingest)
    monkeypatch.setattr(pipe_mod, "transcribe_and_analyze_audio", fake_stt)
    monkeypatch.setattr(pipe_mod, "curate_highlights", fake_curate)
    monkeypatch.setattr(pipe_mod, "slice_winning_clips", fake_slice)
    monkeypatch.setattr(
        pipe_mod,
        "detect_shots",
        lambda **_kw: ([ShotBoundary("s1", 0.0, 4.0, 0, 100), ShotBoundary("s2", 4.0, 6.0, 100, 150)], "mock"),
    )
    monkeypatch.setattr(pipe_mod, "route_shot_layouts", fake_vlm)
    monkeypatch.setattr(pipe_mod, "track_shot_speakers", fake_track)

    _m, _tr, outputs, _c = asyncio.run(
        run_full_pipeline(
            job_id="job_outro",
            source_type="upload",
            source_value=str(src_mp4),
            target_clips=1,
            enable_audio_polish=False,
            bake_upfront=False,
            settings=settings,
        )
    )
    assert len(outputs) == 1
    shots_out = outputs[0].manifest.shots
    assert len(shots_out) == 1 and shots_out[0].shot_id == "s1"
    assert shots_out[0].end <= 4.1
