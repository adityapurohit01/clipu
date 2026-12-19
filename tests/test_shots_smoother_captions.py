"""Unit tests for Stage 5 VLM guards, Stage 6 5-rule camera smoother, and Stage 7 captions."""

from __future__ import annotations

from worker.camera_smoother import solve_camera_shots
from worker.captions import generate_ass_subtitles, group_words_into_lines
from worker.layout_router import ShotLayoutDecision, _median_box_2d, box_2d_to_pixels
from worker.manifest import CaptionWord, CaptionsConfig, ClipManifest, VideoDimensions
from worker.shots import ShotBoundary
from worker.tracker import TrackedFace


def test_median_box_2d_removes_outlier():
    med = _median_box_2d(
        [
            [100, 200, 500, 800],
            [104, 198, 502, 804],
            [900, 900, 999, 999],  # outlier frame
        ]
    )
    assert med == [104, 200, 502, 804]
    px = box_2d_to_pixels(med, 1920, 1080)
    assert px[0] < px[2] and px[1] < px[3]


def test_camera_smoother_dead_zone_and_cut_snap():
    shot1 = ShotBoundary("s1", 0.0, 2.0, 0, 60)
    shot2 = ShotBoundary("s2", 2.0, 4.0, 60, 120)

    # Shot 1: minimal jitter (< 3% of 1920 = 57.6 px) -> STATIONARY
    t1 = TrackedFace(
        track_id=1,
        boxes_by_frame={f: (900.0 + (f % 4), 200.0, 1020.0 + (f % 4), 350.0) for f in range(0, 60)},
        asd_scores_by_frame={f: 0.8 for f in range(0, 60)},
    )
    # Shot 2: speaker moves across frame -> DYNAMIC_PAN
    t2 = TrackedFace(
        track_id=2,
        boxes_by_frame={f: (300.0 + (f - 60) * 15.0, 200.0, 420.0 + (f - 60) * 15.0, 350.0) for f in range(60, 120)},
        asd_scores_by_frame={f: 0.9 for f in range(60, 120)},
    )

    decisions = {
        "s1": ShotLayoutDecision("s1", "TRACK"),
        "s2": ShotLayoutDecision("s2", "TRACK"),
    }
    specs = solve_camera_shots(
        shots=[shot1, shot2],
        layout_decisions=decisions,
        tracks_by_shot={"s1": [t1], "s2": [t2]},
        src_w=1920,
        src_h=1080,
        fps=30.0,
    )
    assert specs[0].panes["main"].mode == "STATIONARY"
    assert specs[1].panes["main"].mode == "DYNAMIC_PAN"
    assert len(specs[1].panes["main"].keyframes) >= 2


def test_camera_smoother_50_percent_sticky_hysteresis():
    shot = ShotBoundary("s1", 0.0, 2.0, 0, 60)
    incumbent = TrackedFace(
        track_id=1,
        boxes_by_frame={f: (300.0, 200.0, 420.0, 350.0) for f in range(60)},
        asd_scores_by_frame={f: 0.50 for f in range(60)},
    )
    # Challenger is only 20% higher (0.60 < 0.50 * 1.5 = 0.75) -> should stay locked on incumbent
    weak_challenger = TrackedFace(
        track_id=2,
        boxes_by_frame={f: (1400.0, 200.0, 1520.0, 350.0) for f in range(60)},
        asd_scores_by_frame={f: 0.60 if f >= 10 else 0.1 for f in range(60)},
    )
    specs = solve_camera_shots(
        shots=[shot],
        layout_decisions={"s1": ShotLayoutDecision("s1", "TRACK")},
        tracks_by_shot={"s1": [incumbent, weak_challenger]},
        src_w=1920,
        src_h=1080,
        fps=30.0,
    )
    cx = (specs[0].panes["main"].crop_box[0] + specs[0].panes["main"].crop_box[2]) / 2.0
    assert cx < 700  # remained on left speaker


def test_ass_karaoke_cumulative_tags_and_safe_zones(tmp_path):
    words = [
        CaptionWord(id="w1", word="Why", start=0.0, end=0.25, emphasis=False),
        CaptionWord(id="w2", word="90%", start=0.30, end=0.70, emphasis=True),
        CaptionWord(id="w3", word="fail.", start=0.75, end=1.20, emphasis=False),
    ]
    lines = group_words_into_lines(words)
    assert len(lines) == 1

    manifest = ClipManifest(
        clip_id="clp_01",
        job_id="job_01",
        source_video=VideoDimensions(width=1920, height=1080, fps=30.0),
        captions=CaptionsConfig(preset="hormozi_yellow", enabled=True, words=words),
    )
    ass_path = generate_ass_subtitles(manifest, tmp_path / "clip.ass")
    text = ass_path.read_text(encoding="utf-8")
    # ABGR yellow (&H0000D7FF), cumulative \k30 (0.30 - 0.00 = 30cs), safe zone pos(450,1150)
    assert "&H0000D7FF" in text
    assert "{\\k30}WHY" in text
    assert "\\pos(450,1150)" in text


def test_piecewise_crop_expr_collapses_constant_and_scales_to_180s_ffmpeg():
    import subprocess
    from worker.renderer import _build_piecewise_expr, _simplify_piecewise_points

    # 1. Constant Y trajectory across 120 keyframes -> collapses to single scalar
    const_pts = [(i * 0.5, 0.0) for i in range(120)]
    assert _simplify_piecewise_points(const_pts) == [(0.0, 0.0)]
    assert _build_piecewise_expr(const_pts) == "0.00"

    # 2. Collinear ramp -> collapses to endpoints
    ramp_pts = [(i * 0.5, 100.0 + i * 20.0) for i in range(20)]
    simplified_ramp = _simplify_piecewise_points(ramp_pts)
    assert len(simplified_ramp) == 2

    # 3. Worst-case oscillating 360-keyframe trajectory (full 180s clip @ 0.5s intervals)
    # Previously crashed FFmpeg around keyframe ~100 with "Missing ')' or too many args".
    pan_pts = [(i * 0.5, 200.0 + ((i % 7) * 40.0)) for i in range(360)]
    expr = _build_piecewise_expr(pan_pts)
    assert "between(t," not in expr

    proc = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=1280x720:d=0.2",
            "-vf",
            f"crop=w=300:h=300:x='{expr}':y='0'",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"FFmpeg rejected balanced crop expr: {proc.stderr}"
